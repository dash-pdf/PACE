"""Phase 7 tests: Season-aware standings, FIA countback, what-if scenarios, and Monte Carlo title forecaster."""

import numpy as np
import pandas as pd

from src.championship.forecaster import (
    MonteCarloChampionshipForecaster,
    WhatIfScenario,
)
from src.data.championship_analytics import (
    ChampionshipAnalytics,
    apply_fia_countback_tiebreak,
)
from src.simulation.monte_carlo import MonteCarloSimulationEngine


def _build_season_results(include_future_round: bool = False):
    """Build a synthetic 2024 season dataset up to Round 20 (plus optional Round 21 future leak check)."""
    drivers = [
        ("drv_a", "team_1"),
        ("drv_b", "team_1"),
        ("drv_c", "team_2"),
        ("drv_d", "team_2"),
        ("drv_e", "team_3"),
        ("drv_f", "team_3"),
    ]
    pts_map = {1: 25.0, 2: 18.0, 3: 15.0, 4: 12.0, 5: 10.0, 6: 8.0}
    rows = []
    for rnd in range(1, 21):
        # drv_a dominates early, drv_c stays in mathematical contention
        if rnd <= 12:
            order = ["drv_a", "drv_c", "drv_b", "drv_d", "drv_e", "drv_f"]
        else:
            order = ["drv_c", "drv_a", "drv_d", "drv_b", "drv_e", "drv_f"]
        for pos, d_id in enumerate(order, start=1):
            c_id = dict(drivers)[d_id]
            rows.append({
                "season": 2024,
                "round": rnd,
                "driver_id": d_id,
                "constructor_id": c_id,
                "finish_position": pos,
                "points": pts_map[pos],
            })

    if include_future_round:
        # Future Round 21 where drv_f wins (must NEVER leak into as_of_round=20)
        for pos, (d_id, c_id) in enumerate(reversed(drivers), start=1):
            rows.append({
                "season": 2024,
                "round": 21,
                "driver_id": d_id,
                "constructor_id": c_id,
                "finish_position": pos,
                "points": pts_map[pos],
            })

    return pd.DataFrame(rows)


def test_fia_countback_tiebreak_resolves_by_second_and_third_places():
    """Verify full FIA countback resolves ties on points and wins using P2/P3 counts."""
    standings = pd.DataFrame([
        {"driver_id": "drv_x", "points": 43.0, "wins": 1},
        {"driver_id": "drv_y", "points": 43.0, "wins": 1},
    ])
    rr = pd.DataFrame([
        # drv_x: 1x P1, 1x P2
        {"driver_id": "drv_x", "finish_position": 1},
        {"driver_id": "drv_x", "finish_position": 2},
        # drv_y: 1x P1, 0x P2, 1x P3
        {"driver_id": "drv_y", "finish_position": 1},
        {"driver_id": "drv_y", "finish_position": 3},
    ])
    ranked = apply_fia_countback_tiebreak(standings, rr, entity_col="driver_id")
    assert ranked["driver_id"].tolist() == ["drv_x", "drv_y"]
    assert ranked["position"].tolist() == [1, 2]


def test_championship_forecaster_conservation_elimination_and_no_future_leakage():
    """Verify probability conservation, elimination vs title odds, and zero future leakage."""
    rr_base = _build_season_results(include_future_round=False)
    rr_with_future = _build_season_results(include_future_round=True)

    fc_base = MonteCarloChampionshipForecaster(ChampionshipAnalytics(df_race_results=rr_base))
    fc_future = MonteCarloChampionshipForecaster(ChampionshipAnalytics(df_race_results=rr_with_future))

    res_base = fc_base.forecast(
        season=2024,
        as_of_round=20,
        total_rounds=24,
        n_simulations=150,
        random_seed=42,
        sprint_rounds=[21, 23],
    )
    res_future = fc_future.forecast(
        season=2024,
        as_of_round=20,
        total_rounds=24,
        n_simulations=150,
        random_seed=42,
        sprint_rounds=[21, 23],
    )

    # Zero future leakage: forecasts from round 20 must be bit-for-bit identical
    pd.testing.assert_frame_equal(res_base.driver_forecast, res_future.driver_forecast)
    pd.testing.assert_frame_equal(res_base.constructor_forecast, res_future.constructor_forecast)

    # Exact probability conservation
    cons = res_base.verify_probability_conservation(tolerance=1e-6)
    assert cons["is_valid"] is True
    assert abs(cons["driver_title_prob_sum"] - 1.0) < 1e-6
    assert abs(cons["constructor_title_prob_sum"] - 1.0) < 1e-6

    # Mathematically eliminated drivers (drv_e, drv_f) must have p_title == 0.0
    d_df = res_base.driver_forecast
    elim_rows = d_df[d_df["is_mathematically_eliminated"]]
    assert not elim_rows.empty
    assert (elim_rows["p_title"] == 0.0).all()
    assert res_base.remaining_sprint_rounds == [21, 23]


def test_championship_forecaster_integrates_mc_result_and_what_if_scenarios():
    """Verify MonteCarloResult integration and conditional WhatIfScenario overrides."""
    rr = _build_season_results(include_future_round=False)
    fc = MonteCarloChampionshipForecaster(ChampionshipAnalytics(df_race_results=rr))

    # Build a single-round MonteCarloResult for Round 21
    ev_feats = pd.DataFrame([
        {"driver_id": "drv_a", "constructor_id": "team_1", "grid_position": 1, "predicted_utility": 2.0, "cpi_reliability": 0.95},
        {"driver_id": "drv_b", "constructor_id": "team_1", "grid_position": 2, "predicted_utility": 1.2, "cpi_reliability": 0.95},
        {"driver_id": "drv_c", "constructor_id": "team_2", "grid_position": 3, "predicted_utility": 1.5, "cpi_reliability": 0.95},
        {"driver_id": "drv_d", "constructor_id": "team_2", "grid_position": 4, "predicted_utility": 0.8, "cpi_reliability": 0.95},
        {"driver_id": "drv_e", "constructor_id": "team_3", "grid_position": 5, "predicted_utility": 0.2, "cpi_reliability": 0.92},
        {"driver_id": "drv_f", "constructor_id": "team_3", "grid_position": 6, "predicted_utility": 0.0, "cpi_reliability": 0.92},
    ])
    mc_engine = MonteCarloSimulationEngine(utility_scaling_factor=0.05, n_jobs=1)
    mc_r21 = mc_engine.run_simulations(
        event_features=ev_feats,
        n_simulations=25,
        total_laps=10,
        circuit_id="interlagos",
        random_seed=99,
    )

    baseline = fc.forecast(
        season=2024,
        as_of_round=20,
        total_rounds=22,
        n_simulations=100,
        random_seed=11,
        round_predictions={21: mc_r21},
    )

    # What-if: force drv_c to win both Round 21 and Round 22 while drv_a finishes P6
    scenarios = [
        WhatIfScenario(round_num=21, driver_overrides={"drv_c": 1, "drv_a": 6}, fastest_lap_driver="drv_c"),
        WhatIfScenario(round_num=22, driver_overrides={"drv_c": 1, "drv_a": 6}, fastest_lap_driver="drv_c"),
    ]
    what_if = fc.forecast(
        season=2024,
        as_of_round=20,
        total_rounds=22,
        n_simulations=100,
        random_seed=11,
        round_predictions={21: mc_r21},
        what_if_scenarios=scenarios,
    )

    c_base_pts = float(baseline.driver_forecast.loc[baseline.driver_forecast["driver_id"] == "drv_c", "expected_final_points"].iloc[0])
    c_wif_pts = float(what_if.driver_forecast.loc[what_if.driver_forecast["driver_id"] == "drv_c", "expected_final_points"].iloc[0])
    assert c_wif_pts > c_base_pts
    assert what_if.verify_probability_conservation()["is_valid"] is True
