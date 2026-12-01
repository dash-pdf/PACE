"""Targeted regression tests for the 6 PACE 1.0 model validation fixes."""

import numpy as np
import pandas as pd

from src.championship.forecaster import MonteCarloChampionshipForecaster
from src.data.championship_analytics import ChampionshipAnalytics
from src.simulation.engine import BaselineRaceSimulator
from src.simulation.monte_carlo import MonteCarloResult, MonteCarloSimulationEngine
from src.simulation.realism import SimulationRealismAuditor
from src.simulation.state import CarState, CarStatus, RaceMode, RaceState, TrackCondition
from src.simulation.strategy import StrategyEngine
from src.simulation.tyres import CompoundType


def _synthetic_grid(n: int = 20) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "driver_id": f"drv_{i:02d}",
            "constructor_id": f"team_{(i - 1) // 2 + 1}",
            "grid_position": i,
            "predicted_utility": float(n - i) * 0.35,
            "cpi_reliability": 0.95,
            "driver_consistency_cv": 0.003,
        }
        for i in range(1, n + 1)
    ])


def test_sc_vsc_opportunistic_stop_does_not_create_unintended_third_stop():
    """Regression (Fix 2): Opportunistic SC stop on a 2-stop plan rebalances stints instead of adding a 3rd stop."""
    strat = StrategyEngine()
    plan = strat.generate_default_stint_plan(
        total_laps=52,
        grid_position=1,
        circuit_tyre_stress=4.5,
        strategy_archetype="2stop",
    )
    assert plan.total_stops == 2

    race = RaceState(
        current_lap=11,
        total_laps=52,
        circuit_id="silverstone",
        circuit_length_km=5.891,
        base_lap_time=88.5,
        track_condition=TrackCondition.DRY,
        race_mode=RaceMode.SAFETY_CAR,
    )
    car = CarState(
        driver_id="drv_01",
        constructor_id="team_1",
        grid_position=1,
        track_position=1,
        current_compound="medium",
        tyre_age=11,
        pit_stops_count=0,
    )

    # First stop under SC on lap 11
    assert strat.should_pit_now(car, race, plan, stint_deg_rate=0.05) is True
    car.pit_stops_count = 1
    car.tyre_age = 0
    car.current_compound = "hard"

    # Second stop under SC on lap 28
    race.current_lap = 28
    car.tyre_age = 17
    assert strat.should_pit_now(car, race, plan, stint_deg_rate=0.05) is True
    car.pit_stops_count = 2
    car.tyre_age = 0
    car.current_compound = "medium"

    # With 2 planned stops completed, another SC on lap 42 (healthy tyres) must NOT trigger a 3rd stop
    race.current_lap = 42
    car.tyre_age = 14
    assert strat.should_pit_now(car, race, plan, stint_deg_rate=0.05) is False


def test_overtaking_and_incident_feedback_stay_within_realistic_bounds():
    """Regression (Fixes 1 & 3): Clean-flag and full MC Silverstone runs avoid 100+ ping-pong overtakes and 4+ DNFs."""
    grid = _synthetic_grid(20)
    sim = BaselineRaceSimulator(utility_scaling_factor=0.05)

    clean_res = sim.simulate_race(
        event_features=grid,
        total_laps=52,
        circuit_id="silverstone",
        circuit_length_km=5.891,
        base_lap_time=88.5,
        tyre_stress_level=4.5,
        random_seed=42,
        deterministic=False,
        enable_mechanical_failures=False,
        enable_incidents=False,
        enable_safety_car=False,
    )
    assert clean_res.summary_metrics["total_overtakes"] < 90
    assert clean_res.summary_metrics["total_pit_stops"] <= 40

    mc = MonteCarloSimulationEngine(utility_scaling_factor=0.05, n_jobs=1)
    mc_res = mc.run_simulations(
        event_features=grid,
        n_simulations=30,
        total_laps=52,
        circuit_id="silverstone",
        circuit_length_km=5.891,
        base_lap_time=88.5,
        tyre_stress_level=4.5,
        random_seed=42,
    )
    audit = SimulationRealismAuditor.audit_event_frequencies(mc_res)
    assert audit["all_frequencies_plausible"] is True, audit["failure_reasons"]


def test_realism_auditor_rejects_inflated_event_frequencies():
    """Regression (Fix 4): SimulationRealismAuditor must reject 2.58 SC / 117.8 overtake inflation."""
    n = 4
    mat = np.eye(n)
    drivers = [f"d{i}" for i in range(n)]
    fake_mc = MonteCarloResult(
        n_simulations=500,
        drivers=drivers,
        constructors={d: "t1" for d in drivers},
        grid_positions={d: i + 1 for i, d in enumerate(drivers)},
        n_grid=n,
        position_matrix=mat,
        p_win={d: 0.25 for d in drivers},
        p_podium={d: 0.75 for d in drivers},
        p_top5={d: 1.0 for d in drivers},
        p_points={d: 1.0 for d in drivers},
        p_dnf_mech={d: 0.05 for d in drivers},
        p_dnf_inc={d: 0.15 for d in drivers},
        p_dnf_total={d: 0.20 for d in drivers},
        p_classified={d: 0.80 for d in drivers},
        p_unclassified={d: 0.20 for d in drivers},
        expected_position={d: float(i + 1) for i, d in enumerate(drivers)},
        expected_classified_position={d: float(i + 1) for i, d in enumerate(drivers)},
        most_likely_position={d: i + 1 for i, d in enumerate(drivers)},
        median_position={d: float(i + 1) for i, d in enumerate(drivers)},
        std_dev={d: 1.0 for d in drivers},
        entropy={d: 1.0 for d in drivers},
        percentiles={d: {"P05": 1.0, "P10": 1.0, "P25": 1.0, "P50": 2.0, "P75": 3.0, "P90": 4.0, "P95": 4.0, "IQR": 2.0} for d in drivers},
        mcse={d: {"win": 0.01, "podium": 0.01, "points": 0.01, "dnf": 0.01} for d in drivers},
        convergence_traces={},
        event_frequencies={
            "mean_safety_cars_per_race": 2.58,
            "mean_vsc_per_race": 1.48,
            "mean_red_flags_per_race": 0.10,
            "mean_mechanical_dnfs_per_race": 1.29,
            "mean_incident_dnfs_per_race": 3.00,
            "mean_total_dnfs_per_race": 4.29,
            "mean_overtakes_per_race": 117.76,
            "mean_pit_stops_per_race": 56.0,
        },
    )
    audit = SimulationRealismAuditor.audit_event_frequencies(fake_mc)
    assert audit["all_frequencies_plausible"] is False
    assert len(audit["failure_reasons"]) >= 4


def test_sprint_accounting_retained_when_sprints_df_sliced_to_cutoff():
    """Regression (Fix 6): Remaining Sprint rounds (21, 23) must be counted even when df_sprints is sliced <= round 20."""
    rr = pd.DataFrame([
        {"season": 2024, "round": 20, "driver_id": "max_verstappen", "constructor_id": "red_bull", "finish_position": 1, "points": 362.0},
        {"season": 2024, "round": 20, "driver_id": "norris", "constructor_id": "mclaren", "finish_position": 2, "points": 315.0},
    ])
    # Simulate historical_sprints sliced to <= round 20 (contains round 19, not 21 or 23)
    sprints_upto_20 = pd.DataFrame([
        {"season": 2024, "round": 19, "driver_id": "max_verstappen", "constructor_id": "red_bull", "points": 8.0},
    ])
    analytics = ChampionshipAnalytics(df_race_results=rr, df_sprints=sprints_upto_20)
    elim = analytics.compute_elimination_status(season=2024, as_of_round=20, total_rounds=24)
    assert elim.remaining_sprints == 2
    assert elim.max_remaining_points == 120.0  # 4 * 26 GP+FL + 2 * 8 Sprint

    fc = MonteCarloChampionshipForecaster(analytics)
    res = fc.forecast(season=2024, as_of_round=20, total_rounds=24, n_simulations=100, random_seed=42)
    assert res.remaining_sprint_rounds == [21, 23]
    assert res.elimination_report_drivers.max_remaining_points == 120.0
    assert any("fallback_dnf_prob" in lim for lim in res.limitations)
