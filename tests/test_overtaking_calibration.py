"""Targeted regression tests for PACE overtaking model calibration."""

import pandas as pd

from src.simulation.engine import BaselineRaceSimulator
from src.simulation.events import EventType
from src.simulation.state import CarState, RaceMode, RaceState, TrackCondition
from src.simulation.traffic import CIRCUIT_DRS_PROFILES, TrafficOvertakingEngine


def _equal_pace_grid(n: int = 12) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "driver_id": f"drv_{i:02d}",
            "constructor_id": f"team_{(i - 1) // 2 + 1}",
            "grid_position": i,
            "predicted_utility": float(n - i) * 0.20,
            "cpi_reliability": 0.95,
            "driver_consistency_cv": 0.008,  # Elevated lap-to-lap noise to test noise isolation
        }
        for i in range(1, n + 1)
    ])


def test_attack_eligibility_requires_true_pace_advantage():
    """Verify attempt_overtake rejects moves when net_pace_delta < 0.25 even with tyre_age_diff >= 5."""
    traffic = TrafficOvertakingEngine()
    cfg = CIRCUIT_DRS_PROFILES["silverstone"]
    attacker = CarState("att", "t1", 2, 2, tyre_age=10)
    defender = CarState("def", "t2", 1, 1, tyre_age=15)  # +5 laps -> +0.175s tyre grip

    # Attacker is 0.20s/lap slower in base pace, no DRS -> net_pace_delta = -0.20 + 0.175 = -0.025 < 0.25
    res = traffic.attempt_overtake(
        attacker=attacker,
        defender=defender,
        attacker_pace=89.20,
        defender_pace=89.00,
        gap_ahead=0.40,
        has_drs=False,
        defender_has_drs=False,
        sector=2,
        config=cfg,
        deterministic=True,
    )
    assert res.attempted is False
    assert res.success is False

    # With DRS (+0.35s) and +0.20s true pace -> net_pace_delta = +0.725 >= 0.25 -> eligible
    res_fast = traffic.attempt_overtake(
        attacker=attacker,
        defender=defender,
        attacker_pace=88.80,
        defender_pace=89.00,
        gap_ahead=0.40,
        has_drs=True,
        defender_has_drs=False,
        sector=2,
        config=cfg,
        deterministic=True,
    )
    assert res_fast.attempted is True
    assert res_fast.net_pace_delta > 0.25


def test_drs_blocked_under_safety_car_and_wet_track():
    """Verify DRS eligibility respects Safety Car, VSC, Lap 1, and Wet track states."""
    traffic = TrafficOvertakingEngine()
    assert traffic.is_drs_eligible(0.5, RaceMode.GREEN, 5, TrackCondition.DRY) is True
    assert traffic.is_drs_eligible(0.5, RaceMode.SAFETY_CAR, 5, TrackCondition.DRY) is False
    assert traffic.is_drs_eligible(0.5, RaceMode.VSC, 5, TrackCondition.DRY) is False
    assert traffic.is_drs_eligible(0.5, RaceMode.GREEN, 1, TrackCondition.DRY) is False
    assert traffic.is_drs_eligible(0.5, RaceMode.GREEN, 5, TrackCondition.WET) is False
    assert traffic.is_drs_eligible(1.05, RaceMode.GREEN, 5, TrackCondition.DRY) is False


def test_noise_isolation_and_pair_cooldown_prevent_ping_pong_overtakes():
    """Verify high lap-to-lap consistency CV does not inflate overtakes or cause pair ping-pong."""
    grid = _equal_pace_grid(12)
    sim = BaselineRaceSimulator(utility_scaling_factor=0.05)

    res = sim.simulate_race(
        event_features=grid,
        total_laps=52,
        circuit_id="silverstone",
        circuit_length_km=5.891,
        base_lap_time=88.5,
        tyre_stress_level=4.5,
        random_seed=42,
        deterministic=False,
    )
    ot_events = [e for e in res.events if e.event_type == EventType.OVERTAKE]
    assert len(ot_events) < 60

    # Verify no pair immediately swaps back within <= 3 laps
    last_pass_lap = {}
    for ev in ot_events:
        att = ev.details["attacker"]
        defn = ev.details["defender"]
        prev = last_pass_lap.get((defn, att))
        if prev is not None:
            assert (ev.lap - prev) >= 4
        last_pass_lap[(att, defn)] = ev.lap
