"""Targeted regression tests for PACE solo incident modelling and DNF calibration."""

import numpy as np
import pandas as pd

from src.simulation.engine import BaselineRaceSimulator
from src.simulation.events import EventType
from src.simulation.incidents import IncidentEngine, IncidentSeverity, NeutralisationTrigger
from src.simulation.state import CarState, CarStatus, RaceMode, RaceState, TrackCondition


def _synthetic_grid(n: int = 12) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "driver_id": f"drv_{i:02d}",
            "constructor_id": f"team_{(i - 1) // 2 + 1}",
            "grid_position": i,
            "predicted_utility": float(n - i) * 0.30,
            "cpi_reliability": 0.95,
            "driver_consistency_cv": 0.003,
        }
        for i in range(1, n + 1)
    ])


def test_solo_incident_green_flag_and_exclusion_gating():
    """Verify solo incidents only evaluate under GREEN on lap >= 2 and exclude SC/VSC/RedFlag/restart."""
    engine = IncidentEngine(base_lap_incident_rate=1.0)
    car = CarState("verstappen", "red_bull", 1, 1)
    rng = np.random.RandomState(42)

    # Lap 1 excluded (handled by Turn 1 scramble)
    race_lap1 = RaceState(current_lap=1, total_laps=50, circuit_id="silverstone", circuit_length_km=5.891, base_lap_time=88.5)
    assert engine.evaluate_solo_incident(car, race_lap1, rng=rng) is None

    # SC, VSC, RED_FLAG excluded
    for mode in (RaceMode.SAFETY_CAR, RaceMode.VSC, RaceMode.RED_FLAG):
        race_mode = RaceState(
            current_lap=10, total_laps=50, circuit_id="silverstone", circuit_length_km=5.891, base_lap_time=88.5, race_mode=mode
        )
        assert engine.evaluate_solo_incident(car, race_mode, rng=rng) is None

    # SC restart lap excluded
    race_restart = RaceState(
        current_lap=15, total_laps=50, circuit_id="silverstone", circuit_length_km=5.891, base_lap_time=88.5,
        race_mode=RaceMode.GREEN, sc_restart_lap=15
    )
    assert engine.evaluate_solo_incident(car, race_restart, rng=rng) is None

    # Deterministic mode excluded
    race_green = RaceState(
        current_lap=16, total_laps=50, circuit_id="silverstone", circuit_length_km=5.891, base_lap_time=88.5,
        race_mode=RaceMode.GREEN, sc_restart_lap=15
    )
    assert engine.evaluate_solo_incident(car, race_green, rng=rng, deterministic=True) is None

    # Active car on GREEN lap >= 2 outside restart lap IS evaluated
    # Use base_lap_incident_rate=0.05 (at clip ceiling) so 50 draws reliably trigger at least once
    engine_high = IncidentEngine(base_lap_incident_rate=0.05)
    hits = []
    for i in range(100):
        c = CarState("verstappen", "red_bull", 1, 1)
        r = RaceState(current_lap=16, total_laps=50, circuit_id="silverstone", circuit_length_km=5.891, base_lap_time=88.5)
        res = engine_high.evaluate_solo_incident(c, r, rng=np.random.RandomState(i))
        if res is not None:
            hits.append(res)
    assert len(hits) > 0


def test_solo_incident_consequences_and_neutralisation_tiers():
    """Verify spin, damage+time loss, terminal DNF, and stranded SC/VSC dispatch are distinct and consistent."""
    engine = IncidentEngine(base_lap_incident_rate=0.05)

    seen_spin = False
    seen_damage = False
    seen_terminal_stranded = False
    seen_terminal_safe = False

    for seed in range(500):
        car = CarState("norris", "mclaren", 2, 2)
        race = RaceState(current_lap=20, total_laps=52, circuit_id="silverstone", circuit_length_km=5.891, base_lap_time=88.5)
        res = engine.evaluate_solo_incident(car, race, rng=np.random.RandomState(seed))
        if res is None:
            continue

        assert car.incident_involvement_count == 1
        if res.severity == IncidentSeverity.SOLO_SPIN:
            seen_spin = True
            assert car.status == CarStatus.ACTIVE
            assert car.damage_factor == 0.0
            assert res.time_loss_s > 0.0
            assert res.neutralisation_recommended == NeutralisationTrigger.NONE
        elif res.severity == IncidentSeverity.MINOR_AERO_DAMAGE:
            seen_damage = True
            assert car.status == CarStatus.ACTIVE
            assert car.damage_factor > 0.0
            assert res.time_loss_s > 0.0
            assert res.debris_generated is True
            assert res.neutralisation_recommended == NeutralisationTrigger.NONE
        elif res.severity == IncidentSeverity.SUSPENSION_TERMINAL:
            assert car.status == CarStatus.DNF_INCIDENT
            assert car.retirement_lap == 20
            assert res.debris_generated is True
            if res.is_stranded:
                seen_terminal_stranded = True
                assert res.neutralisation_recommended in (NeutralisationTrigger.SAFETY_CAR, NeutralisationTrigger.VSC)
            else:
                seen_terminal_safe = True
                assert res.neutralisation_recommended == NeutralisationTrigger.NONE

        if seen_spin and seen_damage and seen_terminal_stranded and seen_terminal_safe:
            break

    assert seen_spin and seen_damage and seen_terminal_stranded and seen_terminal_safe


def test_solo_incident_reproducibility_and_no_duplicate_processing():
    """Verify identical seeds reproduce identical incident logs and retired cars are never re-processed."""
    grid = _synthetic_grid(12)
    inc1 = IncidentEngine(base_lap_incident_rate=0.008)
    inc2 = IncidentEngine(base_lap_incident_rate=0.008)

    sim1 = BaselineRaceSimulator(incident_engine=inc1)
    sim2 = BaselineRaceSimulator(incident_engine=inc2)

    res1 = sim1.simulate_race(grid, total_laps=40, circuit_id="silverstone", random_seed=123)
    res2 = sim2.simulate_race(grid, total_laps=40, circuit_id="silverstone", random_seed=123)

    events1 = [(e.lap, e.driver_id, e.details.get("incident_type"), e.details.get("severity"))
               for e in res1.events if e.event_type == EventType.INCIDENT]
    events2 = [(e.lap, e.driver_id, e.details.get("incident_type"), e.details.get("severity"))
               for e in res2.events if e.event_type == EventType.INCIDENT]
    assert events1 == events2
    assert len(events1) > 0

    # No driver should ever have an incident after their retirement lap
    ret_laps = {}
    for _, row in res1.final_classification.iterrows():
        if row["status"] in ("dnf_mechanical", "dnf_incident"):
            ret_laps[row["driver_id"]] = int(row["laps_completed"]) + 1

    for ev in res1.events:
        if ev.event_type == EventType.INCIDENT and ev.driver_id in ret_laps:
            assert ev.lap <= ret_laps[ev.driver_id]


def test_solo_incidents_coexist_with_overtaking_and_reliability():
    """Verify solo incidents coexist with mechanical failures and overtaking without feedback inflation."""
    grid = _synthetic_grid(20)
    sim = BaselineRaceSimulator()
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
    assert res.summary_metrics["total_overtakes"] < 90
    assert res.summary_metrics["safety_car_deployments"] <= 3
    assert "non_retirement_incidents" in res.summary_metrics
