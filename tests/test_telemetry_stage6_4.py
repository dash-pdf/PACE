"""Stage 6.4 tests: Telemetry Engineering, Clean-Air Controls, and Circuit Calibration Profiles."""

import numpy as np
import pandas as pd

from src.analytics.telemetry import TelemetryFeatureExtractor
from src.features.circuit_geometry import (
    CircuitGeometryAnalysis,
    CornerProfile,
    CurvatureSpectrum,
    StraightSegment,
)
from src.features.cutoff import resolve_prediction_cutoff
from src.features.dpi import calculate_teammate_race_deltas, filter_clean_air_laps
from src.features.pipeline import FeaturePipeline
from src.models.statistical import RidgePositionRegressor
from src.evaluation.metrics import evaluate_race_predictions
from src.simulation.circuit_profiles import (
    CircuitCalibrationProfile,
    get_circuit_profile,
)


def test_telemetry_extractor_enforces_h1_h2_h3_cutoffs_and_no_fabrication():
    """Verify H1 forbids target practice telemetry, H2 excludes FP3, and missing data stays NaN."""
    prac = pd.DataFrame([
        # Target event (2024, 1) FP1, FP2, FP3
        {"season": 2024, "round": 1, "session_type": "FP1", "driver_number": 1, "lap_number": 3, "lap_time_seconds": 91.0, "sector_1_seconds": 29.0, "sector_2_seconds": 38.0, "sector_3_seconds": 24.0, "is_pit_out_lap": False, "st_speed": 325.0, "i1_speed": 290.0, "i2_speed": 305.0},
        {"season": 2024, "round": 1, "session_type": "FP2", "driver_number": 1, "lap_number": 4, "lap_time_seconds": 90.5, "sector_1_seconds": 28.8, "sector_2_seconds": 37.8, "sector_3_seconds": 23.9, "is_pit_out_lap": False, "st_speed": 328.0, "i1_speed": 292.0, "i2_speed": 307.0},
        {"season": 2024, "round": 1, "session_type": "FP3", "driver_number": 1, "lap_number": 5, "lap_time_seconds": 89.8, "sector_1_seconds": 28.5, "sector_2_seconds": 37.5, "sector_3_seconds": 23.8, "is_pit_out_lap": False, "st_speed": 335.0, "i1_speed": 298.0, "i2_speed": 312.0},
        {"season": 2024, "round": 1, "session_type": "FP1", "driver_number": 2, "lap_number": 3, "lap_time_seconds": 91.6, "sector_1_seconds": 29.2, "sector_2_seconds": 38.3, "sector_3_seconds": 24.1, "is_pit_out_lap": False, "st_speed": 320.0, "i1_speed": 288.0, "i2_speed": 302.0},
        # Pit-out lap should be filtered
        {"season": 2024, "round": 1, "session_type": "FP2", "driver_number": 1, "lap_number": 1, "lap_time_seconds": 115.0, "sector_1_seconds": 40.0, "sector_2_seconds": 45.0, "sector_3_seconds": 30.0, "is_pit_out_lap": True, "st_speed": 250.0, "i1_speed": 240.0, "i2_speed": 245.0},
    ])
    prior_laps = pd.DataFrame([
        {"season": 2023, "round": 22, "driver_id": "drv_a", "lap_number": 2, "lap_time_ms": 92000.0},
        {"season": 2023, "round": 22, "driver_id": "drv_a", "lap_number": 3, "lap_time_ms": 92200.0},
        {"season": 2023, "round": 22, "driver_id": "drv_a", "lap_number": 4, "lap_time_ms": 92100.0},
        # Future race lap that must NEVER leak into (2024, 1)
        {"season": 2024, "round": 1, "driver_id": "drv_a", "lap_number": 2, "lap_time_ms": 90000.0},
    ])
    participants = [("drv_a", "team_1"), ("drv_b", "team_1"), ("drv_missing", "team_2")]
    num_map = {"drv_a": 1, "drv_b": 2}

    # H1: target-weekend practice is strictly forbidden
    c_h1 = resolve_prediction_cutoff(2024, 1, horizon="H1")
    df_h1, cov_h1 = TelemetryFeatureExtractor.extract_for_event(
        c_h1, participants, practice_laps=prac, prior_race_laps=prior_laps, driver_number_map=num_map
    )
    assert cov_h1.telemetry_available is False
    assert cov_h1.n_target_practice_laps == 0
    assert df_h1["telem_st_speed_max_kph"].isna().all()
    assert df_h1.loc[df_h1["driver_id"] == "drv_a", "telem_prior_lap_cv"].notna().all()

    # H2: FP1 & FP2 only (excludes FP3 335.0 kph!)
    c_h2 = resolve_prediction_cutoff(2024, 1, horizon="H2")
    df_h2, cov_h2 = TelemetryFeatureExtractor.extract_for_event(
        c_h2, participants, practice_laps=prac, prior_race_laps=prior_laps, driver_number_map=num_map
    )
    assert cov_h2.telemetry_available is True
    assert cov_h2.n_target_practice_laps == 3  # 2 FP1/FP2 laps for drv_a + 1 FP1 for drv_b (pit-out excluded)
    drv_a_h2 = df_h2[df_h2["driver_id"] == "drv_a"].iloc[0]
    assert drv_a_h2["telem_st_speed_max_kph"] == 328.0
    # Missing driver must remain NaN, never fabricated
    drv_m_h2 = df_h2[df_h2["driver_id"] == "drv_missing"].iloc[0]
    assert np.isnan(drv_m_h2["telem_st_speed_max_kph"])
    assert bool(drv_m_h2["telem_available"]) is False

    # H3: includes FP3 (335.0 kph)
    c_h3 = resolve_prediction_cutoff(2024, 1, horizon="H3")
    df_h3, cov_h3 = TelemetryFeatureExtractor.extract_for_event(
        c_h3, participants, practice_laps=prac, prior_race_laps=prior_laps, driver_number_map=num_map
    )
    assert cov_h3.n_target_practice_laps == 4
    assert df_h3.loc[df_h3["driver_id"] == "drv_a", "telem_st_speed_max_kph"].iloc[0] == 335.0


def test_clean_air_teammate_filtering_and_confounder_controls():
    """Verify clean-air lap filtering excludes traffic/lap1/outliers and computes teammate pace delta."""
    rr = pd.DataFrame([
        {"season": 2024, "round": 1, "constructor_id": "team_x", "driver_id": "d1", "finish_position": 1, "is_classified": True, "is_dnf": False, "status": "Finished"},
        {"season": 2024, "round": 1, "constructor_id": "team_x", "driver_id": "d2", "finish_position": 2, "is_classified": True, "is_dnf": False, "status": "Finished"},
    ])
    laps = pd.DataFrame([
        # Lap 1 (excluded)
        {"season": 2024, "round": 1, "driver_id": "d1", "lap_number": 1, "lap_time_ms": 99000.0, "gap_to_ahead_ms": 200.0},
        {"season": 2024, "round": 1, "driver_id": "d2", "lap_number": 1, "lap_time_ms": 99500.0, "gap_to_ahead_ms": 300.0},
        # Lap 2 (clean air for both)
        {"season": 2024, "round": 1, "driver_id": "d1", "lap_number": 2, "lap_time_ms": 90000.0, "gap_to_ahead_ms": 2500.0},
        {"season": 2024, "round": 1, "driver_id": "d2", "lap_number": 2, "lap_time_ms": 90900.0, "gap_to_ahead_ms": 2200.0},
        # Lap 3 (clean air for both)
        {"season": 2024, "round": 1, "driver_id": "d1", "lap_number": 3, "lap_time_ms": 90000.0, "gap_to_ahead_ms": 3000.0},
        {"season": 2024, "round": 1, "driver_id": "d2", "lap_number": 3, "lap_time_ms": 90900.0, "gap_to_ahead_ms": 2800.0},
        # Lap 4 (d2 stuck in dirty air < 1500ms -> excluded)
        {"season": 2024, "round": 1, "driver_id": "d1", "lap_number": 4, "lap_time_ms": 90000.0, "gap_to_ahead_ms": 3500.0},
        {"season": 2024, "round": 1, "driver_id": "d2", "lap_number": 4, "lap_time_ms": 93000.0, "gap_to_ahead_ms": 600.0},
    ])

    clean = filter_clean_air_laps(laps, gap_threshold_ms=1500.0)
    assert 1 not in clean["lap_number"].values
    assert len(clean[clean["driver_id"] == "d2"]) == 2

    deltas = calculate_teammate_race_deltas(rr, laps_df=laps)
    d1_row = deltas[deltas["driver_id"] == "d1"].iloc[0]
    assert bool(d1_row["clean_air_available"]) is True
    assert int(d1_row["clean_air_laps_count"]) == 2
    assert np.isclose(d1_row["clean_air_pace_delta_pct"], -0.01, atol=1e-6)

    # Without laps_df, clean_air_available must be False and delta NaN
    deltas_no_laps = calculate_teammate_race_deltas(rr, laps_df=None)
    assert bool(deltas_no_laps.iloc[0]["clean_air_available"]) is False
    assert np.isnan(deltas_no_laps.iloc[0]["clean_air_pace_delta_pct"])


def test_reusable_circuit_calibration_profiles_preserve_vegas_and_tum():
    """Verify Las Vegas calibration is preserved as a reusable profile and TUM enrichment works."""
    vegas_a = get_circuit_profile("vegas")
    vegas_b = get_circuit_profile("las_vegas")
    assert vegas_a == vegas_b
    assert vegas_a.circuit_id == "vegas"
    assert vegas_a.length_km == 6.201
    assert vegas_a.longest_straight_m == 1900.0
    assert vegas_a.pit_transit_loss_s == 20.5
    assert vegas_a.tyre_warmup_latency_laps == 2.5
    assert vegas_a.is_calibrated_profile is True

    monaco = get_circuit_profile("monaco")
    monza = get_circuit_profile("monza")
    assert monaco.downforce_demand > monza.downforce_demand

    unknown = get_circuit_profile("unknown_test_track")
    assert unknown.is_calibrated_profile is False

    # TUM geometry enrichment (REQ-D2)
    analysis = CircuitGeometryAnalysis(
        circuit_id="silverstone",
        tum_circuit_name="Silverstone",
        is_canonical_f1=True,
        df_geometry=pd.DataFrame(),
        df_raceline=None,
        corners=[CornerProfile(1, "right", "high", 100.0, 150.0, 200.0, 100.0, 200.0, 0.005, 15.0)],
        straights=[StraightSegment(1, 300.0, 1070.0, 770.0)],
        spectrum=CurvatureSpectrum(low_speed_pct=15.0, medium_speed_pct=25.0, high_speed_pct=25.0, straight_pct=35.0),
        track_length_m=5891.0,
        raceline_length_m=5860.0,
        closure_error_m=0.5,
        min_width_m=11.0,
        max_width_m=16.0,
        mean_width_m=13.5,
        longest_straight_m=770.0,
        source_commit="tum-test",
    )
    enriched = CircuitCalibrationProfile.from_tum_geometry(analysis)
    assert enriched.length_km == 5.891
    assert enriched.longest_straight_m == 770.0
    assert 1.0 <= enriched.downforce_demand <= 5.0
