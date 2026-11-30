"""PACE Stage 6.1: Universal Temporal Isolation, Participant Discovery & Leakage Tests."""

import numpy as np
import pandas as pd
import pytest

from src.data.event_availability import EventDataAuditor, EventSupportStatus
from src.features.cutoff import (
    IsolationMode,
    filter_prior_records,
    filter_target_practice_laps,
    filter_target_qualifying,
    filter_target_sprint,
    resolve_prediction_cutoff,
)
from src.features.pipeline import FEATURE_COLUMNS, OUTCOME_COLUMNS, FeaturePipeline


def _build_synthetic_datasets():
    """Construct minimal multi-season synthetic datasets for deterministic leakage testing."""
    drivers = ["max_verstappen", "leclerc", "norris", "hamilton", "sainz", "piastri"]
    constructors = {
        "max_verstappen": "red_bull",
        "leclerc": "ferrari",
        "sainz": "ferrari",
        "norris": "mclaren",
        "piastri": "mclaren",
        "hamilton": "mercedes",
    }
    numbers = {
        "max_verstappen": 1,
        "leclerc": 16,
        "sainz": 55,
        "norris": 4,
        "piastri": 81,
        "hamilton": 44,
    }

    rr_rows, q_rows, lap_rows, app_rows = [], [], [], []
    for season in [2023, 2024]:
        for rnd in range(1, 7):
            c_id = "yas_marina" if rnd == 6 else "bahrain"
            for idx, d in enumerate(drivers):
                pos = idx + 1
                rr_rows.append({
                    "season": season,
                    "round": rnd,
                    "driver_id": d,
                    "constructor_id": constructors[d],
                    "grid_position": pos,
                    "finish_position": pos,
                    "is_classified": True,
                    "is_dnf": False,
                    "status": "Finished",
                    "points": max(0.0, 25.0 - idx * 3),
                })
                q_rows.append({
                    "season": season,
                    "round": rnd,
                    "driver_id": d,
                    "constructor_id": constructors[d],
                    "qualifying_position": pos,
                    "q1_time_ms": 90000.0 + idx * 200.0,
                    "q2_time_ms": 89500.0 + idx * 200.0,
                    "q3_time_ms": 89000.0 + idx * 200.0,
                })
                for lap in [1, 2, 3]:
                    lap_rows.append({
                        "season": season,
                        "round": rnd,
                        "lap_number": lap,
                        "driver_id": d,
                        "position": pos,
                        "lap_time_ms": 91000.0 + idx * 150.0 + lap * 20.0,
                    })
                app_rows.append({
                    "driver_id": d,
                    "circuit_id": c_id,
                    "season": season,
                    "round": rnd,
                    "finish_position": pos,
                    "qualifying_position": pos,
                    "is_dnf": False,
                })

    prac_rows = []
    for sess, base_t in [("FP1", 92.0), ("FP2", 91.0), ("FP3", 90.0)]:
        for idx, d in enumerate(drivers):
            prac_rows.append({
                "season": 2024,
                "round": 4,
                "session_type": sess,
                "driver_number": numbers[d],
                "lap_number": 5,
                "lap_time_seconds": base_t + idx * 0.2,
            })

    circ_chars = pd.DataFrame([
        {
            "circuit_id": "bahrain",
            "circuit_length_km": 5.412,
            "overtaking_difficulty": 0.4,
            "tyre_stress_level": 0.7,
            "downforce_level": 0.6,
            "altitude_m": 10.0,
        },
        {
            "circuit_id": "yas_marina",
            "circuit_length_km": 5.281,
            "overtaking_difficulty": 0.5,
            "tyre_stress_level": 0.5,
            "downforce_level": 0.6,
            "altitude_m": 5.0,
        },
    ])

    return (
        pd.DataFrame(rr_rows),
        pd.DataFrame(q_rows),
        pd.DataFrame(lap_rows),
        pd.DataFrame(app_rows),
        circ_chars,
        pd.DataFrame(prac_rows),
    )


def test_inference_without_target_race_results_and_xy_separation():
    """Inference must succeed without target race_results, and X must contain zero outcome columns."""
    rr, q, laps, app, circ, prac = _build_synthetic_datasets()
    # Remove target event (2024 Round 4) from race_results completely
    rr_no_target = rr[~((rr["season"] == 2024) & (rr["round"] == 4))].copy()

    pipe = FeaturePipeline(rr_no_target, q, laps, app, circ, historical_practice_laps=prac)
    bundle = pipe.compile_event_bundle(2024, 4, horizon="H3")

    assert not bundle.X.empty
    assert bundle.y is None
    for col in OUTCOME_COLUMNS:
        assert col not in bundle.X.columns
    assert list(bundle.X.columns) == FEATURE_COLUMNS
    assert bundle.metadata["participant_source"].iloc[0] == "TARGET_QUALIFYING"
    assert bundle.metadata["participant_coverage_status"].iloc[0] == "CONFIRMED"

    # Also verify compile_features_for_event defaults to include_outcomes=False (safe inference default)
    inf_default_df = pipe.compile_features_for_event(2024, 4, horizon="H3")
    for col in OUTCOME_COLUMNS:
        assert col not in inf_default_df.columns

    # Explicit opt-in include_outcomes=True attaches outcomes when available
    pipe_with_rr = FeaturePipeline(rr, q, laps, app, circ, historical_practice_laps=prac)
    train_df = pipe_with_rr.compile_features_for_event(2024, 4, horizon="H3", include_outcomes=True)
    for col in OUTCOME_COLUMNS:
        assert col in train_df.columns

    # Also verify H2 inference without outcomes
    inf_df = pipe.compile_features_for_event(2024, 4, horizon="H2", include_outcomes=False)
    for col in OUTCOME_COLUMNS:
        assert col not in inf_df.columns
    assert inf_df["participant_source"].iloc[0] == "TARGET_PRACTICE"


@pytest.mark.parametrize("horizon", ["H1", "H2", "H3"])
def test_zero_temporal_leakage_bitwise_identical(horizon):
    """Mutating target race outcomes, target laps, and future rounds must not change X."""
    rr, q, laps, app, circ, prac = _build_synthetic_datasets()
    pipe_clean = FeaturePipeline(rr, q, laps, app, circ, historical_practice_laps=prac)
    bundle_clean = pipe_clean.compile_event_bundle(2024, 4, horizon=horizon)

    # Corrupt target race (2024 R4) and future rounds (> 2024 R4)
    rr_mut = rr.copy()
    fut_mask_rr = (rr_mut["season"] == 2024) & (rr_mut["round"] >= 4)
    rr_mut.loc[fut_mask_rr, "finish_position"] = 20
    rr_mut.loc[fut_mask_rr, "is_dnf"] = True

    laps_mut = laps.copy()
    fut_mask_laps = (laps_mut["season"] == 2024) & (laps_mut["round"] >= 4)
    laps_mut.loc[fut_mask_laps, "lap_time_ms"] = 999999.0

    q_mut = q.copy()
    fut_mask_q = (q_mut["season"] == 2024) & (q_mut["round"] > 4)
    q_mut.loc[fut_mask_q, "qualifying_position"] = 20

    pipe_mut = FeaturePipeline(rr_mut, q_mut, laps_mut, app, circ, historical_practice_laps=prac)
    bundle_mut = pipe_mut.compile_event_bundle(2024, 4, horizon=horizon)

    pd.testing.assert_frame_equal(bundle_clean.X, bundle_mut.X)


def test_exact_horizon_session_boundaries():
    """Verify H1 sees no weekend sessions, H2 sees FP1/FP2 only, and H3 sees FP1-FP3+Qualy."""
    rr, q, laps, app, circ, prac = _build_synthetic_datasets()
    pipe = FeaturePipeline(rr, q, laps, app, circ, historical_practice_laps=prac)

    b_h1 = pipe.compile_event_bundle(2024, 4, horizon="H1")
    assert b_h1.metadata["practice_best_ms"].isna().all()
    assert b_h1.cutoff.allowed_target_sessions == ()

    b_h2 = pipe.compile_event_bundle(2024, 4, horizon="H2")
    # FP2 best for verstappen (idx=0) is 91.0s = 91000ms (FP3 90.0s must NOT be visible!)
    ver_h2 = b_h2.metadata[b_h2.metadata["driver_id"] == "max_verstappen"]["practice_best_ms"].iloc[0]
    assert ver_h2 == pytest.approx(91000.0)
    assert not b_h2.cutoff.is_session_allowed("FP3")
    assert not b_h2.cutoff.is_session_allowed("Qualifying")

    b_h3 = pipe.compile_event_bundle(2024, 4, horizon="H3")
    # FP3 best for verstappen is 90.0s = 90000ms
    ver_h3 = b_h3.metadata[b_h3.metadata["driver_id"] == "max_verstappen"]["practice_best_ms"].iloc[0]
    assert ver_h3 == pytest.approx(90000.0)
    assert b_h3.cutoff.is_session_allowed("Qualifying")
    assert not b_h3.cutoff.is_session_allowed("Race")


def test_participant_discovery_hierarchy_and_fallback_flag():
    """Verify official entry list, fallback prior-round + substitutions, and explicit flagging."""
    rr, q, laps, app, circ, prac = _build_synthetic_datasets()
    pipe = FeaturePipeline(rr, q, laps, app, circ)

    # 1. Official entry list takes precedence
    custom_entry = [("max_verstappen", "red_bull"), ("leclerc", "ferrari")]
    b_official = pipe.compile_event_bundle(2024, 2, horizon="H1", entry_list=custom_entry)
    assert len(b_official.X) == 2
    assert b_official.metadata["participant_source"].iloc[0] == "OFFICIAL_ENTRY_LIST"
    assert b_official.metadata["participant_coverage_status"].iloc[0] == "CONFIRMED"

    # 2. H1 fallback uses prior round + documented substitutions (2024 R2: Bearman for Sainz)
    b_fallback = pipe.compile_event_bundle(2024, 2, horizon="H1")
    assert b_fallback.metadata["participant_source"].iloc[0] == "PRIOR_ROUND_PLUS_SUBSTITUTIONS"
    assert b_fallback.metadata["participant_coverage_status"].iloc[0] == "FALLBACK_PRIOR_ROUND"
    drivers_r2 = set(b_fallback.metadata["driver_id"])
    assert "bearman" in drivers_r2
    assert "sainz" not in drivers_r2


def test_availability_time_isolation_honesty():
    """retrieved_at alone never yields AS_KNOWN_AT_THE_TIME; requires verified snapshot evidence."""
    cutoff_default = resolve_prediction_cutoff(2024, 4, horizon="H3", cutoff_timestamp_utc="2024-04-06T07:00:00Z")
    assert cutoff_default.isolation_mode == IsolationMode.EVENT_TIME_ONLY

    cutoff_snap = resolve_prediction_cutoff(
        2024,
        4,
        horizon="H3",
        cutoff_timestamp_utc="2024-04-06T07:00:00Z",
        has_verified_publication_snapshot=True,
    )
    assert cutoff_snap.isolation_mode == IsolationMode.AS_KNOWN_AT_THE_TIME


def test_sprint_weekend_chronology_isolation():
    """Sprint results must not leak into standard H3; only permitted if prior & explicitly enabled."""
    sessions_df = pd.DataFrame([
        {"season": 2024, "round": 5, "session_type": "fp1", "start_time_utc": "2024-04-19T03:30:00+00:00"},
        {"season": 2024, "round": 5, "session_type": "sprint_qualifying", "start_time_utc": "2024-04-19T07:30:00+00:00"},
        {"season": 2024, "round": 5, "session_type": "sprint", "start_time_utc": "2024-04-20T03:00:00+00:00"},
        {"season": 2024, "round": 5, "session_type": "qualifying", "start_time_utc": "2024-04-20T07:00:00+00:00"},
        {"season": 2024, "round": 5, "session_type": "race", "start_time_utc": "2024-04-21T07:00:00+00:00"},
    ])
    sprint_df = pd.DataFrame([{"season": 2024, "round": 5, "driver_id": "max_verstappen", "finish_position": 1}])

    # Standard H3 forbids Sprint
    c_std = resolve_prediction_cutoff(2024, 5, horizon="H3", sessions_df=sessions_df, include_prior_sprint=False)
    assert c_std.is_sprint_weekend is True
    assert not c_std.is_session_allowed("sprint")
    assert filter_target_sprint(sprint_df, c_std).empty

    # H3 with explicit policy allows Sprint only because Sprint preceded Qualifying
    c_pol = resolve_prediction_cutoff(2024, 5, horizon="H3", sessions_df=sessions_df, include_prior_sprint=True)
    assert c_pol.is_session_allowed("sprint")
    assert len(filter_target_sprint(sprint_df, c_pol)) == 1

    # H2 strictly forbids Sprint even if include_prior_sprint=True
    c_h2 = resolve_prediction_cutoff(2024, 5, horizon="H2", sessions_df=sessions_df, include_prior_sprint=True)
    assert not c_h2.is_session_allowed("sprint")


def test_historical_circuit_layout_and_event_availability():
    """Verify era-accurate CanonicalCircuitLayout resolution and EventDataAuditor classification."""
    rr, q, laps, app, circ, prac = _build_synthetic_datasets()
    pipe = FeaturePipeline(rr, q, laps, app, circ)

    # 2024 R6 is yas_marina -> yas_marina:2021_present (5.281 km)
    b_2024 = pipe.compile_event_bundle(2024, 6, horizon="H3")
    assert b_2024.metadata["layout_id"].iloc[0] == "yas_marina:2021_present"
    assert b_2024.X["circuit_length_km"].iloc[0] == pytest.approx(5.281)

    auditor = EventDataAuditor()
    # Unsupported pre-1950 season
    av_unsup = auditor.audit_event(1949, 1, "H1", "silverstone", rr, q, laps)
    assert av_unsup.status == EventSupportStatus.UNSUPPORTED_EVENT

    # Insufficient prior events (2023 Round 1 has 0 prior events)
    av_insuff = auditor.audit_event(2023, 1, "H1", "bahrain", rr, q, laps, participant_count=6, min_train_events=5)
    assert av_insuff.status == EventSupportStatus.INSUFFICIENT_DATA
