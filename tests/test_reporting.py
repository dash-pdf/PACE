"""Stage 6.3 tests for generalized production reporting and universal race-prediction CLI."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import main as pace_main
from src.data.event_availability import EventDataAvailability, EventSupportStatus
from src.features.cutoff import IsolationMode, PredictionCutoff, resolve_prediction_cutoff
from src.features.pipeline import FeaturePipeline
from src.reporting.generator import PredictionReportGenerator, slugify_event_name
from src.simulation.monte_carlo import MonteCarloSimulationEngine


def _build_synthetic_datasets(n_events: int = 7, n_drivers: int = 12):
    """Build deterministic multi-event synthetic datasets with zero future leakage."""
    drivers = [f"drv_{i:02d}" for i in range(1, n_drivers + 1)]
    constructors = [f"team_{(i - 1) // 2 + 1}" for i in range(1, n_drivers + 1)]

    rr_rows = []
    q_rows = []
    lap_rows = []
    app_rows = []

    events = [
        (2023, 1, "bahrain", "Bahrain Grand Prix"),
        (2023, 2, "jeddah", "Saudi Arabian Grand Prix"),
        (2023, 3, "albert_park", "Australian Grand Prix"),
        (2024, 1, "bahrain", "Bahrain Grand Prix"),
        (2024, 2, "jeddah", "Saudi Arabian Grand Prix"),
        (2024, 12, "silverstone", "British Grand Prix"),
        (2024, 13, "hungaroring", "Hungarian Grand Prix"),
    ][:n_events]

    for season, round_num, circuit_id, event_name in events:
        for idx, (d_id, c_id) in enumerate(zip(drivers, constructors), start=1):
            rr_rows.append({
                "season": season,
                "round": round_num,
                "circuit_id": circuit_id,
                "event_name": event_name,
                "driver_id": d_id,
                "constructor_id": c_id,
                "driver_number": idx,
                "grid_position": idx,
                "finish_position": idx,
                "points": max(0.0, 26.0 - 2.0 * idx),
                "status": "Finished",
                "laps_completed": 55,
                "is_classified": True,
            })
            q_rows.append({
                "season": season,
                "round": round_num,
                "circuit_id": circuit_id,
                "driver_id": d_id,
                "constructor_id": c_id,
                "qualifying_position": idx,
                "q1_time_ms": 90000.0 + idx * 120.0,
                "q2_time_ms": 89500.0 + idx * 120.0,
                "q3_time_ms": 89000.0 + idx * 120.0 if idx <= 10 else np.nan,
            })
            lap_rows.append({
                "season": season,
                "round": round_num,
                "circuit_id": circuit_id,
                "driver_id": d_id,
                "driver_number": idx,
                "lap_number": 5,
                "lap_time_seconds": 91.0 + idx * 0.15,
                "compound": "MEDIUM",
                "stint": 1,
                "tyre_life": 5,
                "is_accurate": True,
            })
            app_rows.append({
                "season": season,
                "round": round_num,
                "circuit_id": circuit_id,
                "driver_id": d_id,
                "constructor_id": c_id,
                "finish_position": idx,
                "grid_position": idx,
            })

    circ_df = pd.DataFrame([
        {
            "circuit_id": cid,
            "circuit_length_km": 5.4,
            "overtaking_difficulty": 0.45,
            "tyre_stress_level": 3.0,
            "downforce_level": 3.0,
            "altitude_m": 100.0,
            "fuel_sensitivity": 0.05,
        }
        for cid in ["bahrain", "jeddah", "albert_park", "silverstone", "hungaroring"]
    ])

    return (
        pd.DataFrame(rr_rows),
        pd.DataFrame(q_rows),
        pd.DataFrame(lap_rows),
        pd.DataFrame(app_rows),
        circ_df,
    )


def test_report_generator_exports_complete_outcome_free_artifacts(tmp_path: Path):
    """Verify JSON & Markdown report structure, probabilities, explanations, cutoff, and limitations."""
    rr, q, laps, app, circ = _build_synthetic_datasets()
    pipeline = FeaturePipeline(rr, q, laps, app, circ)
    bundle = pipeline.compile_event_bundle(season=2024, round_num=12, horizon="H3")

    event_df = bundle.X.copy()
    event_df["driver_id"] = bundle.metadata["driver_id"].values
    event_df["constructor_id"] = bundle.metadata["constructor_id"].values
    event_df["predicted_utility"] = -event_df["grid_position"].astype(float)

    mc_engine = MonteCarloSimulationEngine(utility_scaling_factor=0.05, n_jobs=1)
    mc_result = mc_engine.run_simulations(
        event_features=event_df,
        n_simulations=40,
        total_laps=15,
        circuit_id="silverstone",
        circuit_length_km=5.891,
        base_lap_time=88.0,
        tyre_stress_level=3.5,
        random_seed=123,
    )

    availability = EventDataAvailability(
        season=2024,
        round_num=12,
        circuit_id="silverstone",
        layout_id="silverstone_2011_present",
        horizon="H3",
        status=EventSupportStatus.SUPPORTED_MISSING_OPTIONAL,
        prior_events_count=5,
        has_target_qualifying=True,
        has_target_practice=False,
        has_prior_laps=True,
        has_tum_geometry=True,
        tum_layout_compatible=True,
        missing_optional_features=["target_practice_laps"],
        blocking_reasons=[],
        notes="Practice session telemetry unavailable; H3 qualifying signal intact.",
    )
    cutoff = resolve_prediction_cutoff(season=2024, round_num=12, horizon="H3")

    generator = PredictionReportGenerator(output_dir=tmp_path)
    out = generator.export(
        mc_result=mc_result,
        cutoff=cutoff,
        availability=availability,
        event_name="British Grand Prix",
        random_seed=123,
        event_features=event_df,
    )

    md_path = Path(out["markdown_path"])
    json_path = Path(out["json_path"])
    assert md_path.exists()
    assert json_path.exists()
    assert md_path.name == "round_12_british_grand_prix_H3_briefing.md"
    assert json_path.name == "round_12_british_grand_prix_H3_prediction.json"
    assert md_path.parent.name == "2024"

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["cutoff"]["horizon"] == "H3"
    assert payload["cutoff"]["isolation_mode"] == IsolationMode.EVENT_TIME_ONLY.value
    assert payload["data_coverage"]["status"] == EventSupportStatus.SUPPORTED_MISSING_OPTIONAL.value
    assert "target_practice_laps" in payload["data_coverage"]["missing_optional_features"]
    assert payload["simulation"]["n_simulations"] == 40
    assert payload["simulation"]["random_seed"] == 123
    assert any("EVENT_TIME_ONLY" in lim for lim in payload["limitations"])
    assert any("target_practice_laps" in lim for lim in payload["limitations"])

    preds = payload["predictions"]
    assert len(preds) == 12
    assert [p["predicted_rank"] for p in preds] == list(range(1, 13))
    first = preds[0]
    assert "finish_position" not in first
    assert "target_rank" not in first
    assert abs(sum(first["position_distribution"]) - 1.0) < 1e-4
    for key in ("p_win", "p_podium", "p_top5", "p_points", "p_dnf_mech", "p_dnf_inc", "p_dnf_total"):
        assert 0.0 <= first[key] <= 1.0
    for u_key in ("p05", "p95", "iqr", "std_dev", "entropy", "mcse_win"):
        assert u_key in first["uncertainty"]
    assert first["explanation"] is not None
    assert len(first["explanation"]["attributions"]) >= 1

    md_text = md_path.read_text(encoding="utf-8")
    assert "British Grand Prix" in md_text
    assert "EVENT_TIME_ONLY" in md_text
    assert "target_practice_laps" in md_text
    assert "Predicted Finishing Order" in md_text


def test_universal_cli_predict_race_with_event_and_export(tmp_path: Path, monkeypatch):
    """Verify main.py --predict-race --event --horizon --monte-carlo --seed --export-report E2E."""
    rr, q, laps, app, circ = _build_synthetic_datasets()

    # Write synthetic parquet datasets under tmp_path and redirect relative parquet reads
    hist_dir = tmp_path / "data" / "historical"
    dc_dir = hist_dir / "driver_circuit"
    dc_dir.mkdir(parents=True, exist_ok=True)
    rr.to_parquet(hist_dir / "historical_race_results.parquet", index=False)
    q.to_parquet(hist_dir / "historical_qualifying.parquet", index=False)
    laps.to_parquet(hist_dir / "historical_laps.parquet", index=False)
    app.to_parquet(dc_dir / "driver_circuit_appearances.parquet", index=False)
    circ.to_parquet(dc_dir / "circuit_characteristics.parquet", index=False)

    monkeypatch.chdir(tmp_path)
    report_dir = tmp_path / "reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--predict-race",
            "--target-season", "2024",
            "--event", "British Grand Prix",
            "--horizon", "H2",
            "--monte-carlo", "30",
            "--laps", "12",
            "--seed", "77",
            "--export-report",
            "--report-dir", str(report_dir),
        ],
    )

    rc = pace_main.main()
    assert rc == 0

    expected_slug = slugify_event_name("British Grand Prix")
    json_path = report_dir / "2024" / f"round_12_{expected_slug}_H2_prediction.json"
    md_path = report_dir / "2024" / f"round_12_{expected_slug}_H2_briefing.md"
    assert json_path.exists()
    assert md_path.exists()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["event"]["season"] == 2024
    assert payload["event"]["round_num"] == 12
    assert payload["cutoff"]["horizon"] == "H2"
    assert payload["simulation"]["n_simulations"] == 30
    assert payload["simulation"]["random_seed"] == 77
    assert "qualifying" in payload["cutoff"]["forbidden_target_sessions"]


def test_resolve_event_metadata_from_canonical_registry():
    """Verify _resolve_event_metadata resolves CanonicalEvent.entity without AttributeError."""
    from src.reporting.generator import _resolve_event_metadata

    cutoff = resolve_prediction_cutoff(season=2020, round_num=2, horizon="H3")
    availability = EventDataAvailability(
        season=2020,
        round_num=2,
        circuit_id="red_bull_ring",
        layout_id=None,
        horizon="H3",
        status=EventSupportStatus.SUPPORTED_MISSING_OPTIONAL,
        prior_events_count=10,
        has_target_qualifying=True,
        has_target_practice=False,
        has_prior_laps=False,
        has_tum_geometry=True,
        tum_layout_compatible=True,
    )
    name, slug = _resolve_event_metadata(cutoff, availability, event_name=None)
    assert isinstance(name, str) and len(name) > 0
    assert isinstance(slug, str) and len(slug) > 0
