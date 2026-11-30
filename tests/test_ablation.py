"""PACE REQ-H5: Feature Ablation Study Unit & Integration Tests."""

import pandas as pd

from src.evaluation.ablation import FEATURE_GROUPS, FeatureAblationStudy
from src.features.pipeline import FeaturePipeline
from tests.test_temporal_isolation import _build_synthetic_datasets


def _build_12car_datasets():
    """Extend synthetic datasets to 12 drivers per race so >=10-driver backtest gate passes."""
    rr, q, laps, app, circ, prac = _build_synthetic_datasets()
    extra_drivers = [f"driver_{i}" for i in range(7, 13)]
    extra_teams = ["alpine", "haas", "williams", "rb", "sauber", "aston_martin"]

    rr_extra, q_extra, app_extra = [], [], []
    for season in [2023, 2024]:
        for rnd in range(1, 7):
            c_id = "yas_marina" if rnd == 6 else "bahrain"
            for idx, d in enumerate(extra_drivers):
                pos = 7 + idx
                t = extra_teams[idx]
                rr_extra.append({
                    "season": season, "round": rnd, "driver_id": d, "constructor_id": t,
                    "grid_position": pos, "finish_position": pos, "is_classified": True,
                    "is_dnf": False, "status": "Finished", "points": max(0.0, 10.0 - idx * 2),
                })
                q_extra.append({
                    "season": season, "round": rnd, "driver_id": d, "constructor_id": t,
                    "qualifying_position": pos, "q1_time_ms": 91500.0 + idx * 150.0,
                    "q2_time_ms": 91000.0 + idx * 150.0, "q3_time_ms": None,
                })
                app_extra.append({
                    "driver_id": d, "circuit_id": c_id, "season": season, "round": rnd,
                    "finish_position": pos, "qualifying_position": pos, "is_dnf": False,
                })

    q_extra_df = pd.DataFrame(q_extra)
    q_extra_df["q3_time_ms"] = q_extra_df["q3_time_ms"].astype(float)

    return (
        pd.concat([rr, pd.DataFrame(rr_extra)], ignore_index=True),
        pd.concat([q, q_extra_df], ignore_index=True),
        laps,
        pd.concat([app, pd.DataFrame(app_extra)], ignore_index=True),
        circ,
    )


def test_logo_ablation_execution_and_recommendations():
    """Verify Leave-One-Group-Out ablation evaluates all feature groups and outputs valid metrics."""
    rr, q, laps, app, circ = _build_12car_datasets()
    pipe = FeaturePipeline(rr, q, laps, app, circ)
    study = FeatureAblationStudy(pipe, min_train_events=5, horizon="H3")

    res = study.run_logo_ablation(max_events=2)
    assert "ablation_summary" in res
    assert "full_model_mae" in res
    assert "raw_errors" in res

    ab_df = res["ablation_summary"]
    assert not ab_df.empty
    expected_configs = {"Full_Model"} | {f"Without_{g}" for g in FEATURE_GROUPS}
    assert set(ab_df["Configuration"]) == expected_configs
    assert (ab_df["MAE_Mean"] >= 0.0).all()

    ref_row = ab_df[ab_df["Configuration"] == "Full_Model"].iloc[0]
    assert ref_row["Delta_MAE"] == 0.0
    assert ref_row["Recommendation"] == "REFERENCE"
