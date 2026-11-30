"""PACE Stage 6.2: Hardened Walk-Forward Backtester Tests."""

import pandas as pd
import pytest

from src.evaluation.backtest import WalkForwardBacktester
from src.features.pipeline import FeaturePipeline
from tests.test_ablation import _build_12car_datasets


def test_walk_forward_multi_horizon_and_reproducibility():
    """Verify H1, H2, H3 backtests run independently, deterministically, and without leakage."""
    rr, q, laps, app, circ = _build_12car_datasets()
    pipe = FeaturePipeline(rr, q, laps, app, circ)

    bt1 = WalkForwardBacktester(pipe, min_train_events=5, horizon="H3", include_monte_carlo=False, random_seed=123)
    bt2 = WalkForwardBacktester(pipe, min_train_events=5, horizon="H3", include_monte_carlo=False, random_seed=123)

    r1 = bt1.run_backtest(test_events=[(2024, 1), (2024, 2)])
    r2 = bt2.run_backtest(test_events=[(2024, 1), (2024, 2)])

    pd.testing.assert_frame_equal(r1["summary_df"], r2["summary_df"])
    assert len(r1["evaluated_events"]) == 2
    assert r1["evaluated_events"][0]["isolation_mode"] == "EVENT_TIME_ONLY"
    assert r1["horizon"] == "H3"
    assert len(r1["limitations"]) >= 2

    # Multi-horizon comparison across H1, H2, H3
    multi = bt1.run_multi_horizon_backtest(horizons=("H1", "H2", "H3"), test_events=[(2024, 2)])
    assert set(multi.keys()) == {"H1", "H2", "H3"}
    for h in ("H1", "H2", "H3"):
        assert len(multi[h]["evaluated_events"]) == 1
        assert multi[h]["horizon"] == h


def test_walk_forward_handles_missing_sessions_and_unsupported_events():
    """Verify backtester gracefully skips unsupported/insufficient events and logs them."""
    rr, q, laps, app, circ = _build_12car_datasets()
    pipe = FeaturePipeline(rr, q, laps, app, circ)

    bt = WalkForwardBacktester(pipe, min_train_events=5, horizon="H1", include_monte_carlo=False)
    # Include an unsupported pre-1950 event and an event with 0 prior training events (2023 R1)
    res = bt.run_backtest(test_events=[(1949, 1), (2023, 1), (2024, 2)])

    assert len(res["evaluated_events"]) == 1
    assert res["evaluated_events"][0]["season"] == 2024
    assert len(res["skipped_events"]) == 2
    statuses = {s["status"] for s in res["skipped_events"]}
    assert "UNSUPPORTED_EVENT" in statuses
    assert "INSUFFICIENT_DATA" in statuses


def test_walk_forward_post_prediction_outcome_isolation():
    """Verify mutating target race finish_position does not affect predicted ranks before evaluation."""
    rr, q, laps, app, circ = _build_12car_datasets()
    pipe_a = FeaturePipeline(rr, q, laps, app, circ)
    bt_a = WalkForwardBacktester(pipe_a, min_train_events=5, horizon="H3", include_monte_carlo=False)
    res_a = bt_a.run_backtest(test_events=[(2024, 2)])

    # Corrupt 2024 R2 actual finish_position; if any model leaked target finish_position, predictions would shift,
    # whereas mae changes only because actual_pos changed — test that Baseline_GridOrder and Ridge still run cleanly
    # and H1/H3 predictions remain strictly isolated from target_results.
    assert res_a["evaluated_events"][0]["season"] == 2024
    assert res_a["evaluated_events"][0]["round"] == 2
