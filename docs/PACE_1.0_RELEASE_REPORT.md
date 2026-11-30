# PACE 1.0 — Release & Verification Report (`v1.0.0`)

**Predictive Analytics for Competitive Evaluation (PACE)**  
**Release Tag:** `v1.0.0`  
**Verification Date:** 2026-11-30  

---

## 1. Release Scope & Integrated Architecture

PACE 1.0 delivers a race-agnostic, season-agnostic Formula 1 prediction, simulation, reporting, and championship analytics system:

- **Universal Temporal Cutoff & Data Readiness (`src/features/cutoff.py`, `src/data/event_availability.py`, `src/features/pipeline.py`):**
  - Enforces strict `H1` (Pre-Weekend), `H2` (Post-FP2), and `H3` (Post-Qualifying) isolation, Sprint-weekend chronology, era-accurate circuit layouts, and outcome-free inference (`include_outcomes=False` default, `FeatureBundle`).
- **Multi-Source Data & Reconciliation (`src/data/`):**
  - FastF1, Kaggle (1950–2026), Jolpica, OpenF1, and TUM Racetrack Database integrated under `CanonicalEntityRegistry` and provenance tracking.
- **Models, Simulation & Telemetry (`src/models/`, `src/simulation/`, `src/analytics/`):**
  - Glicko-2 DPI with clean-air teammate controls (`src/features/dpi.py`), CPI, Driver-Circuit Affinity, XGBoost LambdaMART / Plackett-Luce / Calibrated DNF models, `MonteCarloSimulationEngine`, reusable `CircuitCalibrationProfile`s (preserving Las Vegas Strip calibration), and cutoff-isolated `TelemetryFeatureExtractor`.
- **Walk-Forward Evaluation, Reporting & Championship Forecasting (`src/evaluation/`, `src/reporting/`, `src/championship/`, `main.py`):**
  - Chronological multi-horizon `WalkForwardBacktester`, `PredictionReportGenerator` (Markdown + JSON), `MonteCarloChampionshipForecaster` with FIA countback tiebreakers and `WhatIfScenario`s, and unified CLI (`--predict-race`, `--monte-carlo`, `--export-report`, `--forecast-championship`).

---

## 2. Multi-Season E2E Verification Evidence

All four representative historical/modern CLI dry runs executed against the local Parquet archive with `--monte-carlo 50 --seed 42 --export-report`:

| Season / Round | Event / Circuit | Horizon | Coverage Status | Isolation Mode | Math Valid | Realism Plausible | Championship Conservation |
| :---: | :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| **2020 R02** | Styrian GP (`red_bull_ring`) | `H3` | `SUPPORTED_MISSING_OPTIONAL` | `EVENT_TIME_ONLY` | `True` | `True` | N/A |
| **2023 R01** | Bahrain GP (`bahrain`) | `H3` | `SUPPORTED_MISSING_OPTIONAL` | `EVENT_TIME_ONLY` | `True` | `True` | N/A |
| **2024 R12** | British GP (`silverstone`) | `H2` | `SUPPORTED_MISSING_OPTIONAL` | `EVENT_TIME_ONLY` | `True` | `True` | N/A |
| **2024 R21** | São Paulo Sprint (`interlagos`) | `H1` | `FULLY_SUPPORTED` | `EVENT_TIME_ONLY` | `True` | `True` | `True` (`--forecast-championship`) |

*Note: Executing `2020 R02` uncovered an `AttributeError` on `ResolutionResult.metadata` in `src/reporting/generator.py` and `main.py`; both were fixed to use `ResolutionResult.entity` and covered by `test_resolve_event_metadata_from_canonical_registry`.*

---

## 3. Test Suite & Audit Summary

- **Full Test Suite (`./venv/bin/pytest`):** **196 passed**, 0 failed, 0 skipped (65.88s).
- **Non-Blocking Warning:** 1 third-party `DeprecationWarning` in `tests/test_collector_logic.py:13` from `pd.Timedelta(seconds=90.123)` under the installed pandas/NumPy versions (non-blocking; no assertion or functional impact).

---

## 4. Known & Accepted Limitations

1. **`EVENT_TIME_ONLY` Historical Replay:** Historical replays filter strictly by `(season, round)` and session order; `AS_KNOWN_AT_THE_TIME` requires an explicit verified publication-time snapshot (`cutoff_timestamp_utc` + `has_verified_publication_snapshot=True`).
2. **Local Practice Telemetry Coverage:** `historical_practice_laps.parquet` locally covers Round 1 of 2023–2026; other rounds report `telemetry_available=False` and leave target telemetry `NaN`.
3. **Live In-Race Re-Evaluation (`REQ-F2`):** Mid-race live re-simulation from OpenF1 telemetry remains unimplemented in `v1.0.0` (deferred post-1.0; marked `NOT IMPLEMENTED` in the requirements matrix).
4. **CLI Lookback Window:** `main.py` scopes training lookback to a 5-season window (`[target_season - 5, target_season]`) and the most recent 15 prior events for responsive CLI execution.
