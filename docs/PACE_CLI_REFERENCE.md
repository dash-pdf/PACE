# PACE 1.0 — Complete CLI Command Reference

**Entrypoint:** [`main.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/main.py)  
**Current `HEAD` (`main`):** `f284e0b` (`PACE 1.0.0 (Universal Race & Season Prediction)`)  
**Release Tag (`v1.0.0`):** `ba1f4af` *(Note: `main` is 3 commits ahead of tag `v1.0.0`; see [Section 9](#9-cli-dispatch-defects-quirks--release-metadata-notes) for differences between `HEAD` and the `v1.0.0` tag.)*

All commands are invoked from the repository root using the project virtual environment:

```bash
./venv/bin/python main.py [OPTIONS]
```

> **Dispatch Behavior:** `main.py` evaluates top-level action flags in a sequential `if ... return` chain (not `argparse` subparsers). Only `--predict-race` / `--monte-carlo` chains into `--forecast-championship`. All other action flags return immediately after the first matching handler. If no action flag is provided, `parser.print_help()` is printed and exit code `0` is returned.

---

## 1. System & Maintenance Commands

### 1.1 `--help` / `-h`
- **Syntax:** `./venv/bin/python main.py --help`
- **Purpose:** Prints all 52 registered CLI options, defaults, and help strings, then exits (`0`).
- **Side Effects / Mode:** None; read-only.

### 1.2 `--version`
- **Syntax:** `./venv/bin/python main.py --version`
- **Purpose:** Prints the CLI version string and exits (`0`).
- **Output:** `PACE 1.0.0 (Universal Race & Season Prediction)` on `HEAD` (`ec59469+`). *(In the `v1.0.0` tag `ba1f4af`, this still printed `PACE 0.5.0-dev ...`.)*
- **Side Effects / Mode:** None; read-only.

### 1.3 `--status`
- **Syntax:** `./venv/bin/python main.py --status`
- **Purpose:** Prints a static architectural summary of PACE `v1.0.0` subsystems (`src/data`, `src/features`, `src/analytics`, `src/models`, `src/evaluation`, `src/simulation`, `src/reporting`, `src/championship`, and `docs/PACE_1.0_RELEASE_REPORT.md`).
- **Prerequisites:** None.
- **Side Effects / Mode:** None; read-only.

---

## 2. Universal Race Prediction, Simulation & Championship CLI

### Modifier Flags

| Flag | Type / Choices | Default | Purpose & Scope |
| :--- | :--- | :--- | :--- |
| `--target-season` | `int` | `2026` | Target season for `--predict-race`, `--monte-carlo`, `--simulate-race`, `--forecast-championship`, `--jolpica-standings`, `--jolpica-reconcile`, and `--openf1-*`. |
| `--target-round` | `int` | `5` | Target round number (also `as_of_round` for `--jolpica-standings` and `--forecast-championship`). |
| `--event` | `str` | `None` | **Dual-use flag:** In `--predict-race`/`--monte-carlo`, resolves `--target-round` from event/race/circuit name (`_resolve_target_round_from_event`). In `--integration-reconcile`, only honored when `str(args.event).isdigit()` (numeric round). |
| `--horizon` | `H1`, `H2`, `H3` | `H3` | Temporal cutoff: `H1` (Pre-weekend), `H2` (Post-FP2), `H3` (Post-Qualifying). Used by `--predict-race`, `--monte-carlo`, `--simulate-race`, `--run-models`, `--run-ablation`. |
| `--monte-carlo [N]` | optional `int` | `None` (flag alone uses `--simulations`) | Enables `MonteCarloSimulationEngine`; optional integer `N` overrides `--simulations`. |
| `--simulations` | `int` | `500` | Ensemble size for `--monte-carlo`, `--export-report`, and `--forecast-championship` when `--monte-carlo <N>` is not given. |
| `--seed` | `int` | `42` | Reproducible seed for `XGBoostLambdaMARTRanker`, `MonteCarloSimulationEngine`, and `MonteCarloChampionshipForecaster`. *(Ignored by `--simulate-race`, which hardcodes `42`.)* |
| `--laps` | `int` | `58` | Total race laps simulated by `--monte-carlo` and `--simulate-race`. |
| `--export-report` | `bool` flag | `False` | Exports Markdown briefing and JSON prediction via `PredictionReportGenerator`. Automatically enables Monte Carlo simulation if `--monte-carlo` was omitted. |
| `--report-dir` | `str` | `reports` | Root output directory for exported reports (`{report-dir}/{season}/round_{round:02d}_{slug}_{horizon}_{briefing.md|prediction.json}`). |
| `--total-rounds` | `int` | `24` | Total scheduled rounds in `--target-season` for `--forecast-championship`. |

### 2.1 `--predict-race` and `--monte-carlo [N]`
- **Syntax:**
  ```bash
  ./venv/bin/python main.py --predict-race --target-season 2024 --target-round 12 --horizon H2 --monte-carlo 500 --seed 42 --export-report
  ```
- **Required Datasets:**
  - `data/historical/historical_race_results.parquet`
  - `data/historical/historical_qualifying.parquet`
  - `data/historical/historical_laps.parquet`
  - `data/historical/driver_circuit/driver_circuit_appearances.parquet`
  - `data/historical/driver_circuit/circuit_characteristics.parquet`
- **Optional Datasets:** `data/historical/historical_practice_laps.parquet`, `data/historical/historical_sessions.parquet`
- **Internal Execution (`_run_universal_prediction`):**
  1. Resolves `target_round` via `--event` if supplied.
  2. Scopes historical lookback to `[target_season - 5, target_season]` and compiles an outcome-free `FeatureBundle` (`y=None`) via `FeaturePipeline.compile_event_bundle()`.
  3. Trains `XGBoostLambdaMARTRanker` (`random_state=args.seed`) on up to the 15 most recent prior events (`include_outcomes=True`).
  4. **Monte Carlo / Export path** (`--monte-carlo` or `--export-report`): resolves `CircuitCalibrationProfile` via `get_circuit_profile()`, runs `MonteCarloSimulationEngine.run_simulations()`, runs `verify_mathematical_consistency()` and `SimulationRealismAuditor.audit_event_frequencies()`, builds `PredictionExplainer` attributions, and exports Markdown + JSON if `--export-report` is set. If `--forecast-championship` is also set, chains into `_run_championship_forecast()` with `round_predictions={target_round: mc_result}` and `as_of_round=max(0, target_round - 1)`.
  5. **Point + Analytical path** (neither `--monte-carlo` nor `--export-report`): fits `CalibratedDNFModel` and calls `CompleteOutcomeSpaceEngine.compute_complete_distribution()` (`n_draws=10000`), printing top-5 `PredictionExplainer` attributions.
- **Side Effects / Mode:** Read-only unless `--export-report` is passed (writes `.md` and `.json` under `--report-dir`).

### 2.2 `--forecast-championship`
- **Syntax:**
  ```bash
  ./venv/bin/python main.py --forecast-championship --target-season 2024 --target-round 20 --total-rounds 24 --simulations 500 --seed 42
  ```
- **Datasets Read:** `historical_race_results.parquet` (required); `historical_sprints.parquet`, `historical_driver_standings.parquet`, `historical_constructor_standings.parquet` (optional).
- **Internal Execution (`_run_championship_forecast`):** Instantiates `ChampionshipAnalytics` and `MonteCarloChampionshipForecaster`, runs `forecast(season, as_of_round=target_round, total_rounds, n_simulations, random_seed=seed)`, and prints top-10 WDC forecasts plus `verify_probability_conservation()`.
- **Limitations:** Does not expose CLI flags for `WhatIfScenario` overrides, custom `sprint_rounds`, or WCC table printing (WCC is computed in `res.constructor_forecast` but only `res.driver_forecast.head(10)` is printed).
- **Side Effects / Mode:** Read-only.

### 2.3 `--simulate-race`
- **Syntax:**
  ```bash
  ./venv/bin/python main.py --simulate-race --target-season 2026 --target-round 5 --horizon H3 --laps 58
  ```
- **Internal Execution:** Compiles features via `FeaturePipeline.compile_features_for_event()`, fits `RidgePositionRegressor` on `prior_events[:15]` *(earliest 15 events from 1950, not most recent)*, runs `BaselineRaceSimulator.simulate_race(..., random_seed=42)`, and prints classification, summary metrics, and top-3 fastest laps.
- **Side Effects / Mode:** Read-only.

---

## 3. Model Evaluation & Ablation Commands

### 3.1 `--run-models` / `--backtest`
- **Syntax:** `./venv/bin/python main.py --run-models --horizon H3`
- **Purpose:** Runs `WalkForwardBacktester(pipeline, min_train_events=5, horizon=args.horizon).run_backtest()`, prints benchmark summary and paired Wilcoxon signed-rank tests, and writes `data/processed/phase3_benchmark_results.parquet`.
- **Prerequisites:** Core 5 historical Parquet files and existing `data/processed/` directory.
- **Notes:** Restored on `HEAD` (`f284e0b`); was unreachable in tag `v1.0.0` (`ba1f4af`). Calls `run_backtest()` (single horizon) rather than `run_multi_horizon_backtest()`.
- **Side Effects / Mode:** Mutating (writes Parquet).

### 3.2 `--run-ablation`
- **Syntax:** `./venv/bin/python main.py --run-ablation --horizon H3`
- **Purpose:** Runs `FeatureAblationStudy(pipeline, min_train_events=5, horizon=args.horizon).run_logo_ablation()`, prints LOGO ablation table, and writes `data/processed/phase3_ablation_results.parquet`.
- **Side Effects / Mode:** Mutating (writes Parquet).

---

## 4. FastF1 & Historical Data Pipeline Commands

### Modifier Flags
- `--seasons <Y1> <Y2> ...` (default: `[2023, 2024, 2025, 2026]`)
- `--drivers <id1> ...` (default: `None`)
- `--force` (default: `False`)
- `--sample-only` (default: `False`)

### 4.1 `--collect-data`
- **Syntax:** `./venv/bin/python main.py --collect-data --seasons 2023 2024 [--force] [--sample-only]`
- **Internal Execution:** Calls `HistoricalDataPipeline(seasons=args.seasons).run_ingestion(force, sample_only, include_driver_circuit=True, driver_ids=args.drivers)` followed by `run_validation()`. Returns exit code `0` if valid, `1` otherwise.
- **Network / Side Effects:** Mutating (network FastF1 downloads + writes Parquet under `data/historical/`).

### 4.2 `--collect-circuit-history`
- **Syntax:** `./venv/bin/python main.py --collect-circuit-history [--drivers hamilton alonso] [--force] [--sample-only]`
- **Internal Execution:** Calls `HistoricalDataPipeline().run_driver_circuit_pipeline()` + `run_validation()`.
- **Side Effects / Mode:** Mutating (writes `data/historical/driver_circuit/*.parquet`).

### 4.3 `--validate-data`
- **Syntax:** `./venv/bin/python main.py --validate-data [--seasons 2023 2024]`
- **Internal Execution:** Calls `HistoricalDataPipeline(seasons=args.seasons).run_validation()` and prints per-component pass/fail counts.
- **Side Effects / Mode:** Read-only.

---

## 5. Jolpica API & Standings Commands

### 5.1 `--jolpica-status`
- **Syntax:** `./venv/bin/python main.py --jolpica-status`
- **Internal Execution:** Checks `JolpicaClient` base URL, JSON cache file count, and live `check_connectivity()`. Exit code `0` if online, `1` if offline.
- **Side Effects / Mode:** Read-only (network probe).

### 5.2 `--jolpica-ingest`
- **Syntax:** `./venv/bin/python main.py --jolpica-ingest --seasons 2024 [--force]`
- **Internal Execution:** Runs `JolpicaIngestionEngine().execute_season_ingestion(target_seasons, force=args.force)`, normalizing entities via `CanonicalEntityRegistry`.
- **Side Effects / Mode:** Mutating (network + writes `data/historical/jolpica/*.parquet` + JSON cache).

### 5.3 `--jolpica-standings`
- **Syntax:** `./venv/bin/python main.py --jolpica-standings --target-season 2024 --target-round 20`
- **Internal Execution:** Instantiates `ChampionshipAnalytics()`, prints WDC/WCC standings as of `(target_season, target_round)` plus `compute_elimination_status()` and `compute_constructor_elimination_status()`.
- **Side Effects / Mode:** Read-only.

### 5.4 `--jolpica-reconcile`
- **Syntax:** `./venv/bin/python main.py --jolpica-reconcile --seasons 2024` (uses `--target-season` if `--seasons` is not in `sys.argv`)
- **Internal Execution:** Runs `JolpicaReconciler` against master historical driver standings, constructor standings, and race results.
- **Side Effects / Mode:** Read-only.

---

## 6. OpenF1 Live & Historical Intelligence Commands

### Modifier Flags
- `--meeting-key <INT>` (default: `None`), `--session-key <INT>` (default: `None`), `--target-season <INT>` (default: `2026`), `--drivers <list>`, `--force`.

### 6.1 `--openf1-status`
- **Syntax:** `./venv/bin/python main.py --openf1-status`
- **Internal Execution:** Reports `OpenF1Client` URL, cache count, rate limits (`3 req/s`, `30 req/min`), and `check_connectivity()`.
- **Side Effects / Mode:** Read-only (network probe).

### 6.2 `--openf1-meetings`
- **Syntax:** `./venv/bin/python main.py --openf1-meetings --target-season 2024`
- **Internal Execution:** Calls `OpenF1IngestionEngine().ingest_meetings_for_year(args.target_season)`.
- **Side Effects / Mode:** Mutating (caches/writes meetings).

### 6.3 `--openf1-sessions`
- **Syntax:** `./venv/bin/python main.py --openf1-sessions [--target-season 2024] [--meeting-key 1141]`
- **Internal Execution:** Calls `OpenF1Client().fetch_sessions(year, meeting_key)` and prints up to 25 sessions.
- **Side Effects / Mode:** Read-only (network + HTTP cache).

### 6.4 `--openf1-ingest`
- **Syntax:** `./venv/bin/python main.py --openf1-ingest --target-season 2023 --session-key 7953 [--force]`
- **Internal Execution:** Runs `OpenF1IngestionEngine().execute_session_ingestion()` (defaults to first Race session of `--target-season` if `--session-key` is omitted).
- **Side Effects / Mode:** Mutating (writes `data/historical/openf1/{year}/session_{key}/*.parquet`).

### 6.5 `--openf1-telemetry`
- **Syntax:** `./venv/bin/python main.py --openf1-telemetry --target-season 2023 --session-key 7953 --drivers 1 11`
- **Internal Execution:** Requires `--session-key` (exits `1` if missing). Calls `OpenF1IngestionEngine().ingest_selective_car_data(speed_min=200, sample_step=5)` (defaults to `[1]` if `--drivers` omitted).
- **Side Effects / Mode:** Mutating.

### 6.6 `--openf1-intelligence`
- **Syntax:** `./venv/bin/python main.py --openf1-intelligence --target-season 2023 --session-key 7953`
- **Internal Execution:** Loads OpenF1 session Parquet files (auto-ingests if missing) and prints weather, neutralisations, and traffic/overtaking summary via `OpenF1RaceIntelligence`.
- **Side Effects / Mode:** Read-only if cached; mutating if auto-ingestion triggers.

### 6.7 `--openf1-reconcile`
- **Syntax:** `./venv/bin/python main.py --openf1-reconcile --target-season 2023 --session-key 7953`
- **Internal Execution:** Loads OpenF1 stints (auto-ingests if missing) and runs `OpenF1Reconciler.reconcile_stints()`, printing `SOURCE_PRECEDENCE_MATRIX`.
- **Known Defect (`main.py:1120`):** Calls `reconciler.reconcile_stints(o_st, o_st, ...)` (comparing OpenF1 stints to itself instead of `h_laps`, which is loaded on line 1118 and unused).
- **Side Effects / Mode:** Read-only if cached; mutating if auto-ingestion triggers.

---

## 7. TUM Racetrack Database Geometry Commands

### Modifier Flag
- `--circuit <slug>` (default: `None`; `--tum-geometry` defaults to `'monza'`).

### 7.1 `--tum-status`
- **Syntax:** `./venv/bin/python main.py --tum-status`
- **Purpose:** Prints `TUMClient` repo URL, local clone path, commit hash/date, LGPL-3.0 license, and raw CSV counts.
- **Side Effects / Mode:** Read-only.

### 7.2 `--tum-inventory`
- **Syntax:** `./venv/bin/python main.py --tum-inventory`
- **Purpose:** Lists all 25 TUM tracks with point counts, raceline/plot flags, and sizes. Clones repo if missing.
- **Side Effects / Mode:** Read-only if cloned; mutating (git clone) if missing.

### 7.3 `--tum-ingest`
- **Syntax:** `./venv/bin/python main.py --tum-ingest [--force]`
- **Purpose:** Runs `TUMIngestionEngine().ingest_all(force=args.force)` to normalize geometries, racelines, and derived curvature/corners/straights into `data/historical/tum/`.
- **Side Effects / Mode:** Mutating.

### 7.4 `--tum-circuits`
- **Syntax:** `./venv/bin/python main.py --tum-circuits`
- **Purpose:** Runs `TUMReconciler().reconcile_all()` and prints canonical F1 matches (20), non-canonical tracks, and missing canonical F1 tracks.
- **Side Effects / Mode:** Read-only.

### 7.5 `--tum-geometry`
- **Syntax:** `./venv/bin/python main.py --tum-geometry --circuit monza`
- **Purpose:** Loads ingested TUM geometry, summary, and corners for `--circuit` (requires prior `--tum-ingest`).
- **Side Effects / Mode:** Read-only.

### 7.6 `--tum-reconcile`
- **Syntax:** `./venv/bin/python main.py --tum-reconcile`
- **Purpose:** Runs `TUMReconciler().reconcile_all()` and prints length deltas (`delta_m`, `delta_pct`) and reconfigured layout flags.
- **Side Effects / Mode:** Read-only.

---

## 8. Cross-Source Integration, Quality & Lineage Commands

### Modifier Flags
- `--season <INT>` (default: `2024`), `--event <STR>` (numeric round only for `--integration-reconcile`).

### 8.1 `--integration-status`
- **Syntax:** `./venv/bin/python main.py --integration-status`
- **Purpose:** Prints 5-source integration summary, `CanonicalEntityRegistry` counts, and key `data/historical/` Parquet file sizes.
- **Side Effects / Mode:** Read-only.

### 8.2 `--integration-inventory`
- **Syntax:** `./venv/bin/python main.py --integration-inventory`
- **Purpose:** Lists all 13 unified data contracts (`list_data_contracts()`) and scans `data/historical/**/*.parquet` for row/column counts and sizes.
- **Side Effects / Mode:** Read-only.

### 8.3 `--integration-reconcile`
- **Syntax:** `./venv/bin/python main.py --integration-reconcile --season 2024 [--event 1]`
- **Purpose:** Runs `CrossSourceReconciler().execute_full_reconciliation(target_seasons=[args.season], round_num=rnd)` and prints domain match rates and sample conflicts.
- **Side Effects / Mode:** Mutating (persists discrepancies and lineage).

### 8.4 `--integration-quality`
- **Syntax:** `./venv/bin/python main.py --integration-quality`
- **Purpose:** Runs `DataQualityEvaluator().execute_quality_evaluation()` and prints completeness/consistency/validity/reconciliation coverage scorecard.
- **Side Effects / Mode:** Mutating (writes `data_quality_scorecard.parquet`).

### 8.5 `--integration-lineage`
- **Syntax:** `./venv/bin/python main.py --integration-lineage`
- **Purpose:** Prints `DataLineageTracker` totals, sample audit records, and 5-source provenance coverage (`InlineProv` vs `LedgerRecs`).
- **Side Effects / Mode:** Read-only.

### 8.6 `--integration-report`
- **Syntax:** `./venv/bin/python main.py --integration-report`
- **Purpose:** Runs `CrossSourceReconciler.execute_full_reconciliation(target_seasons=[2024])` *(hardcodes `2024`, ignoring `--season`)*, `DataQualityEvaluator.execute_quality_evaluation()`, and `DataLineageTracker.get_provenance_summary()`.
- **Side Effects / Mode:** Mutating.

---

## 9. CLI Dispatch Defects, Quirks & Release Metadata Notes

1. **Tag `v1.0.0` vs `HEAD` Drift:** Tag `v1.0.0` (`ba1f4af`) predates `ec59469` (`--version` bump), `f284e0b` (`--status` update and `--run-models` guard fix), and documentation commits (`c974fa7+`).
2. **`--openf1-reconcile` Self-Comparison (`main.py:1120`):** Passes `(o_st, o_st)` instead of comparing OpenF1 stints against FastF1.
3. **`--simulate-race` Earliest-Window Slice (`main.py:1581`):** Uses `prior_events[:15]` (1950s races) instead of `prior_events[-15:]`, ignores `--seed`, and hardcodes `base_lap_time = 82.0 if circuit_id == "albert_park" else 88.0`.
4. **`--integration-report` Hardcoded Season (`main.py:1451`):** Hardcodes `target_seasons=[2024]`.
5. **No Kaggle CLI Flag:** `run_kaggle_historical_integration()` (`src/data/kaggle_importer.py`) has no CLI flag in `main.py`.
