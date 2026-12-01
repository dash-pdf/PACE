# PACE 1.0 — Complete CLI Command Reference

**Entrypoint:** [`main.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/main.py)  
**Release:** `v1.0.0`  

All commands are invoked from the repository root using the project virtual environment:

```bash
./venv/bin/python main.py [OPTIONS]
```

> **Dispatch Behavior:** `main.py` evaluates top-level action flags in a sequential `if ... return` chain. If no action flag is matched, `parser.print_help()` is printed. Combining `--predict-race` (or `--monte-carlo`) with `--forecast-championship` runs both in sequence, passing the simulated round's `MonteCarloResult` into the championship forecaster.

---

## 1. System & Maintenance Commands

### 1.1 `--help` / `-h`
- **Syntax:** `./venv/bin/python main.py --help`
- **Purpose:** Prints all 52 registered CLI options, defaults, and brief descriptions, then exits.
- **Mode:** Read-only.

### 1.2 `--version`
- **Syntax:** `./venv/bin/python main.py --version`
- **Purpose:** Prints the CLI version string registered in `argparse` and exits.
- **Output:** `PACE 0.5.0-dev (Stage 5.6: Cross-Source Integration & Data Reconciliation)` *(Note: the `--version` string in `main.py` was not bumped for the `v1.0.0` release tag).*
- **Mode:** Read-only.

### 1.3 `--status`
- **Syntax:** `./venv/bin/python main.py --status`
- **Purpose:** Prints a static architectural summary of PACE subsystems (`src/data`, `src/features`, `src/models`, `src/evaluation`, `src/simulation`, and Phase 5 multi-source integrations).
- **Prerequisites:** None.
- **Mode:** Read-only.

---

## 2. Universal Race Prediction, Simulation & Championship CLI

### Shared Prediction & Simulation Modifier Flags

| Flag | Type / Choices | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `--target-season` | `int` | `2026` | Target championship season. |
| `--target-round` | `int` | `5` | Target round number (also used as `as_of_round` in `--jolpica-standings` and `--forecast-championship`). |
| `--event` | `str` | `None` | Grand Prix name, race name, or circuit slug (e.g., `'British Grand Prix'`, `'las_vegas'`). Resolves `--target-round` dynamically via `race_results` or `CanonicalEntityRegistry`. |
| `--horizon` | `H1`, `H2`, `H3` | `H3` | Temporal cutoff: `H1` (Pre-weekend), `H2` (Post-FP2), `H3` (Post-Qualifying). |
| `--monte-carlo [N]` | optional `int` | `None` (flag alone uses `--simulations`) | Enables Monte Carlo ensemble simulation; optionally overrides `--simulations` with `N`. |
| `--simulations` | `int` | `500` | Number of Monte Carlo runs when `--monte-carlo` is used without an explicit count (or with `--export-report` / `--forecast-championship`). |
| `--seed` | `int` | `42` | Reproducible random seed for `XGBoostLambdaMARTRanker`, `MonteCarloSimulationEngine`, and `MonteCarloChampionshipForecaster`. |
| `--laps` | `int` | `58` | Total race laps simulated by `BaselineRaceSimulator` / `MonteCarloSimulationEngine`. |
| `--export-report` | `bool` flag | `False` | Exports structured JSON and Markdown briefing via `PredictionReportGenerator`. Automatically enables Monte Carlo simulation if `--monte-carlo` was omitted. |
| `--report-dir` | `str` | `reports` | Root output directory for exported reports (`{report-dir}/{season}/round_{round:02d}_{slug}_{horizon}_{briefing.md|prediction.json}`). |
| `--total-rounds` | `int` | `24` | Total scheduled rounds in `--target-season` for `--forecast-championship`. |

### 2.1 `--predict-race` and `--monte-carlo [N]`
- **Syntax:**
  ```bash
  ./venv/bin/python main.py --predict-race --target-season 2024 --target-round 12 --horizon H2 --monte-carlo 500 --seed 42 --export-report
  ```
  *(Can also be invoked with `--event "British Grand Prix"` instead of `--target-round`, or with `--monte-carlo` alone.)*
- **Purpose:** Generates strictly cutoff-isolated, outcome-free race predictions for any supported season/round/horizon, with optional Monte Carlo simulation, Markdown/JSON report export, and integrated championship forecasting.
- **Prerequisites / Datasets Read:**
  - `data/historical/historical_race_results.parquet`
  - `data/historical/historical_qualifying.parquet`
  - `data/historical/historical_laps.parquet`
  - `data/historical/driver_circuit/driver_circuit_appearances.parquet`
  - `data/historical/driver_circuit/circuit_characteristics.parquet`
  - Optional: `data/historical/historical_practice_laps.parquet`, `data/historical/historical_sessions.parquet`
- **Internal Execution (`_run_universal_prediction`):**
  1. Resolves target round from `--event` (if provided) via `_resolve_target_round_from_event()`.
  2. Scopes lookback to `[target_season - 5, target_season]` and compiles an outcome-free `FeatureBundle` (`y=None`) via `FeaturePipeline.compile_event_bundle()`.
  3. Trains `XGBoostLambdaMARTRanker` (`random_state=args.seed`) on up to the 15 most recent prior events (`include_outcomes=True`).
  4. **Monte Carlo / Export mode** (if `--monte-carlo` or `--export-report` is set): resolves `CircuitCalibrationProfile` via `get_circuit_profile(circuit_id)`, runs `MonteCarloSimulationEngine.run_simulations()`, verifies doubly-stochastic consistency and macro realism (`SimulationRealismAuditor`), computes `PredictionExplainer` attributions, and writes `{report-dir}/{season}/round_{round:02d}_{slug}_{horizon}_briefing.md` and `..._prediction.json` if `--export-report` is set. If `--forecast-championship` is also set, chains into `_run_championship_forecast()` using the simulated round's `MonteCarloResult` and `as_of_round = max(0, target_round - 1)`.
  5. **Point + Analytical mode** (if neither `--monte-carlo` nor `--export-report` is set): fits `CalibratedDNFModel` and runs `CompleteOutcomeSpaceEngine.compute_complete_distribution()` (`n_draws=10000`), printing top-5 `PredictionExplainer` attributions.
- **Mode:** Read-only unless `--export-report` is specified (writes Markdown and JSON files to `--report-dir`).
- **Practical Example:**
  ```bash
  ./venv/bin/python main.py --predict-race --target-season 2024 --event "British Grand Prix" --horizon H3 --monte-carlo 500 --seed 42 --export-report
  ```

### 2.2 `--forecast-championship`
- **Syntax:**
  ```bash
  ./venv/bin/python main.py --forecast-championship --target-season 2024 --target-round 20 --total-rounds 24 --simulations 500 --seed 42
  ```
- **Purpose:** Runs `MonteCarloChampionshipForecaster` from the `--target-round` mid-season cutoff through `--total-rounds` to compute WDC and WCC title probabilities, expected final points, P05–P95 intervals, mathematical elimination status, and probability conservation diagnostics.
- **Prerequisites / Datasets Read:**
  - `data/historical/historical_race_results.parquet` (required)
  - Optional: `data/historical/historical_sprints.parquet`, `data/historical/historical_driver_standings.parquet`, `data/historical/historical_constructor_standings.parquet`
- **Outputs:** Terminal table of top 10 driver forecasts (`current_points`, `max_possible_points`, `is_mathematically_eliminated`, `p_title`, `p_top3`, `expected_final_points`, `points_p05`, `points_p95`, `points_std`, `expected_final_rank`, `mcse_title`) and `Probability Conservation Valid: True/False`.
- **Mode:** Read-only.

### 2.3 `--simulate-race`
- **Syntax:**
  ```bash
  ./venv/bin/python main.py --simulate-race --target-season 2026 --target-round 5 --horizon H3 --laps 58
  ```
- **Purpose:** Runs a single deterministic-seed (`random_seed=42`) lap-by-lap `BaselineRaceSimulator` execution for the target event.
- **Prerequisites:** Same core historical Parquet files as `--predict-race`.
- **Internal Execution:** Compiles features for `(target_season, target_round, horizon)`, fits `RidgePositionRegressor` on up to 15 prior events (`prior_events[:15]`), sets `predicted_utility = -raw_pred`, runs `BaselineRaceSimulator.simulate_race()`, and prints the classification table, summary metrics, and top 3 fastest laps.
- **Mode:** Read-only.

---

## 3. Model Evaluation & Ablation Commands

### 3.1 `--run-models` / `--backtest`
- **Syntax:** `./venv/bin/python main.py --run-models --horizon H3`
- **Purpose:** Intended to run `WalkForwardBacktester.run_backtest()` and persist `data/processed/phase3_benchmark_results.parquet`.
- **Current `v1.0.0` Limitation:** Registered in `argparse`, **but unreachable in `main.py`** because its handler body (`main.py:1475-1507`) follows the `return 0` of `--integration-report` without an `if args.run_models:` guard. Use `WalkForwardBacktester` directly in Python (`src/evaluation/backtest.py`) or run `pytest tests/test_walk_forward_backtest.py`.

### 3.2 `--run-ablation`
- **Syntax:** `./venv/bin/python main.py --run-ablation --horizon H3`
- **Purpose:** Executes Leave-One-Group-Out (LOGO) feature group ablation via `FeatureAblationStudy(pipeline, min_train_events=5, horizon=args.horizon).run_logo_ablation()`.
- **Prerequisites:** Core 5 historical Parquet files (`race_results`, `qualifying`, `laps`, `driver_circuit_appearances`, `circuit_characteristics`) and writable `data/processed/`.
- **Outputs:** Prints ablation summary table (`MAE`, `delta_MAE`, pruning recommendation) and writes `data/processed/phase3_ablation_results.parquet`.
- **Mode:** Mutating (writes Parquet output).

---

## 4. FastF1 & Historical Data Pipeline Commands

### Modifier Flags
- `--seasons <Y1> <Y2> ...` (default: `2023 2024 2025 2026`)
- `--drivers <id1> <id2> ...` (default: `None`)
- `--force` (default: `False`, bypasses cache / forces re-download)
- `--sample-only` (default: `False`, quick sample download)

### 4.1 `--collect-data`
- **Syntax:** `./venv/bin/python main.py --collect-data --seasons 2023 2024 [--force] [--sample-only]`
- **Purpose:** Runs `HistoricalDataPipeline.run_ingestion()` to collect FastF1 seasonal results, qualifying, laps, practice laps, sessions, and driver-circuit intelligence, then runs `pipeline.run_validation()`.
- **Mode:** Mutating (writes Parquet files under `data/historical/` and network FastF1 cache).

### 4.2 `--collect-circuit-history`
- **Syntax:** `./venv/bin/python main.py --collect-circuit-history [--drivers hamilton alonso] [--force] [--sample-only]`
- **Purpose:** Runs `HistoricalDataPipeline.run_driver_circuit_pipeline()` to compile career driver-circuit appearances and circuit characteristics, followed by `pipeline.run_validation()`.
- **Mode:** Mutating (writes `data/historical/driver_circuit/*.parquet`).

### 4.3 `--validate-data`
- **Syntax:** `./venv/bin/python main.py --validate-data [--seasons 2023 2024]`
- **Purpose:** Executes `HistoricalDataPipeline(seasons=args.seasons).run_validation()` across all historical datasets and prints pass/fail check counts per component.
- **Mode:** Read-only.

---

## 5. Jolpica API & Standings Commands

### 5.1 `--jolpica-status`
- **Syntax:** `./venv/bin/python main.py --jolpica-status`
- **Purpose:** Checks `JolpicaClient` base URL, local JSON cache directory count, and live API connectivity.
- **Mode:** Read-only (network probe).

### 5.2 `--jolpica-ingest`
- **Syntax:** `./venv/bin/python main.py --jolpica-ingest --seasons 2024 [--force]`
- **Purpose:** Runs `JolpicaIngestionEngine.execute_season_ingestion()` to fetch driver standings, constructor standings, and race results, resolve canonical IDs, and write Parquet files under `data/historical/jolpica/`.
- **Mode:** Mutating.

### 5.3 `--jolpica-standings`
- **Syntax:** `./venv/bin/python main.py --jolpica-standings --target-season 2024 --target-round 20`
- **Purpose:** Displays official/dynamic WDC and WCC standings strictly as of `(--target-season, --target-round)` (with FIA countback tiebreakers for dynamic standings) plus mathematical elimination reports (`compute_elimination_status` and `compute_constructor_elimination_status`).
- **Mode:** Read-only.

### 5.4 `--jolpica-reconcile`
- **Syntax:** `./venv/bin/python main.py --jolpica-reconcile --seasons 2024` (or `--target-season 2024`)
- **Purpose:** Runs `JolpicaReconciler` to compare `data/historical/jolpica/*.parquet` against master historical driver standings, constructor standings, and race results, printing match rates and sample conflicts.
- **Mode:** Read-only.

---

## 6. OpenF1 Live & Historical Intelligence Commands

### Modifier Flags
- `--meeting-key <INT>` (default: `None`, e.g. `1141`)
- `--session-key <INT>` (default: `None`, e.g. `7953`)
- `--target-season <INT>` (default: `2026`), `--drivers <list>`, `--force`

### 6.1 `--openf1-status`
- **Syntax:** `./venv/bin/python main.py --openf1-status`
- **Purpose:** Reports `OpenF1Client` URL, cache file count, rate limits (`3 req/s`, `30 req/min`), and online/offline status.
- **Mode:** Read-only.

### 6.2 `--openf1-meetings`
- **Syntax:** `./venv/bin/python main.py --openf1-meetings --target-season 2024`
- **Purpose:** Fetches and displays Grand Prix meetings (`meeting_key`, `meeting_name`, `circuit_id`, `date_start`) for `--target-season` via `OpenF1IngestionEngine.ingest_meetings_for_year()`.
- **Mode:** Mutating (caches/writes OpenF1 meetings).

### 6.3 `--openf1-sessions`
- **Syntax:** `./venv/bin/python main.py --openf1-sessions [--target-season 2024] [--meeting-key 1141]`
- **Purpose:** Queries `OpenF1Client.fetch_sessions()` and prints up to 25 matching sessions (`session_key`, `meeting_key`, `session_name`, `session_type`, `date_start`).
- **Mode:** Read-only (populates HTTP cache if applicable).

### 6.4 `--openf1-ingest`
- **Syntax:** `./venv/bin/python main.py --openf1-ingest --target-season 2023 --session-key 7953 [--force]`
- **Purpose:** Runs `OpenF1IngestionEngine.execute_session_ingestion()` for intervals, stints, race control, weather, overtakes, and drivers (defaults to first Race session of `--target-season` if `--session-key` is omitted).
- **Mode:** Mutating (writes `data/historical/openf1/{year}/session_{key}/*.parquet`).

### 6.5 `--openf1-telemetry`
- **Syntax:** `./venv/bin/python main.py --openf1-telemetry --target-season 2023 --session-key 7953 --drivers 1 11`
- **Purpose:** Selectively ingests high-frequency `car_data` (`speed >= 200 km/h`, `sample_step=5`) for `--session-key` (required) and `--drivers` (numbers or driver IDs; defaults to `[1]`).
- **Mode:** Mutating.

### 6.6 `--openf1-intelligence`
- **Syntax:** `./venv/bin/python main.py --openf1-intelligence --target-season 2023 --session-key 7953`
- **Purpose:** Computes and prints weather summary, neutralisation periods (SC/VSC/Red Flag), and per-driver traffic exposure & overtaking intelligence via `OpenF1RaceIntelligence`. Auto-ingests session data if missing locally.
- **Mode:** Read-only if session Parquet files exist; mutating if auto-ingestion runs.

### 6.7 `--openf1-reconcile`
- **Syntax:** `./venv/bin/python main.py --openf1-reconcile --target-season 2023 --session-key 7953`
- **Purpose:** Runs `OpenF1Reconciler.reconcile_stints()` and prints the field-level source precedence matrix (`SOURCE_PRECEDENCE_MATRIX`). Auto-ingests session stints if missing locally.
- **Mode:** Read-only if cached; mutating if auto-ingestion runs.

---

## 7. TUM Racetrack Database Geometry Commands

### Modifier Flag
- `--circuit <slug>` (default: `None`; `--tum-geometry` falls back to `'monza'`).

### 7.1 `--tum-status`
- **Syntax:** `./venv/bin/python main.py --tum-status`
- **Purpose:** Reports `TUMClient` repository URL, local clone path, availability, Git commit hash/date, author, LGPL-3.0 license, and raw CSV counts.
- **Mode:** Read-only.

### 7.2 `--tum-inventory`
- **Syntax:** `./venv/bin/python main.py --tum-inventory`
- **Purpose:** Lists all raw TUM tracks, centerline point counts, raceline/plot availability, and file sizes. Clones the TUM repository if not yet present locally.
- **Mode:** Read-only if cloned; clones repository if missing.

### 7.3 `--tum-ingest`
- **Syntax:** `./venv/bin/python main.py --tum-ingest [--force]`
- **Purpose:** Runs `TUMIngestionEngine.ingest_all()` to normalize all 25 TUM tracks and racelines, compute differential geometry (heading, curvature, corners, straights), and write Parquet datasets under `data/historical/tum/`.
- **Mode:** Mutating.

### 7.4 `--tum-circuits`
- **Syntax:** `./venv/bin/python main.py --tum-circuits`
- **Purpose:** Runs `TUMReconciler.reconcile_all()` and prints canonical F1 matches (20 tracks), non-canonical/historic TUM tracks, and canonical F1 circuits missing from TUM.
- **Mode:** Read-only.

### 7.5 `--tum-geometry`
- **Syntax:** `./venv/bin/python main.py --tum-geometry --circuit monza`
- **Purpose:** Loads ingested TUM geometry, summary metrics, and corner classifications for `--circuit` (defaults to `monza`) and prints track length, closure error, track width, longest straight, curvature spectrum, and corner table.
- **Mode:** Read-only (requires prior `--tum-ingest`).

### 7.6 `--tum-reconcile`
- **Syntax:** `./venv/bin/python main.py --tum-reconcile`
- **Purpose:** Runs `TUMReconciler.reconcile_all()` and prints track length deltas (`delta_m`, `delta_pct`), match statuses, and reconfigured layout flags.
- **Mode:** Read-only.

---

## 8. Cross-Source Integration, Quality & Lineage Commands

### Modifier Flags
- `--season <INT>` (default: `2024`)
- `--event <STR>` (if numeric, parsed as `round_num` by `--integration-reconcile`)

### 8.1 `--integration-status`
- **Syntax:** `./venv/bin/python main.py --integration-status`
- **Purpose:** Displays integration summary across all 5 sources, `CanonicalEntityRegistry` counts (drivers, constructors, circuits, layouts, substitutions, lineages), and existence/sizes of key Parquet files in `data/historical/`.
- **Mode:** Read-only.

### 8.2 `--integration-inventory`
- **Syntax:** `./venv/bin/python main.py --integration-inventory`
- **Purpose:** Lists all registered unified data contracts (`list_data_contracts()`) and scans `data/historical/**/*.parquet` to report row/column counts and file sizes.
- **Mode:** Read-only.

### 8.3 `--integration-reconcile`
- **Syntax:** `./venv/bin/python main.py --integration-reconcile --season 2024 [--event 1]`
- **Purpose:** Runs `CrossSourceReconciler.execute_full_reconciliation(target_seasons=[args.season], round_num=rnd)` across results, standings, timing, and geometry, printing domain match rates and sample conflicts.
- **Mode:** Mutating (persists reconciliation outputs/discrepancies and lineage records).

### 8.4 `--integration-quality`
- **Syntax:** `./venv/bin/python main.py --integration-quality`
- **Purpose:** Runs `DataQualityEvaluator.execute_quality_evaluation()` and prints the multi-dimensional quality scorecard (`Completeness%`, `Consistency%`, `Validity%`, `Recov%`, `Unresolved`) across sources and domains.
- **Mode:** Mutating (persists `data/historical/data_quality_scorecard.parquet`).

### 8.5 `--integration-lineage`
- **Syntax:** `./venv/bin/python main.py --integration-lineage`
- **Purpose:** Queries `DataLineageTracker` to display ledger totals by source, domain, and reconciliation outcome, sample audit records, and the five-source provenance coverage audit (`InlineProv` vs `LedgerRecs`).
- **Mode:** Read-only.

### 8.6 `--integration-report`
- **Syntax:** `./venv/bin/python main.py --integration-report`
- **Purpose:** Executes `CrossSourceReconciler.execute_full_reconciliation(target_seasons=[2024])`, `DataQualityEvaluator.execute_quality_evaluation()`, and `DataLineageTracker.get_provenance_summary()`, printing the combined Stage 5.6 report.
- **Mode:** Mutating (updates reconciliation, quality scorecard, and lineage Parquet files).
