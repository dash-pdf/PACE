# PACE 1.0 — Complete Capability Inventory

**Release:** `v1.0.0`  
**Scope:** Full functional inventory of all implemented, partial, and deferred capabilities in PACE beyond single-race finishing position prediction.

---

## Summary Status Legend
- **Implemented:** Complete in `v1.0.0` and verified by unit/integration tests.
- **Implemented (with scope/coverage limits):** Core logic complete; bounded by local dataset coverage or explicit design scope.
- **Deferred / Not Implemented:** Explicitly excluded from `v1.0.0` or currently blocked by a known gap.

---

## 1. Multi-Source Data Ingestion, Canonical Registry & Reconciliation

| Capability | Status | Primary Modules |
| :--- | :---: | :--- |
| FastF1 Seasonal & Session Ingestion | **Implemented** | [`src/data/fastf1_collector.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/fastf1_collector.py), [`src/data/pipeline.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/pipeline.py) |
| Kaggle Historical Archive Import (1950–2024/2026) | **Implemented** | [`src/data/kaggle_importer.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/kaggle_importer.py) |
| Jolpica API Ingestion & Reconciliation | **Implemented** | [`src/data/jolpica_client.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/jolpica_client.py), [`src/data/jolpica_reconciler.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/jolpica_reconciler.py) |
| OpenF1 Race Intelligence & Selective Telemetry | **Implemented** | [`src/data/openf1_client.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/openf1_client.py), [`src/data/openf1_analytics.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/openf1_analytics.py), [`src/data/openf1_reconciler.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/openf1_reconciler.py) |
| TUM Racetrack Database Ingestion & Reconciliation | **Implemented** | [`src/data/tum_client.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/tum_client.py), [`src/data/tum_ingestion.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/tum_ingestion.py), [`src/data/tum_reconciler.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/tum_reconciler.py) |
| Canonical Entity Registry & Era/Layout Resolution | **Implemented** | [`src/data/canonical_registry.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/canonical_registry.py) |
| Cross-Source Reconciliation, Quality & Lineage | **Implemented** | [`src/data/cross_source_reconciler.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/cross_source_reconciler.py), [`src/data/quality_framework.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/quality_framework.py), [`src/data/data_lineage.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/data_lineage.py) |

- **What it does:** Normalizes drivers, constructors, circuits, versioned circuit layouts (e.g., `vegas:2023_present`), driver substitutions, and constructor lineages across all 5 external sources; reconciles overlapping domains using `SourceAuthority`; evaluates completeness/consistency/validity/reconciliation coverage; and records inline + ledger provenance (`data_lineage.parquet`).
- **Inputs & Outputs:** Consumes FastF1, Kaggle CSVs, Jolpica/OpenF1 APIs, and TUM CSVs; produces typed Parquet datasets under `data/historical/`, `data_quality_scorecard.parquet`, `cross_source_discrepancies.parquet`, and `data_lineage.parquet`.
- **How to invoke:** CLI flags `--collect-data`, `--validate-data`, `--jolpica-*`, `--openf1-*`, `--tum-*`, `--integration-*`.

---

## 2. Driver Performance & Clean-Air Teammate Analytics

- **Status:** **Implemented** (with `gap_to_ahead_ms` traffic filtering conditional on column availability).
- **Modules:** [`src/features/dpi.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/features/dpi.py)
- **Capabilities:**
  - `Glicko2Engine`: Chronological paired-comparison driver skill (`rating`, `rd`, `volatility`, `starts`) propagated across teammate changes.
  - `calculate_teammate_qualifying_deltas()`: Compares teammates in their best mutually reached session (Q1/Q2/Q3).
  - `calculate_teammate_race_deltas()` + `filter_clean_air_laps()` + `compute_clean_air_teammate_pace()`: Separates unforced crashes from asymmetric mechanical DNFs (`is_confounded`), excludes Lap 1, pit-out laps, outlier laps (`> 1.15x` median), and dirty-air laps (`gap_to_ahead_ms < 1500.0` when present), computing `clean_air_pace_delta_pct` without fabricating missing lap data.
  - `calculate_rookie_learning_factor()`: Non-linear experience curve decoupled from veteran uncertainty.
- **How to invoke:** Used internally by `FeaturePipeline` (`src/features/pipeline.py`) or imported directly in Python.

---

## 3. Constructor Performance & Driver-Circuit Affinity

- **Status:** **Implemented**.
- **Modules:** [`src/features/cpi.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/features/cpi.py), [`src/data/driver_circuit.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/driver_circuit.py), [`src/features/driver_circuit.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/features/driver_circuit.py)
- **Capabilities:**
  - `CPI`: Constructor qualifying pole deficit (`cpi_pole_gap_pct`), rolling development trend, mechanical reliability (`cpi_reliability`), and stint tyre degradation slopes.
  - `Driver-Circuit Affinity`: Career appearances (`--collect-circuit-history`), regulation-era classification, and Empirical Bayes hierarchical shrinkage (`circuit_affinity_mean`, `circuit_affinity_se`) across temporal weighting hypotheses.

---

## 4. High-Resolution Telemetry Engineering (`REQ-G2`)

- **Status:** **Implemented (with local coverage limits)**.
- **Module:** [`src/analytics/telemetry.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/analytics/telemetry.py) (`TelemetryFeatureExtractor`, `TelemetryCoverageReport`)
- **What it does:** Extracts cutoff-isolated straight-line speed trap (`st_speed`, `i1_speed`, `i2_speed`), technical-sector pace (`sector_2_seconds + sector_3_seconds`), aero speed-vs-downforce trade-off (`telem_aero_tradeoff_index`), and prior race-lap CV (`telem_prior_lap_cv`).
- **Temporal & Non-Fabrication Guarantees:** `H1` forbids target-weekend practice telemetry; `H2` restricts to FP1/FP2; `H3` includes FP3; missing measurements remain `NaN` with explicit `TelemetryCoverageReport`.
- **Local Coverage Limit:** `data/historical/historical_practice_laps.parquet` locally covers Round 1 of 2023–2026 (4 events); other rounds report `telemetry_available=False`.
- **How to invoke:** Python API `TelemetryFeatureExtractor.extract_for_event(cutoff, participants, ...)`; `main.py --predict-race` also passes `historical_practice_laps.parquet` into `FeaturePipeline`.

---

## 5. Circuit Geometry Intelligence & Reusable Calibration Profiles (`REQ-D1`, `REQ-D2`, `REQ-D3`)

- **Status:** **Implemented**.
- **Modules:** [`src/features/circuit_geometry.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/features/circuit_geometry.py), [`src/simulation/circuit_profiles.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/circuit_profiles.py)
- **What it does:**
  - Computes centerline arc length, heading, curvature ($\kappa$), corner radius, track width, corner speed categories (`low`/`medium`/`high`), straight segments, and `CurvatureSpectrum` from TUM coordinates.
  - Provides `CIRCUIT_CALIBRATION_PROFILES` and `get_circuit_profile(circuit_id)` unifying track length, longest straight, downforce demand, tyre warm-up latency, pit transit loss, and DRS profile—preserving Las Vegas (`vegas` / `las_vegas`, 6.201 km, 1.9 km straight, `20.5` s pit loss, cold night warm-up latency) as a reusable venue profile alongside `monza`, `monaco`, `silverstone`, `spa`, `bahrain`, and `albert_park`, plus `CircuitCalibrationProfile.from_tum_geometry()`.
- **How to invoke:** CLI `--tum-geometry --circuit <id>`, `--tum-circuits`, `--tum-reconcile`, or Python `get_circuit_profile()`.

---

## 6. Stochastic Lap-by-Lap Race Simulation & Monte Carlo Engine

- **Status:** **Implemented**.
- **Modules:** [`src/simulation/engine.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/engine.py), [`src/simulation/monte_carlo.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/monte_carlo.py), [`src/simulation/tyres.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/tyres.py), [`src/simulation/fuel.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/fuel.py), [`src/simulation/strategy.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/strategy.py), [`src/simulation/pit_model.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/pit_model.py), [`src/simulation/traffic.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/traffic.py), [`src/simulation/reliability.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/reliability.py), [`src/simulation/incidents.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/incidents.py), [`src/simulation/neutralisation.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/neutralisation.py), [`src/simulation/weather.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/weather.py), [`src/simulation/rules.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/rules.py), [`src/simulation/realism.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/realism.py)
- **What it does:** Simulates the full grid lap-by-lap with non-linear tyre wear cliffs, fuel burn-off, undercut/overcut pit strategy, wake/DRS overtaking, mechanical bathtub hazards, Turn 1 / overtake collisions, Safety Car / VSC / Red Flag state machine, dynamic moisture & crossover pit stops, and FIA 90% distance & two-compound adjudication. `MonteCarloSimulationEngine` runs $N$ parallel/seeded ensembles, producing doubly-stochastic $N_{\text{grid}} \times N_{\text{grid}}$ position matrices, MCSE bounds, convergence traces, and macro realism audits (`SimulationRealismAuditor`).
- **How to invoke:** CLI `--simulate-race` (single run), `--monte-carlo [N]` / `--predict-race --monte-carlo [N]`.

---

## 7. Multi-Model Ranking, DNF Decomposition & Complete Outcome Space

- **Status:** **Implemented**.
- **Modules:** [`src/models/baselines.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/models/baselines.py), [`src/models/statistical.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/models/statistical.py), [`src/models/ranker.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/models/ranker.py), [`src/models/dnf.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/models/dnf.py)
- **Capabilities:** Grid-order/championship/constructor baselines, Ridge & Ordinal Logistic models, `XGBoostPairwiseRanker`, `XGBoostLambdaMARTRanker` with Plackett-Luce / Gumbel-Max posterior permutation sampling, and `CalibratedDNFModel` + `CompleteOutcomeSpaceEngine` enforcing $\sum P(\text{Classified } k) + P(\text{DNF}) = 1.0$.

---

## 8. Walk-Forward Backtesting, Calibration, Ablation & Explainability

- **Status:** **Implemented** *(with `--run-models` CLI dispatch bug noted below)*.
- **Modules:** [`src/evaluation/backtest.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/evaluation/backtest.py), [`src/evaluation/calibration.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/evaluation/calibration.py), [`src/evaluation/metrics.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/evaluation/metrics.py), [`src/evaluation/ablation.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/evaluation/ablation.py), [`src/evaluation/explainability.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/evaluation/explainability.py)
- **Capabilities:**
  - `WalkForwardBacktester`: Chronological expanding-window evaluation across `H1`/`H2`/`H3` (`run_multi_horizon_backtest`), strict post-prediction outcome attachment, paired Wilcoxon signed-rank significance tests, and explicit `skipped_events` / `limitations` tracking.
  - `ProbabilityCalibrationEvaluator`: Brier scores, log loss, ECE, MCE, and Temperature Scaling.
  - `FeatureAblationStudy`: Leave-One-Group-Out (`LOGO`) ablation (`--run-ablation`).
  - `PredictionExplainer`: Local additive attribution narratives per driver.

---

## 9. Temporal Cutoff Isolation, Coverage & Leakage Auditing

- **Status:** **Implemented**.
- **Modules:** [`src/features/cutoff.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/features/cutoff.py), [`src/data/event_availability.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/event_availability.py), [`src/features/pipeline.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/features/pipeline.py)
- **What it does:** Enforces `PredictionCutoff` across `H1`/`H2`/`H3` (including Sprint weekends), separates `X`, `y=None`, and `metadata` in `FeatureBundle` (`include_outcomes=False` default), classifies readiness via `EventDataAuditor` (`FULLY_SUPPORTED`, `SUPPORTED_MISSING_OPTIONAL`, `LIMITED_HISTORICAL_COVERAGE`, `UNSUPPORTED_EVENT`, `INSUFFICIENT_DATA`), and honestly tags `IsolationMode` (`EVENT_TIME_ONLY` vs `AS_KNOWN_AT_THE_TIME`).

---

## 10. Championship Standings, FIA Countback, What-If & Monte Carlo Title Forecasting

- **Status:** **Implemented** *(pre-2010 dropped-score rules excluded from remaining-round simulator)*.
- **Modules:** [`src/data/championship_analytics.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/championship_analytics.py), [`src/championship/forecaster.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/championship/forecaster.py)
- **Capabilities:**
  - `ChampionshipAnalytics`: Historical 1950–2026 scoring rules (`F1ScoringRules`), sprint detection, as-of WDC/WCC standings with full FIA countback tiebreakers (`apply_fia_countback_tiebreak`), and mathematical elimination reports (`compute_elimination_status`, `compute_constructor_elimination_status`).
  - `MonteCarloChampionshipForecaster`: Mid-season WDC/WCC Monte Carlo forecasting integrating `MonteCarloResult`s or `WhatIfScenario` overrides, enforcing strict `round <= as_of_round` isolation and exact probability conservation ($\sum P(\text{Title}) = 1.0$, doubly-stochastic rank matrices).
- **How to invoke:** CLI `--jolpica-standings`, `--forecast-championship` (standalone or combined with `--predict-race --monte-carlo`).

---

## 11. Generalized Reporting & Uncertainty Quantification

- **Status:** **Implemented**.
- **Module:** [`src/reporting/generator.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/reporting/generator.py) (`PredictionReportGenerator`)
- **What it does:** Exports outcome-free `round_{round:02d}_{slug}_{horizon}_briefing.md` and `..._prediction.json` containing predicted order, expected/classified/median/mode positions, full PMFs, win/podium/top-5/points/DNF probabilities, P05–P95 / IQR / std / entropy / MCSE, explanations, cutoff metadata, `EventDataAvailability`, mathematical consistency, macro realism, and disclosed limitations.
- **How to invoke:** CLI `--predict-race ... --export-report [--report-dir reports]`.

---

## 12. Deferred, Partial, or Known Unavailable Capabilities in `v1.0.0`

1. **Live In-Race Re-Evaluation Pipeline (`REQ-F2`):** **Not Implemented / Deferred post-1.0.** Mid-race re-entry from live OpenF1 state into `BaselineRaceSimulator` is not implemented.
2. **CLI `--run-models` / `--backtest` Dispatch:** **Broken in `main.py` (`v1.0.0`).** The handler body (`main.py:1475-1507`) is unreachable because it sits after `return 0` in `--integration-report` without an `if args.run_models:` header. `WalkForwardBacktester` itself is complete and usable via Python.
3. **`AS_KNOWN_AT_THE_TIME` Replay Snapshots:** Supported by `PredictionCutoff`, but historical replays default to `EVENT_TIME_ONLY` unless a verified publication-time snapshot is supplied.
4. **Full-Season Practice Telemetry:** Local `historical_practice_laps.parquet` only covers Round 1 of 2023–2026.
5. **Pre-2010 Dropped-Score Championship Rules:** `F1ScoringRules` covers historical points tables, but `MonteCarloChampionshipForecaster` does not model best-N-of-M dropped-score rules.
