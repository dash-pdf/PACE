# PACE 1.0 — Exhaustive Capability Inventory

**Repository `HEAD`:** `f284e0b` (`main`) | **Release Tag:** `v1.0.0` (`ba1f4af`)  

This guide inventories every implemented, partial, broken, and deferred capability across PACE, including Python APIs and internal modules not exposed via `main.py`.

---

## Status & Access Taxonomy
- **Access:** `CLI` (invokable from `main.py`), `PYTHON_API` (importable public class/function), `INTERNAL` (called inside pipelines).
- **Status:** `IMPLEMENTED`, `PARTIAL`, `BROKEN`, `DEFERRED`, `UNAVAILABLE`.

---

## 1. Historical Data Ingestion, Storage & Validation

| Capability | Access | Status | Implementation |
| :--- | :---: | :---: | :--- |
| FastF1 Seasonal & Session Ingestion (2023–2026) | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `HistoricalDataPipeline` (`src/data/pipeline.py`), `FastF1Collector` (`src/data/fastf1_collector.py`) |
| Kaggle Historical Archive Integration (1950–2024/2026) | `PYTHON_API` | `IMPLEMENTED` | `KaggleAcquisitionManager`, `KaggleImporter`, `HistoricalDataReconciler`, `HistoricalIntelligenceExpander`, `run_kaggle_historical_integration()` (`src/data/kaggle_importer.py`) |
| Jolpica API Client & Ingestion | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `JolpicaClient`, `JolpicaIngestionEngine` (`src/data/jolpica_client.py`) |
| OpenF1 Race Intelligence & Selective Telemetry | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `OpenF1Client`, `OpenF1IngestionEngine` (`src/data/openf1_client.py`), `OpenF1RaceIntelligence` (`src/data/openf1_analytics.py`) |
| TUM Racetrack Database Client & Ingestion | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `TUMClient` (`src/data/tum_client.py`), `TUMIngestionEngine` (`src/data/tum_ingestion.py`) |
| Schema & Physical Anomaly Validation Gates | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `validate_*` & `ValidationReport` (`src/data/validation.py`), `schemas.py` |
| Parquet & JSON Storage Layer | `INTERNAL`, `PYTHON_API` | `IMPLEMENTED` | `src/data/storage.py` (`save_parquet`, `load_parquet`, `compile_historical_dataset`, path helpers) |

- **Notes & Gaps:** `run_kaggle_historical_integration()` has no CLI flag in `main.py` (`--collect-data` only runs FastF1 `HistoricalDataPipeline`).

---

## 2. Canonical Registry, Reconciliation, Quality & Lineage

| Capability | Access | Status | Implementation |
| :--- | :---: | :---: | :--- |
| Canonical Entity Registry & Era/Layout Versioning | `CLI`, `PYTHON_API`, `INTERNAL` | `IMPLEMENTED` | `CanonicalEntityRegistry`, `resolve_driver`, `resolve_constructor`, `resolve_circuit`, `resolve_event`, `resolve_circuit_layout`, `get_driver_substitutions`, `get_constructor_lineage`, `resolve_constructor_for_season` (`src/data/canonical_registry.py`) |
| Cross-Source Reconciliation (5-Source) | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `CrossSourceReconciler` (`src/data/cross_source_reconciler.py`), `JolpicaReconciler` (`src/data/jolpica_reconciler.py`), `TUMReconciler` (`src/data/tum_reconciler.py`) |
| OpenF1 vs FastF1 Stint Reconciliation | `PYTHON_API` (`CLI` `BROKEN`) | `PARTIAL` | `OpenF1Reconciler` (`src/data/openf1_reconciler.py`) works in Python, but `main.py --openf1-reconcile` (`main.py:1120`) passes `(o_st, o_st)` to itself |
| Source Authority & Unified Data Contracts | `PYTHON_API`, `INTERNAL` | `IMPLEMENTED` | `SourceAuthorityMatrix` (`src/data/source_authority.py`), 13 `DataContractMetadata` schemas (`src/data/unified_contracts.py`) |
| Multi-Dimensional Data Quality Scorecard | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `DataQualityEvaluator` (`src/data/quality_framework.py`) |
| Provenance & Data Lineage Ledger | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `DataLineageTracker` (`src/data/data_lineage.py`) — inline provenance + `data_lineage.parquet` ledger |

---

## 3. Driver, Constructor & Driver-Circuit Analytics

| Capability | Access | Status | Implementation |
| :--- | :---: | :---: | :--- |
| Glicko-2 Driver Performance Index (DPI) | `PYTHON_API`, `INTERNAL` | `IMPLEMENTED` | `Glicko2Engine`, `Glicko2Rating` (`src/features/dpi.py`) |
| Bradley-Terry Paired Choice Driver Model | `PYTHON_API` | `IMPLEMENTED` | `BradleyTerryEngine` (`src/features/dpi.py`) — not exposed in CLI |
| Teammate Qualifying & Race Deltas + Clean-Air Controls | `PYTHON_API`, `INTERNAL` | `IMPLEMENTED` | `calculate_teammate_qualifying_deltas()`, `filter_clean_air_laps()`, `compute_clean_air_teammate_pace()`, `calculate_teammate_race_deltas()` (`src/features/dpi.py`) |
| Rookie Learning Curve & Pace Consistency CV | `PYTHON_API`, `INTERNAL` | `IMPLEMENTED` | `calculate_rookie_learning_factor()`, `calculate_pace_consistency_cv()` (`src/features/dpi.py`) |
| Constructor Performance Index (CPI) & Stint Degradation | `PYTHON_API`, `INTERNAL` | `IMPLEMENTED` | `calculate_constructor_qualifying_pole_gap()`, `calculate_constructor_reliability()`, `calculate_constructor_rolling_trend()`, `infer_stint_latent_fuel_state()`, `calculate_circuit_fuel_sensitivity()`, `estimate_tyre_degradation_huber()` (`src/features/cpi.py`) |
| Career Driver-Circuit Intelligence & Empirical Bayes Affinity | `CLI`, `PYTHON_API`, `INTERNAL` | `IMPLEMENTED` | `DriverCircuitIntelligence`, `get_regulation_era()` (`src/data/driver_circuit.py`), `EmpiricalBayesCircuitAffinity`, `extract_circuit_topology_features()` (`src/features/driver_circuit.py`) |

- **Limitations:** `filter_clean_air_laps()` activates `gap_to_ahead_ms` filtering only when that column is present in `laps_df` (missing in `historical_laps.parquet`, where Lap 1, pit-out, and `>1.15x` median outlier filtering still apply).

---

## 4. Telemetry Engineering & Circuit Geometry

| Capability | Access | Status | Implementation |
| :--- | :---: | :---: | :--- |
| Cutoff-Isolated Telemetry Feature Extraction (`REQ-G2`) | `PYTHON_API` | `IMPLEMENTED` *(limited local coverage)* | `TelemetryFeatureExtractor`, `TelemetryCoverageReport` (`src/analytics/telemetry.py`) |
| Differential Circuit Geometry & Curvature Spectra (`REQ-D1`, `REQ-D2`) | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `CircuitGeometryProcessor`, `CircuitGeometryAnalysis`, `CurvatureSpectrum`, `CornerProfile`, `StraightSegment` (`src/features/circuit_geometry.py`) |
| Reusable Circuit Calibration Profiles (`REQ-D3`) | `PYTHON_API`, `INTERNAL` | `IMPLEMENTED` | `CircuitCalibrationProfile`, `CIRCUIT_CALIBRATION_PROFILES`, `get_circuit_profile()` (`src/simulation/circuit_profiles.py`) |

- **Limitations:** `data/historical/historical_practice_laps.parquet` locally covers only Round 1 of 2023–2026 (4 events); other rounds report `telemetry_available=False` and leave telemetry features `NaN`.

---

## 5. Temporal Cutoff Isolation, Coverage & Leakage Auditing

| Capability | Access | Status | Implementation |
| :--- | :---: | :---: | :--- |
| Two-Layer Temporal Cutoff (`H1`/`H2`/`H3`, Sprint-Aware) | `PYTHON_API`, `INTERNAL` | `IMPLEMENTED` | `PredictionCutoff`, `IsolationMode`, `resolve_prediction_cutoff()`, `filter_prior_records()`, `filter_target_practice_laps()`, `filter_target_qualifying()`, `filter_target_sprint()` (`src/features/cutoff.py`) |
| Event Data Readiness & Support Classifier | `PYTHON_API`, `INTERNAL` | `IMPLEMENTED` | `EventDataAuditor`, `EventDataAvailability`, `EventSupportStatus` (`src/data/event_availability.py`) |
| Outcome-Free Feature Compilation (`FeatureBundle`) | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `FeaturePipeline.compile_event_bundle()` (`include_outcomes=False` default) (`src/features/pipeline.py`) |

- **Limitations:** Historical replays default to `IsolationMode.EVENT_TIME_ONLY` unless a verified publication-time snapshot (`cutoff_timestamp_utc` + `has_verified_publication_snapshot=True`) is supplied.

---

## 6. Predictive Models, Calibration, Simulation & Evaluation

| Capability | Access | Status | Implementation |
| :--- | :---: | :---: | :--- |
| Tier 1–4 Ranking & Statistical Models | `PYTHON_API`, `CLI` (subset) | `IMPLEMENTED` | `GridOrderBaseline`, `ChampionshipStandingsBaseline`, `RollingConstructorBaseline` (`src/models/baselines.py`); `RidgePositionRegressor`, `OrdinalLogisticModel`, `HierarchicalLMMRanker` (`src/models/statistical.py`); `XGBoostPairwiseRanker`, `XGBoostLambdaMARTRanker`, `ChronologicalBootstrapRanker`, `RankPermutationSolver` (`src/models/ranker.py`) |
| Calibrated DNF & Complete Outcome Space | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `CalibratedDNFModel`, `CompleteOutcomeSpaceEngine` (`src/models/dnf.py`) |
| Event-Driven Lap-by-Lap Race Simulator | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `BaselineRaceSimulator` (`src/simulation/engine.py`) + `tyres.py`, `fuel.py`, `strategy.py`, `pit_model.py`, `traffic.py`, `reliability.py`, `incidents.py`, `neutralisation.py`, `weather.py`, `rules.py`, `pace_model.py`, `events.py`, `state.py` |
| Parallel Monte Carlo Engine & Macro Realism Auditor | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `MonteCarloSimulationEngine`, `MonteCarloResult` (`src/simulation/monte_carlo.py`), `SimulationRealismAuditor` (`src/simulation/realism.py`) |
| Walk-Forward Backtester (`run_backtest`, `run_multi_horizon_backtest`) | `CLI` (single horizon), `PYTHON_API` | `IMPLEMENTED` | `WalkForwardBacktester` (`src/evaluation/backtest.py`) |
| Probability Calibration & Temperature Scaling | `PYTHON_API`, `INTERNAL` | `IMPLEMENTED` | `TemperatureScaler`, `ProbabilityCalibrationEvaluator`, `brier_score`, `binary_log_loss`, `multiclass_log_loss`, `compute_reliability_curve` (`src/evaluation/calibration.py`) |
| Evaluation Metrics & Wilcoxon Significance | `PYTHON_API`, `INTERNAL` | `IMPLEMENTED` | `calculate_race_mae`, `calculate_spearman_rho`, `calculate_kendall_tau`, `calculate_top_k_hit_rate`, `paired_wilcoxon_test`, `evaluate_race_predictions` (`src/evaluation/metrics.py`) |
| LOGO Feature Ablation & Local Attribution Explainer | `CLI` (`--run-ablation`), `PYTHON_API` | `IMPLEMENTED` | `FeatureAblationStudy` (`src/evaluation/ablation.py`), `PredictionExplainer` (`src/evaluation/explainability.py`) |

---

## 7. Championship Analytics & Generalized Reporting

| Capability | Access | Status | Implementation |
| :--- | :---: | :---: | :--- |
| Season-Aware Standings (1950–2026), FIA Countback & Elimination | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `ChampionshipAnalytics`, `F1ScoringRules`, `apply_fia_countback_tiebreak()`, `MathematicalEliminationReport` (`src/data/championship_analytics.py`) |
| Points Progression & Outcome Evaluation | `PYTHON_API` | `IMPLEMENTED` | `get_points_progression()`, `evaluate_championship_outcomes()` (`src/data/championship_analytics.py`) |
| Monte Carlo Title Forecaster & What-If Scenarios | `CLI` (forecast), `PYTHON_API` (`WhatIfScenario`) | `IMPLEMENTED` | `MonteCarloChampionshipForecaster`, `ChampionshipForecastResult`, `WhatIfScenario` (`src/championship/forecaster.py`) |
| Outcome-Free Markdown & JSON Report Export | `CLI`, `PYTHON_API` | `IMPLEMENTED` | `PredictionReportGenerator`, `slugify_event_name()` (`src/reporting/generator.py`) |

---

## 8. Deferred, Unavailable, or Broken Items

| Item | Status | Details |
| :--- | :---: | :--- |
| Live In-Race OpenF1 Re-Evaluation (`REQ-F2`) | `DEFERRED` | Mid-race re-simulation from live OpenF1 state is not implemented in `v1.0.0`. |
| `--openf1-reconcile` FastF1 Comparison | `BROKEN` (`CLI`) | `main.py:1120` compares `(o_st, o_st)` instead of OpenF1 vs FastF1; `OpenF1Reconciler` works via `PYTHON_API`. |
| Pre-2010 Dropped-Score Championship Rules | `PARTIAL` | `F1ScoringRules` models historical points tables, but `MonteCarloChampionshipForecaster` does not model best-N-of-M dropped-score rules. |
| CLI Lookback & Simulation Shortcuts | `PARTIAL` | `--predict-race` scopes lookback to 5 seasons / 15 prior events; `--simulate-race` slices `prior_events[:15]` and hardcodes `random_seed=42`. |
