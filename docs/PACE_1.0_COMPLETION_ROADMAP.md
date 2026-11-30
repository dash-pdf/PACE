# PACE 1.0 — Project Completion Roadmap

**Predictive Analytics for Competitive Evaluation (PACE)**  
**Target Milestone:** Version 1.0 Production Release — Universal Race & Season Prediction Engine  
*Document Version: 2.0.0 (Strategic Scope Revision) | Date: November 2026 | Verified Foundation Commit: [`f151866`](https://github.com/dash-pdf/PACE/commit/f151866)*  

---

## 1. Executive Summary & Strategic Objective

The overarching objective of the PACE roadmap is to transition the repository into **PACE 1.0**: a complete, race-agnostic, season-agnostic, rigorously tested, and reproducible Formula 1 race prediction and simulation engineering system.

PACE 1.0 is **not** a web application; no web servers, front-end dashboards, or extraneous UI infrastructure will be introduced.

### Core Architectural Requirement (Revised):
PACE must be capable of predicting **any Formula 1 Grand Prix in any supported historical or current season, at any supported circuit, using only information genuinely available at the selected prediction cutoff** across horizons **H1 (Pre-Weekend)**, **H2 (Post-FP2)**, and **H3 (Post-Qualifying)**, with explicit Sprint-weekend session isolation, era-accurate `CanonicalCircuitLayout` versioning, and transparent `EventDataAvailability` diagnostics.

*(Note: The 2026 Las Vegas and Qatar Grands Prix have already taken place. Existing Las Vegas calibration work is preserved as a circuit-specific calibration profile rather than the core system architecture.)*

---

## 2. Roadmap Architecture & Staged Progression

The roadmap is structured into four sequential, dependency-aware phases (Phases 5 through 8), building directly upon the verified foundations of Phase 3 (Performance Modelling) and Phase 4 (Stochastic Race Simulation Engine):

```mermaid
flowchart TD
    subgraph Current ["Current Verified State (Commit d9abe65)"]
        P3["Phase 3: DPI, CPI, GBDT & Statistical Models"]
        P4["Phase 4: Stochastic Simulation Engine & Monte Carlo"]
    end

    subgraph Phase5 ["Phase 5: External Data Intelligence & Canonical Identity"]
        S51["Stage 5.1: Canonical Entity Registry & Identifier Normalization"]
        S52["Stage 5.2: Kaggle F1 Historical Dataset Archive Ingestion (1950-2024)"]
        S53["Stage 5.3: Jolpica API Client Integration"]
        S54["Stage 5.4: OpenF1 Live Session Telemetry & Timing Client"]
        S55["Stage 5.5: TUM Racetrack Database Ingestion & Las Vegas Geometry"]
        S51 --> S52
        S51 --> S53
        S51 --> S54
        S51 --> S55
    end

    subgraph Phase6 ["Phase 6: Advanced Performance Engineering & Telemetry"]
        S61["Stage 6.1: High-Resolution Telemetry Extraction (Speed Traps, Apex Speeds)"]
        S62["Stage 6.2: Teammate Confounder Control Hardening & Clean-Air Filtering"]
        S63["Stage 6.3: Las Vegas Strip Circuit Aero, Tyre Warm-Up & Low-Grip Calibration"]
        S54 --> S61
        S55 --> S61
        S61 --> S62
        S62 --> S63
    end

    subgraph Phase7 ["Phase 7: Championship Analytics & Scenario Modelling"]
        S71["Stage 7.1: Driver & Constructor Championship Standings Engine"]
        S72["Stage 7.2: What-If Championship Scenarios & Elimination Thresholds"]
        S73["Stage 7.3: Remaining-Race Points Projections & Monte Carlo Forecaster"]
        S53 --> S71
        S71 --> S72
        S72 --> S73
    end

    subgraph Phase8 ["Phase 8: Production Reporting & 2026 Las Vegas Grand Prix Readiness"]
        S81["Stage 8.1: Production Report Engine & Automated Exporters (src/reporting/)"]
        S82["Stage 8.2: Horizon-Specific Pre-Race Snapshot Pipeline (H1, H2, H3)"]
        S83["Stage 8.3: 2026 Las Vegas Grand Prix End-to-End Prediction Verification & Dry Run"]
        S84["Stage 8.4: System Hardening, Regression Testing & PACE 1.0 Release Freeze"]
        S63 --> S81
        S73 --> S81
        S81 --> S82
        S82 --> S83
        S83 --> S84
    end

    P3 --> Phase5
    P4 --> Phase5
```

---

## 3. Critical Path to PACE 1.0 Universal Prediction

Work is divided into **Completed Foundations (Phases 3, 4, 5)**, **Core Universal Prediction Pipeline (Critical Path)**, and **Optional Circuit-Specific & Championship Enhancements**:

```
[COMPLETED FOUNDATIONS]
Phases 3 & 4 (Modelling, Monte Carlo Simulation) + Phase 5 (Stages 5.1–5.6: Registry, Kaggle, Jolpica, OpenF1, TUM, Reconciliation)
    │
    ▼
Stage 6.1 (Universal Temporal Cutoff Engine, FeaturePipeline Leak Fixes, Era/Layout Resolution & EventDataAuditor)
    │
    ▼
Stage 6.2 (Chronological Walk-Forward Backtester Hardening across H1, H2, H3)
    │
    ▼
Stage 6.3 (Generalized Production Reporting Engine in src/reporting/ & Universal CLI Interface)
    │
    ▼
[UNIVERSAL RACE & SEASON PREDICTION READY]
    │
    ▼
Stages 6.4 (Optional Telemetry & Circuit-Specific Profiles), 7.1–7.3 (Championship Forecaster), 8.4 (PACE 1.0 Release Freeze)
```

---

## 4. Detailed Stage Specifications

---

### Phase 5: External Data Intelligence & Canonical Identity Normalization

#### Stage 5.1: Canonical Entity Registry & Identifier Normalization [COMPLETED]
- **Status:** **COMPLETE** (16/16 tests passing, 91/91 full suite passing).
- **Objective:** Eliminate identifier fragmentation across external sources and resolve known inconsistencies (e.g., `las_vegas` in pit model vs. `vegas` in Ergast/FastF1).
- **Existing Components to Reuse:** `src/data/schemas.py`, `src/data/driver_circuit.py`.
- **Implemented Components & Enhancements:**
  - Created `src/data/canonical_registry.py`: Authoritative entity registry mapping drivers (Ergast ID, FastF1 code, driver number, diacritics/aliases), constructors (historical rebrandings and renamings), circuits (Ergast ID, OpenF1 circuit key, TUM track name), and Grand Prix events.
  - Resolved Las Vegas defect: Standardized `"vegas"` as canonical circuit ID across all data and simulation components; mapped `"las_vegas"` and variants as explicit aliases.
  - Updated `PitStopModel.DEFAULT_CIRCUIT_TRANSIT_LOSS` in `src/simulation/pit_model.py` and routed `get_circuit_transit_loss` through `resolve_circuit(circuit_id)`, returning calibrated $20.5\text{ s}$ transit loss for both `"vegas"` and `"las_vegas"`.
  - Updated `TrafficOvertakingEngine.get_circuit_config` in `src/simulation/traffic.py` to route through canonical circuit resolution.
  - Updated `extract_circuit_topology_features` in `src/features/driver_circuit.py` to route through canonical circuit resolution.
  - Created documentation guide: `docs/CANONICAL_REGISTRY.md`.
  - Added test suite: `tests/test_canonical_registry.py` (16 tests verifying codes, numbers, aliases, diacritics, pit loss, event resolution, strict error handling).
- **Dependencies:** None.
- **Acceptance Criteria Met:** Zero identifier look-up failures; `vegas` and `las_vegas` pit transit loss correctly returns $20.5\text{ s}$; full test suite passes with zero regressions (91 passed in 19.26s).
- **Deliverables:** `src/data/canonical_registry.py`, `src/data/__init__.py`, `tests/test_canonical_registry.py`, `docs/CANONICAL_REGISTRY.md`.
- **Criticality:** **CRITICAL**.
- **Required for Las Vegas:** **YES**.

#### Stage 5.2: Kaggle F1 Historical Dataset Archive Ingestion (1950–2024) [COMPLETED]
- **Status:** **COMPLETED**
- **Objective:** Ingest, clean, canonicalize, and integrate the complete historical Formula 1 dataset archive (Rohan Rao) spanning 1950 through 2024.
- **Implemented Components:**
  - `src/data/kaggle_importer.py`: Complete ingestion, canonical entity expansion, dual-provenance reconciliation (FastF1 authoritative for 2023+, Kaggle for historical 1950–2022), 38-column driver-circuit appearances compilation, 27-column aggregated performance profiles, and provable zero-leakage query engine.
  - `src/data/canonical_registry.py`: Ambiguity detection and collision tracking preventing silent alias misassignment across historical drivers with shared surnames.
  - `src/data/schemas.py`: Standardized `DRIVER_STANDINGS_SCHEMA` and `CONSTRUCTOR_STANDINGS_SCHEMA`.
  - `tests/test_kaggle_importer.py`: 9 dedicated unit and integration tests covering API credential discovery, MySQL `\N` null conversion, canonical registration, referential integrity quarantine, source precedence reconciliation, appearances and aggregated compilation, and zero future leakage.
  - `docs/KAGGLE_HISTORICAL_INTEGRATION.md`: Full architectural specification, schemas, reconciliation rules, and reproduction instructions.
- **Acceptance Criteria Met:** Multi-era historical dataset successfully integrated across 12 Parquet datasets (27,587 master results, 22,950 pit stops, 612 sprints, 27,587 appearances, 8,356 aggregated profiles) without regressions; all 100 tests in project test suite pass.
- **Deliverables:** `src/data/kaggle_importer.py`, `tests/test_kaggle_importer.py`, `docs/KAGGLE_HISTORICAL_INTEGRATION.md`.
- **Criticality:** High (Agreed Scope B).
- **Required for Las Vegas:** No.

#### Stage 5.3: Jolpica API Client Integration [COMPLETED]
- **Status:** **COMPLETED**
- **Objective:** Integrate the official open-source successor to Ergast (`https://api.jolpi.ca/ergast/f1/`) for championship standings, cumulative points progression, and historical reconciliation.
- **Implemented Components:**
  - `src/data/jolpica_client.py`: Robust Ergast-compatible HTTP client with automated retries, exponential backoff, HTTP 429 rate limit adherence, local JSON disk caching (`data/raw/jolpica/cache/`), and PyArrow schema normalization (`DRIVER_STANDINGS_SCHEMA`, `CONSTRUCTOR_STANDINGS_SCHEMA`, `RACE_RESULTS_SCHEMA`, `QUALIFYING_RESULTS_SCHEMA`, `SPRINT_RESULTS_SCHEMA`).
  - `src/data/championship_analytics.py`: Temporally strict as-of standings queries (zero future leakage), points gaps to leader/ahead, round-by-round positions gained/lost, mathematical championship elimination analysis, and predictive simulation title probability contracts.
  - `src/data/jolpica_reconciler.py`: Field-level cross-source reconciliation against existing PACE historical datasets.
  - `tests/test_jolpica_client.py`: 17 comprehensive offline unit and integration tests with mocked responses covering transport, retries, rate limits, caching, pagination, schemas, as-of temporal isolation, and elimination math.
  - `docs/JOLPICA_INTEGRATION.md`: Full architectural specification, schemas, verified endpoints, and CLI usage.
  - `main.py`: CLI commands (`--jolpica-status`, `--jolpica-ingest`, `--jolpica-standings`, `--jolpica-reconcile`).
- **Acceptance Criteria Met:** Production-grade client, 100% verified schema conformity, zero temporal leakage, dynamic calendar-aware sprint elimination calculation, era-complete scoring rules (1950–2026), and 100% agreement on cross-source reconciliation; all 121 tests in project test suite pass.
- **Deliverables:** `src/data/jolpica_client.py`, `src/data/championship_analytics.py`, `src/data/jolpica_reconciler.py`, `tests/test_jolpica_client.py` (21 tests), `docs/JOLPICA_INTEGRATION.md`, `docs/STAGE_5_3_JOLPICA_COMPLETION_REPORT.md`, `docs/STAGE_5_3_VERIFICATION_AND_CORRECTION_REPORT.md`.
- **Criticality:** High (Agreed Scope E).
- **Required for Las Vegas:** No (Championship standings baseline already operates on local historical results).

#### Stage 5.4: OpenF1 Live Session Telemetry & Timing Client [COMPLETED]
- **Status:** **COMPLETE** (17/17 tests passing in `test_openf1_client.py`, 138/138 full suite passing).
- **Objective:** Implement a dedicated client for OpenF1 (`https://openf1.org/`) to capture live race intelligence without duplicating FastF1.
- **Existing Components to Reuse:** `src/data/schemas.py`, `src/data/fastf1_collector.py`.
- **Implemented Components & Enhancements:**
  - `src/data/openf1_client.py`: Complete OpenF1 client with `OpenF1RateLimiter` (3 req/s burst, 30 req/min rolling cap), disk caching with corruption recovery, exponential backoff with jitter on 5xx, HTTP 429/`Retry-After` handling, HTTP 404 empty result normalization, comparison operator query unquoting (`speed>=200`), and `OpenF1IngestionEngine` with `CanonicalEntityRegistry` resolution.
  - `src/data/openf1_analytics.py`: `OpenF1RaceIntelligence` for continuous neutralisation reconstruction (Safety Car, VSC, Red Flag with exact start/end laps and duration), traffic exposure percentage calculation ($\le 1.0\text{ s}$ DRS wake), session weather condition profiles (temperature gradients, wet onset), and driver progression summaries.
  - `src/data/openf1_reconciler.py`: Cross-source reconciliation engine and Source Precedence Matrix between FastF1 (authoritative for transponder timing) and OpenF1 (authoritative for intervals and race control).
  - `src/data/schemas.py`: 12 PyArrow schemas for OpenF1 tables.
  - `src/data/storage.py`: Partitioned directory structure in `data/historical/openf1/` and cache in `data/raw/openf1/cache/`.
  - `main.py`: Full CLI integration (`--openf1-status`, `--openf1-meetings`, `--openf1-sessions`, `--openf1-ingest`, `--openf1-intelligence`, `--openf1-telemetry`, `--openf1-reconcile`).
  - Documentation: `docs/OPENF1_INTEGRATION.md`, `docs/STAGE_5_4_OPENF1_COMPLETION_REPORT.md`.
- **Dependencies:** `requests`, `pyarrow`, `pandas`, `numpy`.
- **Testing Requirements:** 17 unit and integration tests in `tests/test_openf1_client.py` verifying rate limiting, caching, retries, 404 normalization, canonical resolution, schema validation, telemetry subsampling, SC/VSC reconstruction, traffic exposure, and cross-source reconciliation.
- **Acceptance Criteria Met:** Correct ingestion of timing intervals, compound stints, race control events, weather, overtakes, and telemetry; live validation on 2023 Bahrain GP (28,517 records, 0 unresolved entities); 100% agreement on overlapping stints.
- **Deliverables:** `src/data/openf1_client.py`, `src/data/openf1_analytics.py`, `src/data/openf1_reconciler.py`, `tests/test_openf1_client.py`, `docs/OPENF1_INTEGRATION.md`, `docs/STAGE_5_4_OPENF1_COMPLETION_REPORT.md`.
- **Criticality:** High (Agreed Scope F).
- **Required for Las Vegas:** No (Pre-race prediction relies on H1–H3 snapshots, not in-race live telemetry).

#### Stage 5.5: TUM Racetrack Database Ingestion & Geometric Intelligence [COMPLETED]
- **Status:** **COMPLETE** (16/16 tests passing in `test_tum_integration.py`, 154/154 full suite passing).
- **Objective:** Ingest racetrack geometry from the TUM Racetrack Database (LGPL-3.0) and establish high-fidelity geometric profiles for championship circuits.
- **Existing Components Reused:** `src/data/canonical_registry.py`, `src/data/storage.py`, `src/data/schemas.py`.
- **Implemented Components & Enhancements:**
  - `src/data/tum_client.py`: Client for inspecting, caching, and parsing raw TUM track and raceline CSVs; offline mode; provenance tracking (Commit `e59595d`, LGPL-3.0).
  - `src/features/circuit_geometry.py`: Differential geometry processor computing continuous arc length, unwrapped heading, periodic central difference curvature, curvature radius, road width, corner identification, speed classification, straight segmentation, and curvature spectrum.
  - `src/data/tum_ingestion.py`: Normalization engine resolving circuits to canonical IDs via `CanonicalEntityRegistry`, validating schemas, and persisting strongly typed Parquet tables in `data/historical/tum/`.
  - `src/data/tum_reconciler.py`: Cross-source reconciler auditing TUM lengths against official FIA/PACE specifications (17/20 sub-15m matches, layout reconfigurations for Yas Marina and Zandvoort).
  - `src/data/schemas.py`: 4 PyArrow schemas (`TUM_TRACK_GEOMETRY_SCHEMA`, `TUM_RACELINE_SCHEMA`, `TUM_CIRCUIT_SUMMARY_SCHEMA`, `TUM_CORNER_PROFILE_SCHEMA`).
  - `main.py`: Full CLI integration (`--tum-status`, `--tum-inventory`, `--tum-ingest`, `--tum-circuits`, `--tum-geometry`, `--tum-reconcile`).
  - Documentation: `docs/phase5_5_tum_integration_report.md`.
- **Calendar & Coverage Audit Finding:** Audited all 25 TUM circuits. 20 modern/historic F1 circuits match canonical registry. 12 canonical F1 circuits are absent from the TUM database (including Las Vegas Strip Circuit, Monaco, Baku). In strict adherence to scientific integrity, geometry was **not fabricated** for missing circuits.
- **Acceptance Criteria Met:** 25 circuits ingested and normalized; 100% of F1 tracks matched; PyArrow schema validation; full test suite passing with zero regressions.
- **Deliverables:** `src/data/tum_client.py`, `src/data/tum_ingestion.py`, `src/data/tum_reconciler.py`, `src/features/circuit_geometry.py`, `tests/test_tum_integration.py`, `docs/phase5_5_tum_integration_report.md`.
- **Criticality:** Critical (Agreed Scope D).
- **Required for Las Vegas:** Yes (Geometric baseline established for championship circuits).

#### Stage 5.6: Cross-Source Integration and Data Reconciliation [COMPLETED]
- **Objective:** Establish a unified, traceable data layer synthesizing all five data sources (FastF1, Kaggle, Jolpica, OpenF1, TUM), reconciling overlapping domains and enforcing explicit source authority.
- **Implemented Architecture:**
  - `src/data/unified_contracts.py`: Standard domain contracts across 13 domains, SessionType/SessionStatus, MissingValueSemantics, and DiscrepancyType taxonomies.
  - `src/data/source_authority.py`: Domain and field-level authority matrix, calibrated tolerances (10ms flying laps), and winning-source selection logic.
  - `src/data/canonical_registry.py`: Enhanced with versioned circuit layouts (`CanonicalCircuitLayout`), driver substitutions registry (`DriverSubstitution`), multi-era constructor lineages (`ConstructorLineage`), and same-circuit multi-event disambiguation (2020 Austrian vs Styrian GP).
  - `src/data/cross_source_reconciler.py`: Master reconciliation engine auditing results, standings, timing, and circuit geometry. Resolves known audit anomalies (Jolpica 30-row limit, Kaggle 91 duplicate shared-drive records).
  - `src/data/data_lineage.py`: Persistent provenance ledger (`data/historical/data_lineage.parquet`, 569 audit records).
  - `src/data/quality_framework.py`: Multi-dimensional quality evaluation (Completeness, Consistency, Validity, Reconciliation Coverage).
  - `src/data/schemas.py`: 5 PyArrow schemas (`UNIFIED_EVENTS_SCHEMA`, `UNIFIED_SESSIONS_SCHEMA`, `CROSS_SOURCE_RECONCILIATION_SCHEMA`, `DATA_QUALITY_SCORECARD_SCHEMA`, `DATA_LINEAGE_SCHEMA`).
  - `main.py`: Full CLI integration (`--integration-status`, `--integration-inventory`, `--integration-reconcile`, `--integration-quality`, `--integration-lineage`, `--integration-report`).
  - Documentation: `docs/phase5_6_cross_source_integration_report.md`.
- **Acceptance Criteria Met:** 100% agreement across evaluated overlapping domains; 12 dedicated integration tests passing; full PACE regression suite (166 tests) passing with zero regressions.
- **Deliverables:** `src/data/unified_contracts.py`, `src/data/source_authority.py`, `src/data/cross_source_reconciler.py`, `src/data/data_lineage.py`, `src/data/quality_framework.py`, `tests/test_cross_source_integration.py`, `docs/phase5_6_cross_source_integration_report.md`.
- **Criticality:** Critical.
- **Required for Las Vegas:** Yes (Provides unified data foundation for simulation and predictive pipelines).

---

### Phase 6: Universal Temporal Isolation, Backtesting & Optional Circuit Calibrations

*(See [`docs/UNIVERSAL_PREDICTION_ARCHITECTURE.md`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/docs/UNIVERSAL_PREDICTION_ARCHITECTURE.md) for the complete architectural specification.)*

#### Stage 6.1: Universal Temporal Cutoff Engine & FeaturePipeline Leak Fixes
- **Objective:** Enable leak-free prediction for **any** season, round, and horizon (`H1`, `H2`, `H3`) using only information available at the selected prediction cutoff.
- **Existing Components to Reuse:** `src/features/pipeline.py`, `src/data/canonical_registry.py`, `src/data/championship_analytics.py`.
- **Required Modifications & New Components:**
  - Create `src/features/cutoff.py`: Defines `PredictionCutoff` enforcing Event-Time Isolation, honest Availability-Time (`EVENT_TIME_ONLY` vs `AS_KNOWN_AT_THE_TIME` — never inferred from `retrieved_at` alone), exact horizon boundaries (`H1`: no target weekend; `H2`: FP1/FP2; `H3`: FP1/FP2/FP3/Qualifying), and Sprint-weekend session-level chronology.
  - Create `src/data/event_availability.py`: Classifies every requested `(season, round)` into `FULLY_SUPPORTED`, `SUPPORTED_MISSING_OPTIONAL`, `LIMITED_HISTORICAL_COVERAGE`, `UNSUPPORTED_EVENT`, or `INSUFFICIENT_DATA`.
  - Harden `src/features/pipeline.py`:
    - Implement `compile_event_bundle(...)` separating `X` (cutoff-valid features), `y` (outcomes attached only for training/evaluation), and `metadata`.
    - Implement the 4-tier participant discovery hierarchy (official entry list $\to$ horizon-eligible practice/qualifying $\to$ flagged fallback prior-round + substitutions $\to$ unresolved).
    - Filter `self.laps` strictly to prior rounds before `calculate_pace_consistency_cv`.
    - Wire `self.practice_laps` into `H2` (FP1/FP2) and `H3` (FP1–FP3).
    - Resolve `CanonicalCircuitLayout` and `resolve_constructor_for_season` for the target season. *(Note: `F1ScoringRules` in `src/data/championship_analytics.py` and `get_regulation_era` in `src/data/driver_circuit.py` exist as standalone modules; wiring era-specific regulations/scoring into `FeaturePipeline` and simulation is deferred to Stage 6.4 / Phase 7.)*
- **Acceptance Criteria:**
  - Inference (`include_outcomes=False` / `compile_event_bundle`) succeeds without target `race_results` and returns zero outcome columns in `X`.
  - Mutating or deleting target-race outcomes, target-race laps, or future-round rows produces bitwise-identical `X` across `H1`, `H2`, and `H3`.
  - `H2` never sees FP3/Qualifying/Sprint/Race; `H3` never sees Race or post-cutoff Sprint; `EVENT_TIME_ONLY` is assigned when historical publication timestamps are absent.
  - All existing PACE tests pass without regression.
- **Expected Deliverables:** `src/features/cutoff.py`, `src/data/event_availability.py`, hardened `src/features/pipeline.py`, temporal leakage unit tests (`tests/test_temporal_isolation.py`).
- **Criticality:** **CRITICAL** (Required for Universal Prediction).

#### Stage 6.2: Chronological Walk-Forward Backtester Hardening (H1, H2, H3) [COMPLETED]
- **Objective:** Upgrade `WalkForwardBacktester` to evaluate `H1`, `H2`, and `H3` separately across multiple seasons and circuits with strict post-prediction outcome attachment.
- **Existing Components to Reuse:** `src/evaluation/backtest.py`, `src/evaluation/ablation.py`, `src/evaluation/explainability.py`.
- **Required Modifications & New Components:**
  - Attach actual race outcomes strictly *after* prediction generation (`compile_event_bundle` + `attach_target_outcomes`).
  - Support multi-season chronological evaluation (`run_multi_horizon_backtest`) with Sprint-weekend awareness, era-accurate circuit layouts, `random_seed`, and explicit `skipped_events` / `limitations` tracking.
  - Add missing unit test coverage for `ablation.py` and `explainability.py` (`REQ-H5`), plus `tests/test_walk_forward_backtest.py`.
- **Expected Deliverables:** Hardened `src/evaluation/backtest.py`, `tests/test_ablation.py`, `tests/test_explainability.py`, `tests/test_walk_forward_backtest.py`.
- **Criticality:** **CRITICAL** (Required for Universal Prediction).

#### Stage 6.3: Generalized Production Reporting Engine & Universal CLI [COMPLETED]
- **Objective:** Build a race-agnostic reporting engine (`src/reporting/generator.py`) and wire the universal `--predict-race` CLI in `main.py`.
- **Existing Components to Reuse:** `src/simulation/monte_carlo.py`, `src/evaluation/explainability.py`, `main.py`.
- **Required Modifications & New Components:**
  - Create `src/reporting/generator.py`: Exports `reports/{season}/round_{round:02d}_{event_slug}_{horizon}_briefing.md` and `..._prediction.json` containing cutoff timestamp, `isolation_mode`, `layout_id`, `EventDataAvailability`, finishing probabilities, P05–P95 intervals, DNF decomposition, driver explanations, simulation count, and seed.
  - Update `main.py`: Wire `--predict-race --target-season <Y> --target-round <R> [--event <name>] --horizon {H1,H2,H3} --monte-carlo <N> --seed <S> --export-report`.
- **Expected Deliverables:** `src/reporting/generator.py`, updated `main.py`, `tests/test_reporting.py`.
- **Criticality:** **CRITICAL** (Required for Universal Prediction).

#### Stage 6.4: Optional Telemetry Extraction, Clean-Air Filtering & Circuit-Specific Profiles [COMPLETED]
- **Objective:** Extract high-resolution telemetry (`src/analytics/telemetry.py`), refine clean-air teammate filtering in `src/features/dpi.py`, and maintain optional circuit-specific calibration profiles (preserving existing Las Vegas Strip calibration work alongside other distinct venues).
- **Existing Components to Reuse:** `src/data/fastf1_collector.py`, `src/features/dpi.py`, `src/simulation/traffic.py`, `src/simulation/tyres.py`.
- **Expected Deliverables:** `src/analytics/telemetry.py`, hardened `src/features/dpi.py`, `src/simulation/circuit_profiles.py`, `tests/test_telemetry_stage6_4.py`.
- **Criticality:** Medium (Optional Enhancement).

---

### Phase 7: Championship Analytics & Scenario Modelling

#### Stage 7.1: Driver & Constructor Championship Standings Engine [COMPLETED]
- **Objective:** Extend `src/data/championship_analytics.py` (which already implements historical scoring rules 1950–2026 and mathematical elimination thresholds) with full FIA countback tiebreakers across any season.
- **Expected Deliverables:** Hardened `src/data/championship_analytics.py` (`apply_fia_countback_tiebreak`).
- **Criticality:** High (Agreed Scope E).

#### Stage 7.2: What-If Championship Scenarios & Monte Carlo Title Forecaster [COMPLETED]
- **Objective:** Simulate remaining championship rounds via `MonteCarloSimulationEngine` to compute probabilistic driver and constructor title odds from any mid-season cutoff.
- **Expected Deliverables:** `src/championship/forecaster.py`, `tests/test_championship_forecaster.py`.
- **Criticality:** Medium.

---

### Phase 8: Multi-Season End-to-End Verification & PACE 1.0 Release Freeze

#### Stage 8.1: Multi-Season Universal Prediction Verification & Release Freeze [COMPLETED]
- **Objective:** Execute end-to-end prediction dry runs across diverse historical/modern seasons, circuits, and Sprint weekends (e.g., 2024 Silverstone, 2023 Bahrain, 2020 Styria, 2024 São Paulo Sprint), run the complete regression test suite, freeze dependencies, and tag `v1.0.0`.
- **Expected Deliverables:** Verified multi-season report artifacts, [`docs/PACE_1.0_RELEASE_REPORT.md`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/docs/PACE_1.0_RELEASE_REPORT.md), Git tag `v1.0.0`, finalized documentation.
- **Criticality:** **CRITICAL** (PACE 1.0 Release Acceptance).

---

## 5. Stage Priority & Dependency Matrix

| Stage ID | Stage Title | Status / Priority | Critical for Universal PACE 1.0 | Target Output |
| :---: | :--- | :---: | :---: | :--- |
| **5.1–5.6** | Phase 5 Multi-Source Data & Reconciliation Foundation | **COMPLETE** | **YES (Foundation)** | `src/data/`, 172 passing tests |
| **6.1** | Universal Temporal Cutoff, Leak Fixes & Coverage Auditor | **COMPLETE** | **YES** | `src/features/cutoff.py`, `pipeline.py`, `event_availability.py` |
| **6.2** | Walk-Forward Backtester Hardening (H1/H2/H3) & `REQ-H5` Tests | **COMPLETE** | **YES** | `src/evaluation/backtest.py`, `tests/test_ablation.py`, `tests/test_explainability.py`, `tests/test_walk_forward_backtest.py` |
| **6.3** | Generalized Production Reporting & Universal CLI | **COMPLETE** | **YES** | `src/reporting/generator.py`, `main.py`, `tests/test_reporting.py` |
| **6.4** | Optional Telemetry, Clean-Air DPI & Circuit Profiles (incl. Vegas) | **COMPLETE** | No | `src/analytics/telemetry.py`, `src/features/dpi.py`, `src/simulation/circuit_profiles.py` |
| **7.1–7.2** | Championship Tiebreakers & Monte Carlo Title Forecaster | **COMPLETE** | No | `src/data/championship_analytics.py`, `src/championship/forecaster.py`, `tests/test_championship_forecaster.py` |
| **8.1** | Multi-Season E2E Verification & PACE 1.0 Release Freeze (`v1.0.0`) | **COMPLETE** | **YES** | Multi-season verified predictions, `docs/PACE_1.0_RELEASE_REPORT.md`, `v1.0.0` |

---

## 6. Execution Strategy & Quality Gates

To ensure continuous system integrity, the development execution must follow strict operational guardrails:

1. **Autonomous Sequential Execution:** Each stage is implemented, tested, and verified before dependent stages begin.
2. **Zero Regression Enforcement:** Every existing test (all 75 tests) must pass on every commit. No breaking changes to existing simulation or performance models.
3. **Data Leakage Prohibition:** Under no circumstances may race outcomes or future session telemetry be ingested into H1, H2, or H3 prediction pipelines.
4. **Offline Resilience:** All models must run deterministically and headlessly using local Parquet caches without requiring live internet connections.
5. **Statistical Verification over Assumptions:** All probability distributions must be verified to be doubly stochastic and mathematically consistent before inclusion in reports.
