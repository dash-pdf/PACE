# PACE 1.0 — Universal Race & Season Prediction Architecture

**Status:** Architecture Proposal (Pre-Implementation Review)  
**Scope:** Strategic Shift from Single-Race (2026 Las Vegas GP) to Universal Race- and Season-Agnostic Prediction  
**Baseline Commit:** `f151866` (Phases 3, 4, and 5 Complete)

---

## 1. Strategic Mandate

PACE must be capable of predicting **any Formula 1 Grand Prix in any supported historical or current season, at any supported circuit, using only information genuinely available at the selected prediction cutoff**.

- **No Hardcoded Targets:** Never hardcode `2026`, `vegas`, `losail`, or any specific round/circuit in the core prediction, feature, backtesting, or reporting pipelines.
- **Preserve Existing Circuit Calibrations:** Existing Las Vegas-specific work (e.g., `20.5 s` pit transit loss, Strip DRS profile) is retained strictly as one entry in the circuit profile registry, not as the system architecture.
- **No Silent Fabrication:** Unsupported events or missing optional telemetry (e.g. absent TUM geometry or pre-2011 pit telemetry) must be explicitly classified and reported, never fabricated.

---

## 2. Audit of Current Pipeline Gaps

Inspection of the current codebase (`f151866`) identified five concrete gaps that prevent universal cutoff-isolated prediction today:

| Component | Current Behavior | Architectural Defect |
| :--- | :--- | :--- |
| **[pipeline.py](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/features/pipeline.py)** (`compile_features_for_event`) | Discovers participating drivers from `self.race_results[(season, round)]` and attaches `finish_position`, `is_classified`, `is_dnf` directly to the feature DataFrame. | **1. Outcome dependency:** Fails if the target race has not occurred yet.<br>**2. Label mixing:** Returns outcome columns alongside features. |
| **[pipeline.py](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/features/pipeline.py)** (line 136) | Calls `calculate_pace_consistency_cv(self.laps, d_id)` on unfiltered `self.laps`. | **Temporal leak:** `self.laps` includes target-race and future-season laps. |
| **[pipeline.py](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/features/pipeline.py)** (line 48, 166) | Accepts `historical_practice_laps` in `__init__` but never uses it in `H2`; falls back to `race_results["grid_position"]` in `H3`. | **Unused H2 signal & race-day grid leak:** `H2` ignores FP1/FP2; `H3` can observe race-day pit-lane/grid adjustments. |
| **[backtest.py](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/evaluation/backtest.py)** | Iterates `(season, round)` without cutoff timestamps, Sprint-weekend session awareness, or `CanonicalCircuitLayout` resolution. | **Missing layout/era & session-sequence isolation.** |
| **[main.py](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/main.py)** & **`src/reporting/`** | `--predict-race` runs a point ranker + DNF model without Monte Carlo or `--export-report`; `src/reporting/__init__.py` is 0 bytes. | **No universal production reporting or `--monte-carlo` / `--seed` / `--event` CLI wiring.** |

---

## 3. Target Universal Architecture

### 3.1 Universal Prediction Interface & CLI

```bash
# Predict by season + round
python main.py --predict-race --target-season 2024 --target-round 12 --horizon H3 --monte-carlo 10000 --seed 42 --export-report

# Predict by season + unambiguous event name
python main.py --predict-race --target-season 2024 --event "British Grand Prix" --horizon H2 --monte-carlo 5000 --export-report
```

- Event resolution delegates to `CanonicalEntityRegistry.resolve_event(season, round_num, event_name)` + `unified_events.parquet`, flagging ambiguous multi-event circuits (e.g. 2020 Red Bull Ring without round/name) rather than guessing.

### 3.2 Two-Layer Temporal Isolation (`PredictionCutoff`)

Every prediction request constructs a formal `PredictionCutoff` object:

```python
@dataclass(frozen=True)
class PredictionCutoff:
    season: int
    round_num: int
    canonical_event_id: str
    horizon: str                      # "H1", "H2", "H3", or explicit "SPRINT_H1"/"SPRINT_H3"
    cutoff_timestamp_utc: Optional[str]
    isolation_mode: str               # "AS_KNOWN_AT_THE_TIME" or "EVENT_TIME_ONLY"
    include_prior_sprint: bool = False
```

1. **Event-Time Isolation (Mandatory):**
   - **H1 (Pre-Weekend):** Only records with `(s < season) | ((s == season) & (r < round_num))`. Zero target-weekend session data allowed.
   - **H2 (Post-FP2):** H1 + target-event `FP1` and `FP2` (subject to `session_timestamp_utc <= cutoff_utc` when session timestamps are available). Target `FP3`, `Sprint Qualifying`, `Sprint`, `Qualifying`, and `Race` are strictly forbidden.
   - **H3 (Post-Qualifying):** H1 + target-event `FP1`, `FP2`, `FP3`, and `Qualifying` (`<= cutoff_utc`). Target Grand Prix `Race` is strictly prohibited at every horizon; target `Sprint` is excluded unless `include_prior_sprint=True` and the Sprint session is verified to have occurred prior to the GP Qualifying cutoff on that event's actual session schedule.
   - **Sprint-Weekend Chronology:** Resolve the actual session sequence per event (`unified_sessions.parquet` / `historical_sessions.parquet`) rather than assuming a fixed weekend format; apply cutoff rules to individual sessions.
2. **Availability-Time Isolation (Strict Honesty Rule):**
   - `retrieved_at` alone does **not** establish when a record became publicly available.
   - Only assign `AS_KNOWN_AT_THE_TIME` when genuinely supported by publication timestamps, archived pre-race snapshots, or equivalent evidence; otherwise assign `EVENT_TIME_ONLY`.

### 3.3 Leak-Free Feature Reconstruction, Participant Discovery & `X` / `y` / `metadata` Separation

- **Participant Discovery Hierarchy (Never Blindly Assume Prior Grid):**
  1. **Official event-specific entry list** (explicitly supplied `entry_list` or official entry feed).
  2. **Event-specific practice or qualifying participation data**, subject to horizon availability (`H2`: FP1/FP2; `H3`: FP1/FP2/FP3/Qualifying).
  3. **Previous-round participants plus documented substitutions** (`get_driver_substitutions(season, round)`) as a fallback only, explicitly flagged `participant_coverage_status = "FALLBACK_PRIOR_ROUND"` (uncertain/incomplete).
  4. If none are available, explicitly flag `"INSUFFICIENT_DATA"` / `"UNRESOLVED"`.
- **Strict Separation of `X`, `y`, and `metadata`:**
  - `compile_event_bundle(...)` returns `(X, y, metadata, availability, cutoff)`:
    - `X`: strictly cutoff-valid prediction features (zero target labels).
    - `y`: target-event outcomes (`finish_position`, `is_classified`, `is_dnf`, `target_rank`), populated **only** for training and post-race evaluation via `attach_target_outcomes()`.
    - `metadata`: `season`, `round`, `circuit_id`, `layout_id`, `driver_id`, `constructor_id`, `horizon`, `cutoff_timestamp_utc`, `isolation_mode`, `participant_source`, `participant_coverage_status`.
  - `self.laps` is filtered strictly to `(season < s) | ((season == s) & (round < r))` before computing `calculate_pace_consistency_cv`.
  - `self.practice_laps` is filtered strictly by allowed session types (`FP1`/`FP2` for `H2`; `FP1`–`FP3` for `H3`) and cutoff timestamp.

### 3.4 Historical Layout, Constructor & Regulation Resolution

For any `(season, round_num)`:
1. **Circuit Layout:** `resolve_circuit_layout(circuit_id, season)` selects the historically valid layout (`yas_marina:2009_2020` vs `2021_present`, `albert_park:1996_2021` vs `2022_present`, `catalunya:2007_2022` vs `2023_present`, `zandvoort:1990_2019` vs `2020_present`).
2. **Constructor Identity:** `resolve_constructor_for_season(constructor_id, season)` preserves era-accurate team identity.
3. **Regulations & Scoring *(Deferred for Pipeline/Simulation Integration)*:** `F1ScoringRules` (`src/data/championship_analytics.py`) and `get_regulation_era` (`src/data/driver_circuit.py`) implement historical scoring eras (1950–2026) and technical era classifications, but wiring them into `FeaturePipeline` and era-specific simulation tyre/rule presets is deferred to **Stage 6.4 / Phase 7**.

### 3.5 Event Data Coverage Classifier (`EventDataAvailability`)

Before running any prediction, an `EventDataAuditor` inspects available sources for `(season, round)` and classifies the event:
- `FULLY_SUPPORTED`: Results history + qualifying + practice + circuit profile/TUM geometry.
- `SUPPORTED_MISSING_OPTIONAL`: Core prediction supported, optional telemetry/TUM geometry absent (e.g., `vegas`, `monaco`, `baku`).
- `LIMITED_HISTORICAL_COVERAGE`: Pre-2011 (no pit/lap telemetry) or pre-1994 (incomplete qualifying).
- `UNSUPPORTED_EVENT`: Unresolved season/round or non-championship event.
- `INSUFFICIENT_DATA`: Fewer than `min_train_events` prior rounds or empty entry list.

### 3.6 Generalized Production Reporting (`src/reporting/generator.py`)

Output paths follow a strict race-agnostic convention:
- `reports/{season}/round_{round:02d}_{event_slug}_{horizon}_briefing.md`
- `reports/{season}/round_{round:02d}_{event_slug}_{horizon}_prediction.json`

Every report records: target season/round/event, circuit & `layout_id`, horizon, exact `cutoff_timestamp_utc`, `isolation_mode`, `EventDataAvailability` classification & source coverage, predicted finishing order, expected/mode finishing positions, full finishing-position probability matrix, Win/Podium/Top-5/Points/DNF (mechanical vs incident) probabilities, P05/P10/P50/P90/P95 uncertainty intervals, local additive driver explanations, Monte Carlo simulation count & seed, and pipeline version.

---

## 4. Minimum Staged Implementation Plan

| Stage | Scope | Key Deliverables | Tests Required |
| :--- | :--- | :--- | :--- |
| **Stage 6.1 (Universal Temporal Isolation & Leak Fixes)** | Fix `FeaturePipeline` (`laps` leak, outcome separation, entry-list without `race_results`, `H2` practice laps), add `PredictionCutoff` & `EventDataAuditor`, wire `CanonicalCircuitLayout` & era regulations. | `src/features/cutoff.py`, hardened `src/features/pipeline.py`, `src/data/event_availability.py` | Unit tests for H1/H2/H3 cutoff isolation, Sprint-weekend guard, zero-leakage assertions, layout versioning across eras. |
| **Stage 6.2 (Universal Walk-Forward Backtester Hardening)** | Update `WalkForwardBacktester` to evaluate H1, H2, and H3 separately with strict post-prediction outcome attachment across multiple seasons/circuits. | Hardened `src/evaluation/backtest.py` | Multi-season chronological backtest tests (H1 vs H2 vs H3), ablation & explainability test coverage (`REQ-H5`). |
| **Stage 6.3 (Generalized Production Reporting & Universal CLI)** | Implement `src/reporting/generator.py` with generic `reports/{season}/round_{round}_{event_slug}_{horizon}_*` outputs; wire `--predict-race --event --monte-carlo --seed --export-report` in `main.py`. | `src/reporting/generator.py`, updated `main.py` | JSON schema validation, Markdown export tests, multi-season/multi-circuit CLI smoke tests (e.g. 2024 Silverstone, 2023 Bahrain, 2020 Styria). |
| **Stage 6.4 (Optional Telemetry & Circuit-Specific Calibrations)** | High-resolution telemetry extraction (`src/analytics/telemetry.py`), clean-air teammate filtering, and optional circuit-specific calibration profiles (preserving `vegas`). | `src/analytics/telemetry.py`, circuit calibration profiles | Telemetry & circuit-profile validation tests. |
| **Stage 7 & 8 (Championship Forecaster & PACE 1.0 Release Freeze)** | What-if/Monte Carlo championship forecaster (`src/championship/`), full regression freeze, and `v1.0.0` release tag. | `src/championship/`, release docs | Full-suite pass & release checklist. |

---

## 5. Testing Strategy

1. **Temporal Leakage Regression Tests:** Assert that mutating or deleting target-race `finish_position`, `laps`, and future-round rows produces **bitwise-identical** H1/H2/H3 feature vectors.
2. **Sprint Weekend Isolation Tests:** Assert that H1/H2/H3 GP predictions at Sprint rounds (e.g. 2024 China, Miami, Austria, Austin, São Paulo, Qatar) do not consume Sprint race outcomes unless explicitly configured.
3. **Layout & Era Versioning Tests:** Assert that 2019 vs 2024 Abu Dhabi (`yas_marina`) and 2019 vs 2024 Zandvoort resolve different `CanonicalCircuitLayout` IDs and lengths.
4. **Coverage Classification Tests:** Assert that unsupported rounds return explicit `INSUFFICIENT_DATA` / `UNSUPPORTED_EVENT` diagnostics rather than silent fallback predictions.
5. **End-to-End Universal Prediction Tests:** Verify `--predict-race` + `--export-report` across multiple seasons and circuits (e.g. 2024 Round 12 Silverstone, 2023 Round 1 Bahrain) with reproducible seeds.
