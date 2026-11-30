# PACE 1.0 — Stage 5.6: Targeted Audit and Correction Report

## 1. Initial Repository State

Prior to making any modifications, the repository state was verified on branch `main`:
- **Base Commit:** `4151012` (`feat(data): implement cross-source integration and reconciliation engine`)
- **Working Tree:** Clean (`nothing to commit, working tree clean`), synchronized with `origin/main`.
- **No partial or orphaned files** existed from prior interrupted attempts.

---

## 2. Findings from the Audit

The targeted audit of commit `4151012` and `docs/phase5_6_cross_source_integration_report.md` uncovered five demonstrable defects:

1. **Incomplete Provenance Ledger Coverage (2 of 5 Providers):**
   - `data/historical/data_lineage.parquet` originally contained 569 records exclusively from `jolpica.ergast` (549) and `tum.ftm` (20).
   - **FastF1**, **Kaggle**, and **OpenF1** had **zero** entries in the lineage ledger, and the 5 non-F1 tracks in TUM were omitted.
2. **TUM Circuit Reconciliation Count Mismatch & Misleading Catalunya Reason:**
   - The Stage 5.6 report stated "17 circuits within 15 metres" alongside "4 layout conflicts" ($17 + 4 = 21 \neq 20$).
   - `CrossSourceReconciler.reconcile_circuit_geometry()` produced `identical=16, conflicts=4` ($16+4=20$), classifying `catalunya` ($\Delta L = 7.16\text{ m}$) as a conflict because `catalunya:2023_present` had `tum_compatible=False`, while emitting a hardcoded error string `"with delta 7.2m > 50m"` — which is factually false ($7.16\text{ m} < 15\text{ m}$).
3. **Self-Comparison Bug in Lap Timing Reconciliation (`fastf1` vs `openf1`):**
   - `reconcile_lap_timing()` previously read `openf1_intervals.parquet` (which contains `gap_to_leader` and `interval`, not lap durations) and then compared FastF1 `val_f` against itself (`val_a=val_f, val_b=val_f`), falsely reporting `Overlap=50, Match Rate=100.00%`.
   - No `openf1_laps.parquet` race-lap file is cached on disk.
4. **Missing Pagination in Jolpica `fetch_race_results`, `fetch_qualifying_results`, `fetch_sprint_results`:**
   - Unlike `fetch_driver_standings` and `fetch_constructor_standings` (which called `paginate_endpoint`), the race, qualifying, and sprint fetchers in `src/data/jolpica_client.py` called `request_endpoint()` once with no `limit` or `offset`, causing Ergast's default `limit=30` truncation (30 of 479 records for 2024).
   - Furthermore, `DomainReconciliationSummary` did not separate **Coverage %** ($30 / 479 = 6.26\%$) from **Agreement %** ($30 / 30 = 100.00\%$).
5. **Hardcoded Magic Percentages & Bypassed Integrity Checks in `quality_framework.py`:**
   - `evaluate_fastf1_timing()` hardcoded `reconciliation_coverage_pct = 98.5`.
   - `evaluate_openf1_intervals()` hardcoded `reconciliation_coverage_pct = 95.0`.
   - `evaluate_kaggle_results()` hardcoded `reconciliation_coverage_pct = 100.0`, evaluated FastF1's 560 rows under the `kaggle` label, and used `| df["driver_id"].str.len().gt(0)` which bypassed canonical registry verification.

---

## 3. Corrections Implemented

1. **`src/data/jolpica_client.py`:** Added `_paginate_races_endpoint()` to paginate `RaceTable` endpoints with `limit=100` and merge nested `Results` / `QualifyingResults` / `SprintResults` across page boundaries. Updated `fetch_race_results`, `fetch_qualifying_results`, and `fetch_sprint_results` to use it.
2. **`src/data/data_lineage.py`:** Added `record_lineage_batch()`, `audit_five_source_provenance()`, and `detect_missing_lineage()`, and vectorized `_load_existing_ledger()`.
3. **`src/data/cross_source_reconciler.py`:**
   - Added `expected_records`, `coverage_status`, `unmatched_count`, `coverage_pct`, and `agreement_pct` to `DomainReconciliationSummary`.
   - Added `reconcile_constructor_standings(2024)` (240 records).
   - Removed self-comparison from `reconcile_lap_timing()`, reporting `UNAVAILABLE_FOR_OVERLAP` when `openf1_laps.parquet` is absent.
   - Refactored `reconcile_circuit_geometry()` and added `get_tum_circuit_table()` with 4 mutually exclusive classifications summing strictly to 20, correcting Catalunya's classification and rationale.
   - Added `record_five_source_provenance()` to idempotently record genuine ledger entries across all 5 providers without manufacturing fake records.
4. **`src/data/quality_framework.py`:** Removed all hardcoded magic percentages; added `QualityAuditDetail` documenting exact validation rules, denominators, evaluated populations, and validation scope (`FULL_DATASET`, `PARTIAL_PAGINATED_SLICE`, `SAMPLED_LAPS`, `SINGLE_SESSION_SAMPLE`); separated `kaggle.rohanrao` (27,027 rows) from `fastf1.ergast` (560 rows); enforced real referential integrity checks against `historical_drivers.parquet` and `historical_constructors.parquet`.
5. **`main.py`:** Fixed `--integration-report` to read post-reconciliation lineage summary (`reconciler.lineage.get_provenance_summary()`) and added the five-source provenance audit table to `--integration-lineage`.
6. **`tests/test_cross_source_integration.py`:** Added 6 targeted audit regression tests (total 18 tests in module, 172 tests across repository).

---

## 4. Five-Source Provenance Coverage

Audited directly from `data/historical/**/*.parquet` via `DataLineageTracker.audit_five_source_provenance()`:

| Provider | Datasets Ingested | Records Ingested | Inline Provenance (`source_api` + `retrieved_at`) | Records in `data_lineage.parquet` | Records Without Ledger Entry | Source Identifiers Retained |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FastF1** | 9 | 10,794 | 10,794 (100%) | 3,041 | 7,753 | `fastf1.ergast` |
| **Kaggle** | 12 | 142,062 | 142,062 (100%) | 612 | 141,450 | `kaggle.rohanrao`, `kaggle_reconciled`, `pace.kaggle_aggregated` |
| **Jolpica** | 8 | 1,632 | 1,632 (100%) | 789 | 843 | `jolpica.ergast` |
| **OpenF1** | 7 | 32,782 | 32,782 (100%) | 720 | 32,062 | `openf1` |
| **TUM** | 76 | 48,738 | 48,738 (100%) | 25 | 48,713 | `tum`, `tum.ftm (source_commit)` |
| **Total** | **112** | **236,008** | **236,008 (100%)** | **5,187** | **230,821** | — |

- **Ledger Breakdown by Domain:** `lap_timing` (2,600), `sprint_results` (612), `driver_standings` (519), `sessions` (441), `overtakes` (394), `constructor_standings` (240), `weather` (161), `race_control` (75), `tyre_stints` (70), `race_results` (30), `circuit_geometry` (25), `drivers` (20).
- **Ledger Breakdown by Outcome:** `RECONCILED_EXACT` (805), `LAYOUT_RECONFIGURED` (4), `STANDALONE_NON_F1` (5), `STANDALONE` (4,373).
- **Transparency Note:** The 230,821 records without individual rows in `data_lineage.parquet` (primarily legacy 1950–2022 Kaggle pit stops/results/standings, 27,797 OpenF1 interval ticks, and 48,713 per-point TUM track coordinates) retain full inline `source_api` and `retrieved_at` provenance in their Parquet tables and are **not** manufactured as fake ledger rows.

---

## 5. Corrected TUM Reconciliation Table (2024 Season)

All 20 canonical F1 circuits present in TUM are classified into **mutually exclusive** categories summing strictly to **20**:
- `VALID_MATCH`: **16** circuits
- `RECONFIGURED_LAYOUT_WITHIN_LENGTH_TOL`: **1** circuit (`catalunya`)
- `RECONFIGURED_LAYOUT_MINOR_DELTA`: **1** circuit (`albert_park`)
- `RECONFIGURED_LAYOUT_MAJOR_DELTA`: **2** circuits (`yas_marina`, `zandvoort`)
- **Total:** $16 + 1 + 1 + 2 = 20$

| Canonical Circuit ID | TUM ID | TUM Length (m) | Reference Length (m) | Abs Diff (m) | Rel Diff (%) | Layout Classification | Classification Reason |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `albert_park` | `Melbourne` | 5298.74 | 5278.0 | 20.74 | 0.393% | `RECONFIGURED_LAYOUT_MINOR_DELTA` | Length delta 20.74m (15–50m) and 2024 layout (`albert_park:2022_present`) reconfigured. |
| `americas` | `Austin` | 5507.54 | 5513.0 | 5.46 | 0.099% | `VALID_MATCH` | Length delta 5.46m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `bahrain` | `Sakhir` | 5405.75 | 5412.0 | 6.25 | 0.115% | `VALID_MATCH` | Length delta 6.25m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `catalunya` | `Catalunya` | 4649.84 | 4657.0 | 7.16 | 0.154% | `RECONFIGURED_LAYOUT_WITHIN_LENGTH_TOL` | Length delta 7.16m $\le$ 15.0m, but 2024 layout (`catalunya:2023_present`) removed 2007–2022 chicane. |
| `hockenheimring` | `Hockenheim` | 4569.20 | 4574.0 | 4.80 | 0.105% | `VALID_MATCH` | Length delta 4.80m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `hungaroring` | `Budapest` | 4376.86 | 4381.0 | 4.14 | 0.094% | `VALID_MATCH` | Length delta 4.14m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `interlagos` | `SaoPaulo` | 4304.62 | 4309.0 | 4.38 | 0.102% | `VALID_MATCH` | Length delta 4.38m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `monza` | `Monza` | 5790.20 | 5793.0 | 2.80 | 0.048% | `VALID_MATCH` | Length delta 2.80m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `nurburgring` | `Nuerburgring` | 5144.11 | 5148.0 | 3.89 | 0.076% | `VALID_MATCH` | Length delta 3.89m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `red_bull_ring` | `Spielberg` | 4315.45 | 4318.0 | 2.55 | 0.059% | `VALID_MATCH` | Length delta 2.55m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `rodriguez` | `MexicoCity` | 4297.20 | 4304.0 | 6.80 | 0.158% | `VALID_MATCH` | Length delta 6.80m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `sepang` | `Sepang` | 5537.35 | 5543.0 | 5.65 | 0.102% | `VALID_MATCH` | Length delta 5.65m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `shanghai` | `Shanghai` | 5445.25 | 5451.0 | 5.75 | 0.105% | `VALID_MATCH` | Length delta 5.75m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `silverstone` | `Silverstone` | 5886.80 | 5891.0 | 4.20 | 0.071% | `VALID_MATCH` | Length delta 4.20m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `sochi` | `Sochi` | 5841.09 | 5848.0 | 6.91 | 0.118% | `VALID_MATCH` | Length delta 6.91m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `spa` | `Spa` | 7000.05 | 7004.0 | 3.95 | 0.056% | `VALID_MATCH` | Length delta 3.95m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `suzuka` | `Suzuka` | 5802.88 | 5807.0 | 4.12 | 0.071% | `VALID_MATCH` | Length delta 4.12m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `villeneuve` | `Montreal` | 4357.51 | 4361.0 | 3.49 | 0.080% | `VALID_MATCH` | Length delta 3.49m $\le$ 15.0m and 2024 layout is TUM-compatible. |
| `yas_marina` | `YasMarina` | 5546.57 | 5281.0 | 265.57 | 5.029% | `RECONFIGURED_LAYOUT_MAJOR_DELTA` | Length delta 265.57m > 50.0m (5.029%) due to 2024 layout (`yas_marina:2021_present`). |
| `zandvoort` | `Zandvoort` | 4316.48 | 4259.0 | 57.48 | 1.350% | `RECONFIGURED_LAYOUT_MAJOR_DELTA` | Length delta 57.48m > 50.0m (1.350%) due to 2024 layout (`zandvoort:2020_present`). |

*(Note: 5 additional TUM tracks are non-F1 circuits [`BrandsHatch`, `IMS`, `MoscowRaceway`, `Norisring`, `Oschersleben`], and 12 canonical F1 circuits including `vegas` are absent from TUM.)*

---

## 6. Reconciliation Coverage Versus Agreement

| Domain | Source A (Avail) | Source B (Avail) | Expected | Overlap | Exact | Equiv | Conflicts | Unmatched | Coverage % | Agreement % | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `race_results` (2024) | `jolpica` (30) | `kaggle` (479) | 479 | 30 | 30 | 0 | 0 | 449 | **6.26%** | **100.00%** | `INCOMPLETE_COVERAGE` |
| `driver_standings` (2024) | `jolpica` (519) | `kaggle` (519) | 519 | 519 | 519 | 0 | 0 | 0 | **100.00%** | **100.00%** | `COMPLETE` |
| `constructor_standings` (2024) | `jolpica` (240) | `kaggle` (240) | 240 | 240 | 240 | 0 | 0 | 0 | **100.00%** | **100.00%** | `COMPLETE` |
| `lap_timing` | `fastf1` (2,600) | `openf1` (0) | 2,600 | 0 | 0 | 0 | 0 | 2,600 | **0.00%** | **N/A** | `UNAVAILABLE_FOR_OVERLAP` |
| `circuit_geometry` (2024) | `tum` (25) | `canonical` (32) | 32 | 20 | 16 | 0 | 4 | 17 | **62.50%** | **80.00%** | `PARTIAL_CATALOG_COVERAGE` |

- **Jolpica Pagination Investigation:** `JolpicaClient` now supports full `RaceTable` pagination via `_paginate_races_endpoint()`. However, the local cache files (`2024_results.json.json`, `2024_qualifying.json.json`, `2024_sprint.json.json`) remain single-page 30-record caches because this audit runs offline without refreshing live API caches.

---

## 7. Revised Data-Quality Scorecards

| Source | Category | Scope | Records | Completeness | Consistency | Validity | Reconcil. Coverage | Unresolved | Denominator & Rule Basis |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `kaggle` | `race_results` | `FULL_DATASET` | 27,027 | 100.0% | 100.0% | 100.0% | **0.0%** | 0 | Filtered to `source_api=='kaggle.rohanrao'`; 0 overlap with 2024 Jolpica slice (2024 in master is `fastf1.ergast`). |
| `jolpica` | `driver_standings` | `FULL_DATASET` | 519 | 100.0% | 100.0% | 100.0% | **100.0%** | 0 | All 24 rounds in `jolpica_driver_standings_2024.parquet` reconciled against `historical_driver_standings`. |
| `jolpica` | `race_results` | `PARTIAL_PAGINATED_SLICE` | 30 | 100.0% | 100.0% | 100.0% | **6.3%** | 449 | 30 ingested rows vs 479 expected 2024 race results ($30/479 = 6.26\%$). |
| `fastf1` | `lap_timing` | `SAMPLED_LAPS` | 2,600 | 100.0% | 100.0% | 100.0% | **0.0%** | 0 | 100 sampled laps/round across 26 rounds; 0% reconciliation coverage (no OpenF1 race-lap file cached). |
| `openf1` | `intervals` | `SINGLE_SESSION_SAMPLE` | 27,797 | 100.0% | 100.0% | 100.0% | **0.0%** | 0 | Session 7953 only; `gap_to_leader` (3,058 nulls) & `interval` (419 nulls) are `NOT_APPLICABLE` for leader/lapped/retired cars. |
| `tum` | `circuit_geometry` | `FULL_DATASET` | 25 | 100.0% | 100.0% | 100.0% | **80.0%** | 5 | 20 canonical F1 tracks / 25 total TUM tracks; 5 unresolved are non-F1 tracks. |

---

## 8. Test Results

- **Stage 5.6 Integration Suite (`tests/test_cross_source_integration.py`):** **18 passed** in 2.34s (including 6 new audit regression tests).
- **Full PACE Regression Suite (`pytest`):** **172 passed**, 0 failed in 52.82s.

---

## 9. Remaining Limitations

1. OpenF1 local cache contains only session 7953 (2023 Bahrain GP) and lacks `openf1_laps.parquet`, so cross-source race-lap timing agreement between FastF1 and OpenF1 remains unverified on cached data.
2. Las Vegas Strip Circuit (`vegas`) remains absent from TUM Racetrack Database; no synthetic geometry is fabricated.

---

## 10. Exact CLI Commands for Verification

```bash
./venv/bin/python main.py --integration-report
./venv/bin/python main.py --integration-lineage
./venv/bin/python main.py --integration-quality
./venv/bin/pytest tests/test_cross_source_integration.py -v
./venv/bin/pytest
```

---

## 11. Final Data Accounting Verification (Post-`21c7179`)

### 11.1 Provenance Semantics (Hybrid Inline + Audit Ledger)

PACE implements **Option C (Hybrid Provenance Architecture)**:
1. **Inline Record-Level Provenance (100% Coverage — 236,008 / 236,008 rows):** Every persisted Parquet table across all five providers retains inline `source_api` and `retrieved_at` (or `source_commit` + `retrieved_at` for TUM summaries).
2. **Lineage & Reconciliation Ledger (`data_lineage.parquet` — 5,636 entries post-refresh):** Tracks cross-source reconciliation decisions, winning authoritative sources, transformation pipelines, and key session/dataset audit records (e.g., 479 Jolpica 2024 race results, 519 driver standings, 240 constructor standings, 25 TUM tracks, 3,041 FastF1 laps/sessions, 612 Kaggle sprints, 720 OpenF1 session 7953 records).
3. **Why Inline-Only Records Are Not Provenance Failures:** Legacy 1950–2022 Kaggle records, 27,797 high-frequency OpenF1 interval ticks, and 48,713 5m-spaced TUM coordinate points already carry immutable inline `source_api` + `retrieved_at` provenance on disk; duplicating 230k+ raw rows into `data_lineage.parquet` without cross-source reconciliation events would create redundant storage overhead without adding lineage information.

### 11.2 Exact Kaggle Race-Results Record Accounting

| Stage | Row Count | Delta | Exact Reason / Rule |
| :--- | :---: | :---: | :--- |
| **Raw `data/raw/kaggle/results.csv`** | **27,678** | — | Complete raw Kaggle CSV export (1950–2026). |
| Quarantined (broken foreign keys) | 0 | $0$ | All `raceId`, `driverId`, `constructorId` resolved cleanly. |
| Deduplicated on `(season, round, driver_id)` | 27,587 | $-91$ | 91 surplus rows dropped (`keep="first"`) from 176 duplicate `(raceId, driverId)` shared-drive / multi-car entries in 1950s–1960s races. |
| FastF1 modern-era precedence overrides | — | $-560$ | `HistoricalDataReconciler` gives `fastf1.ergast` precedence on overlapping 2023–2026 rounds: 2023 R01–02 (40), 2024 R01–02 (40), 2025 R01–02 (40), 2026 R01–22 (440). |
| **Filtered Scorecard (`source_api == 'kaggle.rohanrao'`)** | **27,027** | — | $27,587 - 560 = 27,027$ non-overlapped Kaggle rows (plus $560$ `fastf1.ergast` rows $= 27,587$ total in `historical_race_results.parquet`). |

### 11.3 Jolpica 2024 Live Pagination Verification & Refresh

Live API access to `https://api.jolpi.ca/ergast/f1` succeeded outside the sandbox, and all 2024 datasets were refreshed using `_paginate_races_endpoint(page_size=100)`:
- **2024 Race Results:** **479 / 479 records** across 24 rounds (5 paginated requests).
- **2024 Qualifying Results:** **479 / 479 records** across 24 rounds (5 paginated requests).
- **2024 Sprint Results:** **120 / 120 records** across 6 Sprint weekends (2 paginated requests).
- **Full-Season 2024 Reconciliation (`jolpica` vs `historical_race_results`):**
  - **Coverage:** **479 / 479 = 100.00%** (`COMPLETE`).
  - **Agreement:** **425 / 479 = 88.73%** exact matches, **0** conflicts in `points`, `is_classified`, or `is_dnf`, and **54 records** with 57 field-level differences:
    - **46 `finish_position` (`MISSING_FROM_SOURCE`):** Kaggle sets `finish_position = NULL` (`\N`) for unclassified DNFs, whereas Jolpica supplies sequential classification positions (`17`–`20`).
    - **11 `grid_position` (`CONFLICTING_VALUE`):** 10 pit-lane starts where Kaggle encodes `0` vs Jolpica's nominal grid slot (`19`/`20`), plus 1 Round 21 (São Paulo) grid slot shift (`hulkenberg`: Jolpica `18` vs Kaggle `17`).
  - **Updated Quality Scorecard (`jolpica` `race_results`):** Records = `479`, Completeness = `100.0%`, Consistency = `100.0%`, Validity = `100.0%`, Reconciliation Coverage = `100.0%`.
  - **Updated Quality Scorecard (`kaggle` `race_results`):** Records = `27,027`, Reconciliation Coverage = `439 / 27,027 = 1.62%` (the 439 non-FastF1 2024 rows in `historical_race_results.parquet`).
