# PACE 1.0 — Incident & DNF Calibration Assessment

**Status:** Assessment-only diagnostic (no code, parameters, tests, datasets, or Git history modified)  
**Baseline Commit:** `dc56cae`  
**Target:** Incident & DNF modelling pipeline (`src/simulation/incidents.py`, `src/simulation/engine.py`, `src/simulation/realism.py`)

---

## 1. Executive Summary & Verdict

**Verdict: Targeted correction required.**

A specific, verifiable modelling deficiency explains why simulated incident DNFs (`0.123–0.148` per race across 5,000 Monte Carlo runs per circuit in `dc56cae`) are roughly an order of magnitude below the `HISTORICAL_F1_BENCHMARKS` norm (`0.95` incident DNFs/race) and the empirical 2021–2025 F1 archive (`1.298` incident-keyword DNFs/race across 114 races; `1.04` in 2024):

1. **`IncidentEngine.base_rate` is dead code.** `IncidentEngine.__init__` initializes `self.base_rate = base_lap_incident_rate` (`0.0005` per car per lap), but `self.base_rate` is never read or invoked anywhere in `src/`.
2. **Solo / unforced per-lap incidents do not exist.** Outside Lap 1 Turn 1 (`evaluate_turn1_scramble`) and close-gap overtaking (`evaluate_overtake_contact`), no mechanism evaluates single-car spins, barrier impacts, or solo crashes on laps `2..N`.
3. **Mechanical over-prediction partially masks the deficit in total DNFs.** `ReliabilityEngine` produces `1.280–1.382` mechanical DNFs/race, slightly above the 2024–2025 historical mechanical rate (`0.67–0.75` per race), yielding `1.415–1.529` total DNFs/race vs. `2.17–2.25` in 2024–2025 (`2.649` across 2021–2025).

---

## 2. Incident Pipeline Explanation

Across `src/simulation/engine.py` and `src/simulation/incidents.py`, race attrition and neutralisations flow through four distinct entry points:

| Mechanism | Source & Call Site | Trigger Condition | Outcomes & Neutralisation |
|---|---|---|---|
| **Turn 1 Scramble** | `IncidentEngine.evaluate_turn1_scramble()` (`src/simulation/engine.py:223`) | Evaluated once on `lap == 1` | `4.5%` dry (`*2.5` damp/wet): `30%` double-DNF `MULTI_CAR_COLLISION` + SC; `70%` `MINOR_AERO_DAMAGE` + VSC |
| **Car Reliability (Mechanical)** | `ReliabilityEngine.evaluate_car_reliability()` (`src/simulation/engine.py:240-265`) | Per active car per lap (`base_hazard_per_lap = 0.0012`) | Stranded cars (`65%`) trigger `35%` SC / `65%` VSC; separated from incident DNFs |
| **Debris Hazard** | `IncidentEngine.evaluate_debris_hazard()` (`src/simulation/engine.py:348`) | Per active car per sector under `GREEN` in `active_debris_sectors` | `6%` probability: adds `+0.35` damage and `+1.20s` penalty; **never causes a DNF** |
| **Overtake Contact** | `IncidentEngine.evaluate_overtake_contact()` (`src/simulation/engine.py:460`) | Only when `ot_res.attempted == True`, `not is_restart_lap`, `gap_to_def <= 0.45`, `race_mode == GREEN` in `primary_overtake_sector` | `0.6%` dry (`*1.8` wet): `12%` double-DNF + SC, `18%` single-car `SUSPENSION_TERMINAL` + SC, `25%` `PUNCTURE` (+32s) + VSC, `45%` `MINOR_AERO_DAMAGE` + `LOCAL_YELLOW` |

**Missing link:** There is no per-lap or per-sector evaluation of `IncidentEngine.base_rate` (`base_lap_incident_rate = 0.0005`) for single-car incidents (e.g., unforced spins, wall collisions, brake-lockup crashes) across laps `2..N`.

---

## 3. Root-Cause Analysis

A codebase-wide search (`grep -rn`) for `IncidentEngine` methods and `base_rate` confirms that `base_lap_incident_rate` is assigned in `src/simulation/incidents.py:57,61` and never referenced again:

- `src/simulation/incidents.py:57`: `base_lap_incident_rate: float = 0.0005,`
- `src/simulation/incidents.py:61`: `self.base_rate = base_lap_incident_rate`
- `src/simulation/engine.py` only calls `evaluate_turn1_scramble` (line 223), `evaluate_debris_hazard` (line 348), and `evaluate_overtake_contact` (line 460).

Consequently, the entire incident DNF budget in `dc56cae` comes from:
1. **Turn 1 scramble:** `0.045 * 0.30 * 2 = 0.027` expected incident DNFs per dry race.
2. **Overtake contact:** After `dc56cae` calibrated overtaking down to `31.83–45.94` overtakes/race (with `not is_restart_lap` and `gap_to_def <= 0.45` guards), overtake-contact DNFs contribute only `~0.10–0.12` incident DNFs per race (`0.6%` contact rate × `(0.12 * 2 + 0.18 * 1) = 0.252%` DNF-equivalent per eligible attempt).

Summing both sources yields `~0.123–0.148` incident DNFs/race—matching the 5,000-simulation output almost exactly.

---

## 4. Historical vs. Simulated Comparisons

### 4.1 Simulated Baselines (`dc56cae`, 5,000 Monte Carlo runs per circuit)

| Circuit (2024) | SC / Race | VSC / Race | Incident DNFs / Race | Mech DNFs / Race | Total DNFs / Race | Overtakes / Race | Pit Stops / Race |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bahrain | 0.424 | 0.665 | **0.148** | 1.382 | 1.529 | 45.94 | 35.52 |
| Silverstone | 0.390 | 0.620 | **0.135** | 1.280 | 1.415 | 31.83 | 33.10 |
| Monza | 0.389 | 0.635 | **0.123** | 1.304 | 1.427 | 45.34 | 33.53 |

### 4.2 Realism Auditor Benchmarks (`src/simulation/realism.py`)

`HISTORICAL_F1_BENCHMARKS` sets the following reference expectations:
- `incident_dnfs_per_race`: `mean = 0.95`, `min = 0.0`, `max = 2.20`, `max_ratio = 2.35`
- `mechanical_dnfs_per_race`: `mean = 1.45`, `min = 0.2`, `max = 3.00`
- `total_dnfs_per_race`: `mean = 2.40`, `min = 0.5`, `max = 4.50`
- `safety_cars_per_race`: `mean = 0.85`, `max = 1.80`
- `vsc_per_race`: `mean = 0.65`, `max = 1.40`

Because `incident_dnfs_per_race` has `min = 0.0`, the realism auditor passes `0.123–0.148` even though it sits `~85%` below the `0.95` historical mean.

### 4.3 Historical Archive (`data/historical/historical_race_results.parquet`)

**Target 2024 Races (single-race observations):**
- **Bahrain 2024 (`n=20`):** `10 Finished, 10 Lapped` → `0` mechanical DNFs, `0` incident DNFs.
- **Silverstone 2024 (`n=20`):** `12 Finished, 3 +2 Laps, 3 +1 Lap, 1 Water pressure (russell), 1 Gearbox (gasly)` → `2` mechanical DNFs, `0` incident DNFs.
- **Monza 2024 (`n=20`):** `13 Finished, 6 +1 Lap, 1 Overheating (tsunoda)` → `1` mechanical DNF, `0` incident DNFs.

*(Note: Individual races have high variance; these three specific 2024 Grands Prix happened to record zero incident DNFs.)*

**Full 2021–2025 Archive (`114` races, `2,278` starts, excluding DSQ):**

| Season | Races | Incident-Keyword DNFs / Race | Ambiguous `"Retired"` / Race | Mechanical DNFs / Race | Total DNFs / Race |
|---|---:|---:|---:|---:|---:|
| 2021 | 22 | 1.41 | 0.14 | 1.09 | 2.64 |
| 2022 | 22 | 1.45 | 0.00 | 1.91 | 3.36 |
| 2023 | 22 | 1.41 | 0.36 | 1.14 | 2.91 |
| 2024 | 24 | 1.04 | 0.46 | 0.67 | 2.17 |
| 2025 | 24 | 1.21 | 0.29 | 0.75 | 2.25 |
| **2021–2025 Total** | **114** | **1.298** (`148`) | **0.254** (`29`) | **1.096** (`125`) | **2.649** (`302`) |

*Incident-keyword filter: `collision|accident|spun|crash|damage|puncture`.*

**Key comparison:** Even in the cleanest recent season (2024, `1.04` incident-keyword DNFs/race, plus `0.46` ambiguous `"Retired"`), actual F1 incident attrition is **7x–10x higher** than PACE's `0.123–0.148` simulated rate. Meanwhile, 2024–2025 mechanical DNFs (`0.67–0.75/race`) are lower than PACE's `1.280–1.382/race`.

---

## 5. Evidence & Diagnostic Results

1. **Static code inspection (`src/simulation/incidents.py`, `src/simulation/engine.py`):**
   - Confirmed `IncidentEngine.base_rate` (`0.0005`) is initialized in `__init__` and never referenced in any method or in `engine.py`.
   - Confirmed `evaluate_debris_hazard()` cannot retire a car (`+0.35` damage, `+1.20s` penalty only).
   - Confirmed `ReliabilityEngine` is the sole per-lap car-retirement loop in `engine.py`.
2. **Historical dataset query (`data/historical/historical_race_results.parquet`):**
   - Computed exact per-year and 114-race DNF breakdowns across `2,278` starts.
3. **Existing test suite check:**
   - Ran `./venv/bin/pytest tests/test_simulation_stage5.py tests/test_overtaking_calibration.py tests/test_validation_fixes.py -v` → **13 passed, 0 failed, 0 skipped, 0 warnings in 7.08s**.

---

## 6. Potential Consequences of Correction

1. **Incident & Total DNF restoration:**
   - Activating a per-car per-lap solo incident evaluation using `base_rate` (~`0.0005–0.0008` per car per lap, yielding `~0.5–0.8` solo incident DNFs across ~`1,000` active car-laps per race) would lift `incident_dnfs_per_race` from `~0.13` to `~0.65–0.95`.
   - Combined with existing `ReliabilityEngine` (`~1.30/race`), `total_dnfs_per_race` would rise from `~1.45` to `~2.0–2.3/race`, aligning closely with 2024 (`2.17/race`) and the `HISTORICAL_F1_BENCHMARKS` norm (`2.40/race`).
2. **Safety Car / VSC coupling risk:**
   - Currently, SC (`0.389–0.424/race`) and VSC (`0.620–0.665/race`) sit below `HISTORICAL_F1_BENCHMARKS` (`0.85` SC, `0.65` VSC) because incident DNFs are missing.
   - If solo incident DNFs trigger `100%` full Safety Cars, SC rates could overshoot; routing stranded solo incidents through a calibrated split (e.g., `~30–35%` SC / `~65–70%` VSC, mirroring `ReliabilityEngine`'s `35%` SC / `65%` VSC split for stranded cars) should move SC/VSC toward historical norms without spiking restarts.
   - Because `engine.py` already guards `evaluate_overtake_contact` with `not is_restart_lap` and `pair_cooldown`, adding solo incidents will **not** re-introduce the earlier SC-compression → overtake-contact feedback loop, provided solo incident evaluation itself is gated or attenuated under `SC`/`VSC` (when cars run at controlled delta speeds).
3. **Distribution & strategy side effects:**
   - Higher DNF attrition slightly widens P05–P95 finishing tails and increases opportunistic SC/VSC pit windows, without breaking the 2-stop dry strategy rebalance.

---

## 7. Recommended Next Steps

If approved as a targeted implementation stage:
1. **Wire `IncidentEngine.evaluate_solo_incident()`** (or equivalent per-car per-lap method in `src/simulation/incidents.py`) using `self.base_rate`, called from `src/simulation/engine.py` under `GREEN` (and suppressed/heavily attenuated under `SC`/`VSC`).
2. **Apply circuit/weather/tyre-age modifiers** cautiously so high-risk street/wet circuits scale above low-attrition circuits without exceeding `HISTORICAL_F1_BENCHMARKS["incident_dnfs_per_race"]["max"] = 2.20`.
3. **Calibrate SC/VSC dispatch** for stranded solo incidents (preferring VSC for recoverable/off-line stops and SC for barrier impacts) so `safety_cars_per_race` stays near `0.6–0.9`.
4. **Optionally review `ReliabilityEngine.base_hazard_per_lap`** (`0.0012`, currently yielding `~1.30` mech DNFs/race vs. `0.67–0.75` in 2024–2025) if modern-era mechanical attrition alignment is desired alongside the incident fix.
5. **Re-run 5,000-sim Monte Carlo validation** across Bahrain, Silverstone, and Monza plus the full pytest suite.

---

## 8. Limitations & Confidence Level

- **Confidence:** **High** on root cause (`IncidentEngine.base_rate` dead code is directly verified by `grep -rn` and inspection of `incidents.py` and `engine.py`) and **High** on empirical deficit (`114`-race 2021–2025 dataset comparison).
- **Limitations:**
  - `29` retirements in 2021–2025 are logged ambiguously as `"Retired"` (`0.254/race`) in `historical_race_results.parquet` and cannot be cleanly split into mechanical vs. incident without external FIA stewarding records.
  - Exact parameter tuning for `base_rate` and SC/VSC split requires simulation sweeps, which were intentionally excluded under this assessment-only scope.

---

## 9. Mandatory Testing & Integrity Audit

- **Files modified:** None (assessment-only; only `docs/PACE_INCIDENT_CALIBRATION_ASSESSMENT.md` created).
- **Parameters / datasets / Git history / tags:** Unchanged.
- **Test check run:**
  - Command: `./venv/bin/pytest tests/test_simulation_stage5.py tests/test_overtaking_calibration.py tests/test_validation_fixes.py -v`
  - Result: **13 passed, 0 failed, 0 skipped, 0 warnings in 7.08s**.
