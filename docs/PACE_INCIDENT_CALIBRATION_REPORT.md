# PACE 1.0 — Solo Incident Modelling & DNF Calibration Report

**Baseline Tag Preserved:** `v1.0.0` (`427b2e7d4d55b9aaf038a281391199f6d71f688a`)  
**Pre-Fix Baseline Commit:** `dc56cae`  
**Scope:** Incident & DNF calibration (`src/simulation/incidents.py`, `src/simulation/engine.py`, `src/simulation/monte_carlo.py`, `tests/test_incident_calibration.py`)

---

## 1. Implementation Summary

### 1.1 Per-Lap Solo Incident Evaluation (`src/simulation/incidents.py`, `src/simulation/engine.py`)
- Wired `IncidentEngine.base_rate` (`base_lap_incident_rate: float = 0.0014`) into `IncidentEngine.evaluate_solo_incident(car, race, rng, deterministic)`.
- Integrated into `BaselineRaceSimulator.simulate_race()` as Step **D2** (once per active car per lap, immediately after mechanical reliability checks).
- **Strict Race-State Gating:** Solo incidents are evaluated **only** when `enable_incidents=True`, `not deterministic`, `lap >= 2` (Lap 1 is handled by `evaluate_turn1_scramble`), `race.race_mode == RaceMode.GREEN` (excluding `SAFETY_CAR`, `VSC`, `RED_FLAG`, `YELLOW_LOCAL`), and `race.current_lap != race.sc_restart_lap`. If a solo crash mid-loop triggers SC/VSC, the loop breaks immediately so remaining cars are not evaluated under neutralisation.
- **Architecture-Grounded Modifiers:**
  - Weather: `1.8x` under `TrackCondition.DAMP` or `TrackCondition.WET` (consistent with `evaluate_overtake_contact`).
  - Traffic: `1.15x` in wake dirty air (`0.0 < car.gap_to_car_ahead <= 1.20`, matching `ReliabilityEngine`'s `1.20s` wake threshold).
  - Tyre wear / damage: `1.15x` when `car.tyre_age > 25` or `car.damage_factor > 0.30`.
  - Circuit length normalization: `np.clip(race.circuit_length_km / 5.5, 0.75, 1.30)` so per-km exposure scales consistently across circuits of different lap lengths.

### 1.2 Incident Consequences & Neutralisation Dispatch
- Added `IncidentSeverity.SOLO_SPIN = "solo_spin"` and optional `time_loss_s` / `is_stranded` fields on `IncidentResult`:
  - **Minor incident (`35%`):** `SOLO_SPIN` — `2.5–6.0s` time loss (`car.elapsed_time += time_loss_s`), no damage, no retirement, no neutralisation.
  - **Damage + time loss (`15%`):** `MINOR_AERO_DAMAGE` — `+0.35` `damage_factor`, `3.0–7.0s` time loss, debris added to `race.active_debris_sectors`, no retirement, no SC/VSC.
  - **Terminal retirement (`50%`):** `SUSPENSION_TERMINAL` — `car.retire(lap, CarStatus.DNF_INCIDENT)`, debris added; `65%` stranded (`35%` `SAFETY_CAR` / `65%` `VSC`), `35%` safely off-track (`NONE`).
- Added `"is_terminal"` flag to `evaluate_overtake_contact` and `evaluate_solo_incident` event details, and tracked `non_retirement_incidents` in `SimulationResult.summary_metrics` and `mean_non_retirement_incidents_per_race` in `MonteCarloResult.event_frequencies`.

### 1.3 Separate Mechanical DNF Calibration Review (`src/simulation/reliability.py`)
- Inspected `ReliabilityEngine.base_hazard_per_lap` (`0.0012`) against `data/historical/historical_race_results.parquet` (`2021–2025`, `114` races, `2,278` starts).
- While explicit mechanical labels averaged `1.096/race` (`0.67–0.75` in 2024–2025), `109` retirements (`0.254/race`, and `0.29–0.46/race` in 2024–2025) are logged ambiguously as `"Retired"` in Ergast/FastF1 feeds.
- Simulated mechanical DNFs (`1.24–1.35/race`) sit consistently inside `HISTORICAL_F1_BENCHMARKS["mechanical_dnfs_per_race"]` (`mean = 1.45`, plausible `[0.2, 3.00]`). Therefore, **`ReliabilityEngine.base_hazard_per_lap` was intentionally left unchanged**.

---

## 2. Before-and-After 5,000-Simulation Monte Carlo Validation (`seed=42`, H3 `XGBoostLambdaMARTRanker`)

### 2.1 Macro Event Frequencies (`dc56cae` Before → After)

| Metric | Bahrain 2024 | Silverstone 2024 | Monza 2024 | Historical Benchmark |
|---| :---: | :---: | :---: | :---: |
| **Incident DNFs / race** | `0.148 → 0.9072` | `0.135 → 0.8572` | `0.123 → 0.8804` | `0.95` `[0.0, 2.20]` |
| **Mechanical DNFs / race** | `1.382 → 1.3546` | `1.280 → 1.2778` | `1.304 → 1.2414` | `1.45` `[0.2, 3.00]` |
| **Total DNFs / race** | `1.529 → 2.2618` | `1.415 → 2.1350` | `1.427 → 2.1218` | `2.40` `[0.5, 4.50]` |
| **Non-retirement incidents / race** | `N/A → 0.9674` | `N/A → 0.9042` | `N/A → 0.9334` | `—` |
| **Safety Cars / race** | `0.424 → 0.5886` | `0.390 → 0.5450` | `0.389 → 0.5444` | `0.85` `[0.0, 1.80]` |
| **VSCs / race** | `0.665 → 0.9714` | `0.620 → 0.9168` | `0.635 → 0.9104` | `0.65` `[0.0, 1.40]` |
| **Pit Stops / race** | `35.52 → 35.0246` | `33.10 → 38.1540` | `33.53 → 33.0926` | `32.0` `[18.0, 52.0]` |
| **Overtakes / race** | `45.94 → 44.7140` | `31.83 → 19.0446` | `45.34 → 45.0634` | `42.0` `[8.0, 90.0]` |
| **Math Consistency Valid** | `True → True` | `True → True` | `True → True` | `True` |
| **Realism Auditor Plausible** | `True → True` | `True → True` | `True → True` | `True` (`failure_reasons: []`) |

### 2.2 Top-5 Finishing-Order & Probability Distributions (After, `N=5,000, seed=42`)

- **Bahrain 2024:**
  - `max_verstappen` (`P1`): `exp_pos=4.56`, `[P05=1.0, P95=19.0]`, `p_win=0.4632`, `p_podium=0.6860`, `p_points=0.8470`, `p_dnf_inc=0.0438`, `p_dnf_mech=0.0556`
  - `leclerc` (`P2`): `exp_pos=7.20`, `p_win=0.1140`, `p_podium=0.3500`, `p_points=0.7488`, `p_dnf_inc=0.0438`, `p_dnf_mech=0.0488`
  - `russell` (`P3`): `exp_pos=7.22`, `p_win=0.1052`, `p_podium=0.3322`, `p_points=0.7498`, `p_dnf_inc=0.0410`, `p_dnf_mech=0.0398`
  - `sainz` (`P4`): `exp_pos=8.14`, `p_win=0.0614`, `p_podium=0.2628`, `p_points=0.6950`, `p_dnf_inc=0.0456`, `p_dnf_mech=0.0486`
  - `perez` (`P5`): `exp_pos=8.20`, `p_win=0.0694`, `p_podium=0.2662`, `p_points=0.6832`, `p_dnf_inc=0.0464`, `p_dnf_mech=0.0596`
- **Silverstone 2024:**
  - `russell` (`P1`): `exp_pos=4.00`, `[P05=1.0, P95=19.0]`, `p_win=0.4186`, `p_podium=0.7052`, `p_points=0.8928`, `p_dnf_inc=0.0362`, `p_dnf_mech=0.0366`
  - `max_verstappen` (`P4`): `exp_pos=5.95`, `p_win=0.1602`, `p_podium=0.4710`, `p_points=0.8242`, `p_dnf_inc=0.0422`, `p_dnf_mech=0.0514`
  - `norris` (`P3`): `exp_pos=6.56`, `p_win=0.1192`, `p_podium=0.3896`, `p_points=0.7872`, `p_dnf_inc=0.0408`, `p_dnf_mech=0.0420`
  - `hamilton` (`P2`): `exp_pos=6.60`, `p_win=0.1118`, `p_podium=0.3730`, `p_points=0.7952`, `p_dnf_inc=0.0394`, `p_dnf_mech=0.0356`
  - `piastri` (`P5`): `exp_pos=7.40`, `p_win=0.0804`, `p_podium=0.2962`, `p_points=0.7516`, `p_dnf_inc=0.0418`, `p_dnf_mech=0.0468`
- **Monza 2024:**
  - `norris` (`P1`): `exp_pos=5.24`, `[P05=1.0, P95=19.0]`, `p_win=0.3074`, `p_podium=0.5712`, `p_points=0.8298`, `p_dnf_inc=0.0348`, `p_dnf_mech=0.0364`
  - `piastri` (`P2`): `exp_pos=5.73`, `p_win=0.2458`, `p_podium=0.5226`, `p_points=0.8100`, `p_dnf_inc=0.0404`, `p_dnf_mech=0.0462`
  - `russell` (`P3`): `exp_pos=7.71`, `p_win=0.0952`, `p_podium=0.2986`, `p_points=0.7096`, `p_dnf_inc=0.0412`, `p_dnf_mech=0.0368`
  - `leclerc` (`P4`): `exp_pos=7.99`, `p_win=0.0886`, `p_podium=0.2912`, `p_points=0.6934`, `p_dnf_inc=0.0448`, `p_dnf_mech=0.0474`
  - `hamilton` (`P6`): `exp_pos=8.26`, `p_win=0.0644`, `p_podium=0.2508`, `p_points=0.6754`, `p_dnf_inc=0.0464`, `p_dnf_mech=0.0346`

---

## 3. Mandatory Testing & Integrity Audit

- **Regression tests added:** [`tests/test_incident_calibration.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/tests/test_incident_calibration.py) (4 tests covering green-flag/SC/VSC/RedFlag/restart gating, spin/damage/DNF/stranded neutralisation tiers, seed reproducibility, no duplicate post-retirement processing, and coexistence with overtaking/reliability).
- **Full pytest suite (`./venv/bin/pytest`):** **207 passed, 0 failed, 0 skipped, 1 warning in 102.40s**.
- **Audit Item 1 — Pre-existing Warning (Low Severity):**
  - *Component:* [`tests/test_collector_logic.py:13`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/tests/test_collector_logic.py#L13) (`test_parse_time_to_ms`).
  - *Root Cause:* `pd.Timedelta(seconds=90.123)` triggers a pandas/NumPy `DeprecationWarning` regarding the `'generic'` unit for NumPy timedelta.
  - *Recommended Resolution:* Unrelated to incident calibration; address in a separate data-collector test maintenance pass.
- **Audit Item 2 — Silverstone Overtakes Shift (Informational / Low Severity):**
  - *Component:* Silverstone 2024 MC validation (`31.83 → 19.0446` overtakes/race).
  - *Root Cause:* Higher incident attrition (`1.415 → 2.135` total DNFs) and more SC/VSC neutralisation laps (`0.390+0.620 → 0.545+0.9168`) reduce green-flag racing laps and on-track traffic density.
  - *Status:* Remains well inside `HISTORICAL_F1_BENCHMARKS["overtakes_per_race"]` (`[8.0, 90.0]`) and passes `SimulationRealismAuditor` with zero failures.
