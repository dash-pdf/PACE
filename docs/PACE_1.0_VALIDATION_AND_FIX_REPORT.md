# PACE 1.0 — Model Validation & Coordinated Fix Report

**Date:** 2026-12-01  
**Baseline Tag Preserved:** `v1.0.0` (`ba1f4af`, untouched)  
**Target Branch:** `main`  

---

## 1. Summary of Coordinated Fixes

1. **Incident & Safety Car Feedback Loop (`CRITICAL`):**
   - [`src/simulation/incidents.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/incidents.py): Calibrated `overtake_contact_prob` from `0.025` to `0.006`, `turn1_incident_prob` from `0.055` to `0.045`, `base_lap_incident_rate` from `0.0008` to `0.0005`, and reduced terminal collision severity shares (`12%` multi-car, `18%` single-car suspension, `25%` puncture, `45%` minor aero).
   - [`src/simulation/engine.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/engine.py): Moved `evaluate_overtake_contact()` to run **only when `ot_res.attempted` is `True`** (and not on the immediate SC restart lap), and shifted stranded mechanical retirement neutralisations to `35%` SC / `65%` VSC.
   - [`src/simulation/neutralisation.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/neutralisation.py): Widened `compress_field_under_safety_car()` spacing from `0.65–1.25s` to `0.85–1.60s`.
2. **Pit Strategy & Unintended Third Stops (`HIGH`):**
   - [`src/simulation/strategy.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/strategy.py): Raised `is_high_deg` threshold (`circuit_tyre_stress > 4.6` or `driver_deg_rate >= 0.085`), gated opportunistic SC/VSC stops on `car.pit_stops_count < stint_plan.total_stops`, and rebalanced remaining `stint_lengths` across all remaining stints whenever an opportunistic SC/VSC stop is taken.
3. **Overtaking Inflation (`HIGH`):**
   - [`src/simulation/engine.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/engine.py): Added a 3-lap per-car `overtake_cooldown` after being overtaken and increased post-overtake sector separation from `±0.22s` (`0.44s`) to `±0.42s` (`0.84s`).
   - [`src/simulation/traffic.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/traffic.py): Required `net_pace_delta >= 0.25` to launch an overtake attempt (removing the `tyre_age_diff < 5` bypass) and set logistic `scale = 0.30`.
4. **`SimulationRealismAuditor` Hardening (`HIGH`):**
   - [`src/simulation/realism.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/simulation/realism.py): Tightened `HISTORICAL_F1_BENCHMARKS` upper bounds (`safety_cars <= 1.80`, `vsc <= 1.40`, `total_dnfs <= 4.50`, `overtakes <= 90.0`, `pit_stops <= 52.0`), enforced `max_ratio` checks (`ratio_to_historical <= max_ratio`), and added `failure_reasons` diagnostics.
5. **Standalone `--simulate-race` Alignment (`CRITICAL`):**
   - [`main.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/main.py): Replaced `prior_events[:15]` (1950–1951) and hardcoded `82.0/88.0` / `seed=42` with the 5-season lookback (`prior_events[-15:]`), `FeaturePipeline.compile_event_bundle()`, `XGBoostLambdaMARTRanker(random_state=args.seed)`, `get_circuit_profile(circuit_id)`, and `args.seed`.
6. **Championship Forecast & Sprint Accounting (`MEDIUM`):**
   - [`src/data/championship_analytics.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/data/championship_analytics.py): Updated `get_sprint_rounds_for_season()` to merge observed `df_sprints` rounds with `F1ScoringRules.get_known_sprint_rounds(season)` so cutoff slicing never drops upcoming Sprint rounds.
   - [`src/championship/forecaster.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/championship/forecaster.py) & [`main.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/main.py): Added `fallback_dnf_prob=0.08` tail risk in fallback remaining-round simulations and printed remaining sprints, max remaining points, `mcse_title`, and explicit assumptions.

---

## 2. Before-and-After Reproduction Results

### Case 1: 2024 British GP (Silverstone, H3, 500 MC sims, `seed=42`, 52 laps)

| Metric | Before | After |
| :--- | :---: | :---: |
| Mean Safety Cars / race | `2.58` | **`0.45`** |
| Mean VSCs / race | `1.48` | **`0.726`** |
| Mean Incident DNFs / race | `~3.00` (`p_dnf_inc` `10–18%`) | **`0.24`** (`p_dnf_inc` `0.4–2.0%`) |
| Mean Total DNFs / race | `4.29` | **`1.56`** |
| Mean Pit Stops / race | `~56` (3-stop inflation) | **`38.54`** |
| Mean Overtakes / race | `117.76` | `106.78` *(flagged by hardened auditor)* |
| Russell (`P1` grid) `expected_pos` / `p_win` / `p_podium` | `5.47` / `0.308` / `0.594` | **`4.06` / `0.378` / `0.660`** |
| `SimulationRealismAuditor` | `True` (false pass) | **`False`** (flags `overtakes=106.78 > 90.0`) |

### Case 2: 2024 British GP Standalone (`--simulate-race`, 52 laps, `seed=42`)

| Metric | Before | After |
| :--- | :---: | :---: |
| Training Window | `prior_events[:15]` (1950–1951) | **5-season lookback, `prior_events[-15:]`** |
| Winner | Perez (from `P19`) | **Max Verstappen (from `P4`)**, P2 Norris (`P3`), P3 Piastri (`P5`) |
| Total Pit Stops | `48` (all finishers 3 stops) | **`40` (all finishers 2 stops)** |
| DNFs / SCs / VSCs | `6` DNFs (`5` inc) / `4` SC / `2` VSC | **`1` mech DNF, `0` inc / `1` SC / `0` VSC** |
| Total Overtakes | `106` | `109` *(still elevated at `stress=5.0`)* |

### Case 3: 2024 Championship Forecast (Round 20 / 24, 500 sims, `seed=42`)

| Metric | Before | After |
| :--- | :---: | :---: |
| Remaining Sprints | `0` (omitted `[21, 23]`) | **`2` (`[21, 23]`)** |
| Max Remaining Points | `104.0` | **`120.0`** |
| Piastri (`251` pts) Elimination | `True` (`355 < 362`, wrong) | **`False` (`371 >= 362`, correct)** |
| Verstappen `p_title` / `expected_pts` | `0.996` / `443.92` | **`0.992` / `429.81`** (`mcse=0.003984`, `std=15.94`) |
| Norris `p_title` / `expected_pts` | `0.004` / `383.75` | **`0.008` / `373.99`** |

### Multi-Circuit Generalization Check (`100` MC sims, `seed=42`, `-(grid-1)*0.4` utility)
- `2024 R01 (bahrain)`: `SC=0.40, VSC=0.70, DNF=1.59 (Inc=0.15), OT=96.5, Pits=34.3` (`Plausible=False` on `OT=96.5 > 90.0`)
- `2024 R12 (silverstone)`: `SC=0.51, VSC=0.68, DNF=1.57 (Inc=0.21), OT=81.2, Pits=31.8` (**`Plausible=True`**)
- `2024 R16 (monza)`: `SC=0.48, VSC=0.64, DNF=1.57 (Inc=0.26), OT=98.8, Pits=32.2` (`Plausible=False` on `OT=98.8 > 90.0`)
- `2023 R10 (silverstone)`: `SC=0.52, VSC=0.61, DNF=1.67 (Inc=0.31), OT=80.1, Pits=31.7` (**`Plausible=True`**)

---

## 3. Testing Audit & Remaining Limitations

- **Full Test Suite (`./venv/bin/pytest`):** **200 passed**, 0 failed, 0 skipped (76.73s), including 4 new regression tests in [`tests/test_validation_fixes.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/tests/test_validation_fixes.py).
- **Non-Blocking Warning:** 1 third-party `DeprecationWarning` in [`tests/test_collector_logic.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/tests/test_collector_logic.py#L13) (`pd.Timedelta(seconds=90.123)` under installed pandas/NumPy). Severity: Low; no functional impact.
- **Remaining Limitation (Overtaking Count on High-DRS Tracks / Tight Utilities):** With `utility_scaling_factor = 0.05` and `XGBoostLambdaMARTRanker`, `mean_overtakes_per_race` (`106.78` at Silverstone; `96.5` at Bahrain; `98.8` at Monza) still exceeds the tightened `90.0` (`2.15x`) realism cap, and the hardened `SimulationRealismAuditor` now accurately flags those runs (`Realism Plausible: False`) instead of silently passing them.
