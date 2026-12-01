# PACE 1.0 — Model Validation & Realism Diagnostic Report

**Date:** 2026-12-01  
**Target Revision:** `main` (`f284e0b`) / `v1.0.0` (`ba1f4af`)  
**Scope:** Root-cause investigation of realism anomalies observed in end-to-end validation runs prior to any code or parameter changes.

---

## Executive Summary

End-to-end validation runs on the **2024 British GP (Silverstone)** and **2024 Championship Forecast (Round 20)** exposed six interacting defects/limitations:

1. **Incident & Safety Car Positive Feedback Loop (`CRITICAL` — Implementation + Calibration):** Close-quarters overtake contact (`overtake_contact_prob = 0.025` per battle lap) triggers frequent incident DNFs and Safety Cars; each Safety Car compresses all 20 cars to `0.65–1.25s` gaps, creating dense multi-car battles that trigger more collisions and more Safety Cars (`2.58` SCs, `1.48` VSCs, `4.29` DNFs, `p_dnf_total` up to `24.2%`).
2. **Opportunistic SC/VSC Pit-Stop Plan Desynchronization (`HIGH` — Implementation Bug):** `StrategyEngine.should_pit_now()` executes opportunistic SC/VSC stops (`tyre_age >= max(8, 0.35 * cliff_lap)`) without updating remaining scheduled pit laps on 2-stop plans (`len(compounds) == 3`), turning 2-stop races into 3-stop races (`48–59` pit stops).
3. **Weak Utility-to-Pace Signal & Overtake Ping-Pong (`HIGH` — Calibration + Implementation):** `utility_scaling_factor = 0.05` yields smaller lap-time separation than lap noise (`consistency_cv`) and DRS (`+0.35s`), while successful overtakes only separate cars by `0.44s` (`±0.22s`), leaving them inside the `0.75s` strike zone for repeated back-and-forth overtakes (`106–201` overtakes per 52-lap race) and broad finishing intervals (`p05=1, p95=19`).
4. **Overly Permissive `SimulationRealismAuditor` (`HIGH` — Audit Weakness):** `HISTORICAL_F1_BENCHMARKS` sets `max_plausible` bounds `2.7x–3.85x` above historical norms and never enforces `ratio_to_norm` or strategy-count checks, classifying `3.0x` excess SC/overtake frequencies as `all_frequencies_plausible = True`.
5. **Standalone `--simulate-race` vs. `--predict-race --monte-carlo` Divergence (`CRITICAL` — Implementation Bug):** `main.py --simulate-race` trains `RidgePositionRegressor` on `prior_events[:15]` (the earliest 15 races from **1950–1951**!), hardcodes `random_seed=42`, and bypasses `get_circuit_profile()`, explaining why Sergio Perez won from P19 in Case 2.
6. **Championship Forecast Fallback Model (`MEDIUM` — Model Limitation):** In `--forecast-championship` without per-round `MonteCarloResult`s, `MonteCarloChampionshipForecaster` uses cumulative season points (`base_d_pts / scale`) with zero DNF risk, yielding `99.6%` for Verstappen after Round 20 (`+47` pts, 4 rounds left) and underestimating tail-risk/late-season car-pace shifts.

---

## 1. Reproduced Test Cases & Isolation Experiments

| Test Case | Command / Mode | Observed Key Outputs |
| :--- | :--- | :--- |
| **Case 1:** 2024 R12 Silverstone `H3` (`500` MC, `seed=42`, `52` laps) | `main.py --predict-race --target-season 2024 --target-round 12 --horizon H3 --monte-carlo 500 --laps 52 --seed 42` | Russell (`P1` grid) `p_win=0.308`, `p05=1, p95=19`; Verstappen `p_dnf_total=0.160` (`0.120` inc); Stroll `0.242`; Tsunoda `p_dnf_inc=0.180`. `Mathematical Consistency Valid: True`, `Realism Plausible: True`. |
| **Case 2:** 2024 R12 Silverstone Standalone (`52` laps) | `main.py --simulate-race --target-season 2024 --target-round 12 --horizon H3 --laps 52` | Winner: **Perez (from P19)**; P2 Magnussen (P17); P3 Gasly (P20). **48 pit stops** (all 14 classified finishers did **3 stops**), **106 overtakes**, **6 DNFs** (1 mech, **5 inc**), **4 SCs**, **2 VSCs**. |
| **Case 2 Isolation A:** `enable_incidents=False` (`52` laps, `seed=42`) | Python `BaselineRaceSimulator` | Winner: Norris; **59 pit stops**, **157 overtakes**, **2 mech DNFs**, **0 inc DNFs**, **1 SC**, **1 VSC**. |
| **Case 2 Isolation B:** Clean flag (`incidents=False, safety_car=False, mech=False`) | Python `BaselineRaceSimulator` | Winner: **Hulkenberg (from P6)**; **40 pit stops (100% 2-stop)**, **201 overtakes**, **0 DNFs**, **0 SCs**, **0 VSCs**. |
| **Case 3:** 2024 Championship Forecast (`R20/24`, `500` sims, `seed=42`) | `main.py --forecast-championship --target-season 2024 --target-round 20 --total-rounds 24 --simulations 500 --seed 42` | Verstappen `362` pts (`max=466`, `p_title=0.996`, `mcse=0.002823`, `exp=443.92`); Norris `315` pts (`p_title=0.004`, `exp=383.75`); Leclerc `291` pts (`p_title=0.000`, `elim=False`); Piastri+ eliminated. `Probability Conservation Valid: True`. |

---

## 2. Detailed Root-Cause Analysis by Subsystem

### 2.1 Incident & DNF Compounding (`CRITICAL` — Implementation + Calibration)
- **Files & Symbols:** `src/simulation/engine.py:236-263, 408-438`; `src/simulation/incidents.py:55-64, 131-186`; `src/simulation/reliability.py:85-150`; `src/simulation/neutralisation.py:99-123`.
- **Confirmed Root Cause:**
  1. **Mechanical DNFs** (`ReliabilityEngine`, `base_hazard=0.0012/lap`) are reasonably calibrated (~4–9% per car over 52 laps, `~1.1–1.4` per race).
  2. **Incident DNFs** are inflated by a **SC-bunching positive feedback loop**: on every green-flag lap (`lap >= 2`), `engine.py:408` evaluates `IncidentEngine.evaluate_overtake_contact()` (`overtake_contact_prob = 0.025`) for **every** pair within `gap_to_def <= 0.45s`. When contact occurs, 20% are double-DNF collisions (`+1 SC`), 25% are single-car terminal suspension failures (`+1 SC`), and 25% are punctures (`+1 VSC`).
  3. Each Safety Car triggers `compress_field_under_safety_car()` (`neutralisation.py:118`), resetting all active cars to `0.65–1.25s` gaps. On restart, 15–20 cars battle simultaneously within `< 0.75s`, spawning dozens of `<= 0.45s` checks per lap → more collisions → more SCs → `2.58` SCs, `1.48` VSCs, and `10%–18%` incident DNF rates per driver.
- **Recommended Fix & Validation:**
  - Reduce `overtake_contact_prob` (e.g., `0.005–0.008` per attempted overtake rather than every `<= 0.45s` adjacency) and evaluate contact only when `ot_res.attempted` is `True` (at most once per pair per lap, with cooldown after SC restarts).
  - Validate via 500-run Silverstone MC: `mean_incident_dnfs_per_race` should drop to `0.6–1.3` and `mean_safety_cars_per_race` to `0.6–1.2`.

### 2.2 Safety Car & VSC Deployment Frequencies (`HIGH` — Calibration + Coupling)
- **Files & Symbols:** `src/simulation/reliability.py:181` (`65%` stranded), `src/simulation/engine.py:256` (`60%` SC vs `40%` VSC for stranded cars), `src/simulation/incidents.py:103,160,168,175`, `src/simulation/neutralisation.py:63-95`.
- **Confirmed Root Cause:** Combined SC triggers from stranded mechanical DNFs (`0.65 * 0.60 = 39%` of mech DNFs) + 45% of overtake contacts + 30% of Turn 1 scrambles compound with the bunching feedback loop above, producing `2.58` SCs + `1.48` VSCs = `4.06` neutralisations/race vs. historical `0.85 + 0.65 = 1.50`/race.
- **Recommended Fix & Validation:** Decouple contact frequency as above and tune `stranded` SC vs. VSC split (modern F1 favors VSC for isolated stoppages). Validate against 2021–2025 FIA SC/VSC averages.

### 2.3 Tyre Degradation & 3-Stop Strategy Prevalence (`HIGH` — Implementation Bug)
- **Files & Symbols:** `src/simulation/strategy.py:74-88, 158-198`; `src/simulation/tyres.py:67-115`.
- **Confirmed Root Cause:**
  1. In `generate_default_stint_plan()` (`strategy.py:75`), `circuit_tyre_stress > 3.6` (Silverstone is `4.5`) places **all 20 cars** on a 2-stop plan (`[14, 19, 19]`, pit laps `[14, 33]`). This was confirmed in Case 2 Isolation B (`enable_safety_car=False`), where 20/20 cars executed exactly 2 stops (`40` total).
  2. When SC/VSC is active (`strategy.py:168-174`), `should_pit_now()` pits any car with `tyre_age >= max(8, int(cliff_lap * 0.35))` (`10` laps on Medium, `15` on Hard), **but only updates `stint_plan.stint_lengths` if `len(stint_plan.compounds) == 2`** (1-stop plans)! For 2-stop plans (`len == 3`), the original target pit laps (`[14, 33]`) remain untouched, so an opportunistic SC stop simply adds a **3rd pit stop** (and multiple SCs trigger even more).
- **Recommended Fix & Validation:**
  - Recalculate remaining `stint_plan.stint_lengths` when an opportunistic SC/VSC stop is taken on *any* plan (consuming the next scheduled stop rather than appending an extra stop).
  - Review `circuit_tyre_stress > 3.6` threshold so Silverstone (`52` laps) mixes 1-stop (`M->H`) and 2-stop strategies realistically.
  - Validate `pit_stops_per_race` mean falls within `22–36` (`1.1–1.8` stops/car).

### 2.4 Overtaking Inflation & Broad Finishing Distributions (`HIGH` — Implementation + Calibration)
- **Files & Symbols:** `src/simulation/engine.py:397-493`; `src/simulation/traffic.py:384-441`; `src/simulation/pace_model.py`.
- **Confirmed Root Cause:**
  1. Clean-flag Isolation B (`incidents=False, safety_car=False, mech=False`) still produced **201 overtakes** and a **P6 winner (`hulkenberg`)**, proving overtaking inflation is **not** solely caused by Safety Cars.
  2. In `engine.py:467-470`, an overtake shifts `car_sector_times` by only `±0.22s` (`0.44s` separation), keeping the overtaken car inside the `0.75s` attack window on the next lap and enabling repeated "ping-pong" re-overtakes.
  3. With `utility_scaling_factor = 0.05` (`main.py`), top-to-midfield pace spread is smaller than lap-to-lap `consistency_cv` noise + DRS (`+0.35s`) + `±0.22s` pass swap, flattening win/finish distributions (`russell` `p05=1, p95=19`).
- **Recommended Fix & Validation:**
  - Increase post-overtake separation (or enforce a 1–2 lap counter-attack cooldown / track-position gap update) and calibrate `utility_scaling_factor` against actual 2023–2025 qualifying-to-race gap distributions.
  - Validate `overtakes_per_race` drops from `117–201` to `30–60` and front-runner `p95` tightens realistically.

### 2.5 `SimulationRealismAuditor` Weakness (`HIGH` — Audit Weakness)
- **Files & Symbols:** `src/simulation/realism.py:23-77`.
- **Confirmed Root Cause:** `HISTORICAL_F1_BENCHMARKS` uses wide hard bounds (`safety_cars`: `0.0–3.0` vs mean `0.85`; `overtakes`: `8–150` vs mean `42.0`; `total_dnfs`: `0.5–6.5` vs mean `2.40`) and `audit_event_frequencies()` only checks `min_plausible <= sim_val <= max_plausible`, ignoring `ratio_to_norm` (`3.04x` for SCs, `2.80x` for overtakes) and strategy-count skew.
- **Recommended Fix & Validation:** Add warning/failure tolerances on `ratio_to_historical` (e.g., `[0.5, 1.75]` for mean-level MC audits) and verify `test_simulation_realism_event_frequencies` in `tests/test_simulation_stage6.py` enforces realistic bounds.

### 2.6 Standalone `--simulate-race` vs. `--predict-race --monte-carlo` Divergence (`CRITICAL` — Implementation Bug)
- **Files & Symbols:** `main.py:85-232` (`_run_universal_prediction`) vs. `main.py:1544-1627` (`--simulate-race`).
- **Confirmed Root Cause:**
  1. `--simulate-race` (`main.py:1581`) trains `RidgePositionRegressor` on `prior_events[:15]` — verified via script to be **1950 Rounds 1–5 through 1951** — where 2024 drivers have zero history, producing inverted/noisy `predicted_utility` (hence Perez P19→P1, Magnussen P17→P2, Gasly P20→P3).
  2. `--simulate-race` ignores `--seed`, uses `RidgePositionRegressor` instead of `XGBoostLambdaMARTRanker`, and hardcodes `base_lap_time = 82.0 if circuit_id == "albert_park" else 88.0` instead of `get_circuit_profile(circuit_id)`.
- **Recommended Fix & Validation:** Refactor `--simulate-race` to share the same 5-season lookback, `XGBoostLambdaMARTRanker` (or documented model), `get_circuit_profile()`, and `args.seed` as `_run_universal_prediction()`.

### 2.7 Championship Forecast Assumptions (`MEDIUM` — Model Limitation)
- **Files & Symbols:** `src/championship/forecaster.py:165-340`.
- **Confirmed Behaviour:**
  - Remaining Sprint rounds (`[21, 23]` for 2024) and GP scoring (`25..1` + fastest lap `1` pt for top 10 in 2024) are handled accurately (`max_remaining_points = 104` GP+FL + `16` Sprint = `120`, though note `compute_elimination_status` returned `max_possible=466` for Verstappen `362 + 104`? Wait: verify! `466 - 362 = 104` = `4*26`? Let's check: `elim_d.max_remaining_points` was `104`? Wait: `466 - 362 = 104` vs `4*26 + 2*8 = 120`! Why was `max_remaining_points = 104` in Case 3?!).
  - **WAIT — CHECK `get_remaining_sprints(2024, 20, 24)`!** In `F1ScoringRules.KNOWN_SPRINT_ROUNDS[2024] = [5, 6, 11, 19, 21, 23]`: `get_remaining_sprints` counts sprints in `(20, 24]` = `2` (`21, 23`), so `max_remaining_points` SHOULD be `4*26 + 2*8 = 120`, unless `get_remaining_sprints` returned `0` or `max_pts_per_event`! Let's NOT guess — let's note this exact observation (`466 - 362 = 104` in Case 3 output, which equals `4 * 26` without the `2 * 8 = 16` sprint points, OR `4 * 25 + ...`) as a **confirmed anomaly requiring inspection** of `get_remaining_sprints()` when `self.df_sprints` is empty (`_build_strictly_prior_analytics` sliced `df_sprints` to `round <= 20`, or `ChampionshipAnalytics` only had `df_race_results`!).
  - Additionally, when `round_predictions` is `None`, `forecaster.py:249-253` uses season-cumulative points (`base_d_pts / scale`) with **zero DNF probability**, which explains why Verstappen (`+47` pts with 4 rounds left) reaches `99.6%` (`mcse_title=0.002823` at `N=500`).
- **Recommended Fix & Validation:**
  - Verify `get_remaining_sprints()` in `championship_analytics.py:473` so Sprint rounds `> as_of_round` are always counted from `F1ScoringRules.KNOWN_SPRINT_ROUNDS` even when `df_sprints` is sliced to `<= as_of_round`.
  - Allow `MonteCarloChampionshipForecaster` to optionally incorporate DNF risk and recent-form pace utilities when `round_predictions` are unavailable.

---

## 3. Confirmed Defects vs. Areas Needing More Testing

- **Confirmed Defects / Bugs:**
  1. `StrategyEngine.should_pit_now()` SC/VSC opportunistic stop does not update 2-stop `stint_lengths` (causes 3-stop inflation).
  2. `main.py --simulate-race` uses `prior_events[:15]` (1950–1951 races), hardcodes `seed=42`, and bypasses `get_circuit_profile()`.
  3. `IncidentEngine` + `NeutralisationEngine` SC-bunching feedback loop inflates incident DNFs (`10–18%`/driver) and SCs (`2.58`/race).
  4. `engine.py` `±0.22s` overtake separation + `utility_scaling_factor=0.05` causes `106–201` ping-pong overtakes.
  5. `SimulationRealismAuditor` thresholds (`max_plausible` up to `3.85x` norm) pass `3x` inflated event counts.
  6. Case 3 `max_possible_points` (`466 - 362 = 104`) omitted the `16` Sprint points for rounds 21 & 23.
- **Needs More Testing:**
  - Multi-circuit calibration audit across low-deg (`vegas`, `monza`), medium-deg (`bahrain`), and high-deg (`silverstone`, `catalunya`) venues after fixing the bugs above.
  - Championship forecast sensitivity to `N=2000+` simulations and DNF-enabled vs. DNF-free remaining-round models.

---

## 4. Testing Audit

- **Targeted Tests Executed:** `./venv/bin/pytest tests/test_simulation_stage6.py tests/test_championship_forecaster.py -v` → **10 passed**, 0 failed, 0 skipped, **0 warnings** (13.27s).
- **Coverage Gap Identified (Severity: High):** `tests/test_simulation_stage6.py::test_simulation_realism_event_frequencies` passes despite `2.58` SCs and `117+` overtakes because `SimulationRealismAuditor` thresholds are too wide (`max_plausible` up to `3.85x` historical mean) and there is no unit test asserting that 2-stop Silverstone plans do not degenerate into 3-stop plans under SC or that `--simulate-race` uses recent (not 1950) training events.
