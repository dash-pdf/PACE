# PACE 1.0 — LinkedIn Testing-Phase Visual Assets

This directory contains the visual assets for the PACE 1.0 testing-phase announcement. All figures are derived directly from actual repository code, prediction outputs, and validation reports without fabricated data.

---

## Asset Inventory

### 1. [`01_pace_architecture.png`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/LinkedIn/01_pace_architecture.png)
- **What it represents:** End-to-end implemented PACE 1.0 system architecture across data ingestion (FastF1, Kaggle, Jolpica, OpenF1, TUM Racetrack Database), canonical entity resolution and quality/lineage tracking, temporal cutoff isolation (`H1`/`H2`/`H3`), ranking/DNF models, lap-by-lap stochastic simulation and Monte Carlo ensemble engine, realism/calibration auditing, championship forecasting, and universal CLI/reporting.
- **Source files:** [`main.py`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/main.py), [`src/`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/src/), and [`docs/PACE_CAPABILITY_GUIDE.md`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/docs/PACE_CAPABILITY_GUIDE.md).
- **Important scope note:** Live in-race OpenF1 re-evaluation (`REQ-F2`) is deferred post-1.0 and is explicitly excluded from the implemented pipeline boxes.

### 2. [`02_silverstone_2024_h3_prediction.png`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/LinkedIn/02_silverstone_2024_h3_prediction.png)
- **What it represents:** Top-10 predicted finishing order, Win (`P1`), Podium (`P1–P3`), and Points (`P1–P10`) probabilities, expected finishing positions, and 90% prediction intervals (`P05–P95`) for the **2024 British GP (Silverstone, H3 Post-Qualifying, 500 Monte Carlo simulations, `seed=42`, 52 laps)**.
- **Source data:** Actual CLI JSON export (`round_12_silverstone_H3_prediction.json`) generated at commit `b05d429` via:
  ```bash
  ./venv/bin/python main.py --predict-race --target-season 2024 --target-round 12 --horizon H3 --monte-carlo 500 --laps 52 --seed 42 --export-report
  ```
- **Caveats & limitations:**
  - Replay runs in `EVENT_TIME_ONLY` isolation mode (`SUPPORTED_MISSING_OPTIONAL` coverage; no target-weekend practice telemetry locally for Round 12).
  - `SimulationRealismAuditor` flagged `overtakes_per_race=106.78` above the `90.0` (`2.15x`) cap (`Mathematical Consistency Valid: True`, `Realism Plausible: False`).

### 3. [`03_model_validation_before_after.png`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/LinkedIn/03_model_validation_before_after.png)
- **What it represents:** Experimental before-and-after validation metrics for the **2024 British GP (Silverstone, H3, 500 Monte Carlo simulations, `seed=42`)** comparing baseline `v1.0.0` against the coordinated validation fixes (`b05d429`).
- **Metrics shown:** Safety Cars (`2.58 → 0.45`), VSCs (`1.48 → 0.73`), Incident DNFs (`3.00 → 0.24`), Total DNFs (`4.29 → 1.56`), Pit Stops (`56.0 → 38.54`), and Overtakes (`117.76 → 106.78`, highlighted in amber as **Remaining Issue — Flagged > 90.0 Cap**), alongside 2021–2025 FIA historical norms.
- **Source report:** [`docs/PACE_1.0_VALIDATION_AND_FIX_REPORT.md`](file:///Users/venkateswarannatarajan/Darsh/Projects/PACE/docs/PACE_1.0_VALIDATION_AND_FIX_REPORT.md).
- **Caveats & limitations:** Labeled explicitly as **experimental validation, not proof of complete model accuracy**. Overtaking volume under `XGBoostLambdaMARTRanker` with `utility_scaling_factor = 0.05` remains above the `90.0` realism cap and is actively surfaced by the hardened auditor.

---

## How the Visuals Were Generated

All three `300 DPI` PNG files were generated deterministically with Python (`matplotlib`) directly from the repository architecture, `round_12_silverstone_H3_prediction.json`, and `docs/PACE_1.0_VALIDATION_AND_FIX_REPORT.md` without modifying application code, model parameters, tests, datasets, or the `v1.0.0` release tag.
