"""PACE: Monte Carlo Championship Forecaster & What-If Scenario Engine (Phase 7).

Simulates remaining Formula 1 championship rounds from any mid-season cutoff
(`as_of_round`), reusing `ChampionshipAnalytics`, `F1ScoringRules`,
`apply_fia_countback_tiebreak`, and `MonteCarloResult` / `MonteCarloSimulationEngine`.

Guarantees:
- Zero future-result leakage: strictly conditions on rounds <= `as_of_round`.
- Exact probability conservation: sum P(Title) == 1.0 and doubly-stochastic rank matrices.
- Clear separation between mathematical elimination (`max_possible < leader_points`)
  and probabilistic championship title odds (`p_title`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from src.data.championship_analytics import (
    ChampionshipAnalytics,
    F1ScoringRules,
    MathematicalEliminationReport,
    apply_fia_countback_tiebreak,
)
from src.simulation.monte_carlo import MonteCarloResult, MonteCarloSimulationEngine


@dataclass(frozen=True)
class WhatIfScenario:
    """Conditional overrides for one or more remaining championship rounds."""
    round_num: int
    driver_overrides: Dict[str, int] = field(default_factory=dict)
    sprint_overrides: Dict[str, int] = field(default_factory=dict)
    fastest_lap_driver: Optional[str] = None
    description: str = ""


@dataclass
class ChampionshipForecastResult:
    """Probabilistic WDC and WCC forecast from a mid-season cutoff."""
    season: int
    as_of_round: int
    total_rounds: int
    remaining_rounds: List[int]
    remaining_sprint_rounds: List[int]
    n_simulations: int
    random_seed: int
    driver_forecast: pd.DataFrame
    constructor_forecast: pd.DataFrame
    driver_rank_matrix: np.ndarray
    constructor_rank_matrix: np.ndarray
    driver_ids: List[str]
    constructor_ids: List[str]
    elimination_report_drivers: MathematicalEliminationReport
    elimination_report_constructors: MathematicalEliminationReport
    limitations: List[str] = field(default_factory=list)

    def verify_probability_conservation(self, tolerance: float = 1e-6) -> Dict[str, Any]:
        """Verify WDC/WCC title probabilities sum to 1.0 and rank matrices are doubly stochastic."""
        d_title_sum = float(self.driver_forecast["p_title"].sum()) if not self.driver_forecast.empty else 0.0
        c_title_sum = float(self.constructor_forecast["p_title"].sum()) if not self.constructor_forecast.empty else 0.0

        d_row_err = float(np.max(np.abs(self.driver_rank_matrix.sum(axis=1) - 1.0))) if self.driver_rank_matrix.size else 0.0
        d_col_err = float(np.max(np.abs(self.driver_rank_matrix.sum(axis=0) - 1.0))) if self.driver_rank_matrix.size else 0.0
        c_row_err = float(np.max(np.abs(self.constructor_rank_matrix.sum(axis=1) - 1.0))) if self.constructor_rank_matrix.size else 0.0
        c_col_err = float(np.max(np.abs(self.constructor_rank_matrix.sum(axis=0) - 1.0))) if self.constructor_rank_matrix.size else 0.0

        valid = (
            abs(d_title_sum - 1.0) <= tolerance
            and abs(c_title_sum - 1.0) <= tolerance
            and d_row_err <= tolerance
            and d_col_err <= tolerance
            and c_row_err <= tolerance
            and c_col_err <= tolerance
        )
        return {
            "is_valid": bool(valid),
            "driver_title_prob_sum": d_title_sum,
            "constructor_title_prob_sum": c_title_sum,
            "driver_max_matrix_error": max(d_row_err, d_col_err),
            "constructor_max_matrix_error": max(c_row_err, c_col_err),
        }


def _sample_permutation_from_mc_result(
    mc_result: MonteCarloResult,
    drivers: List[str],
    rng: np.random.Generator,
    locked_positions: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """Sample a valid 1..N finishing permutation consistent with MonteCarloResult log-odds."""
    # Derive utilities from -expected_position so better expected finishes rank higher
    utilities = np.array(
        [-float(mc_result.expected_position.get(d, len(drivers) * 0.6)) for d in drivers],
        dtype=float,
    )
    return _sample_gumbel_permutation(drivers, utilities, rng, locked_positions=locked_positions)


def _sample_gumbel_permutation(
    drivers: List[str],
    utilities: np.ndarray,
    rng: np.random.Generator,
    locked_positions: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """Sample a mutually exclusive 1..N finishing order via Gumbel-Max with optional locks."""
    n = len(drivers)
    locks = locked_positions or {}
    assigned: Dict[str, int] = {}
    used_positions = set()

    for d, pos in locks.items():
        if d in drivers and 1 <= int(pos) <= n and int(pos) not in used_positions:
            assigned[d] = int(pos)
            used_positions.add(int(pos))

    free_indices = [i for i, d in enumerate(drivers) if d not in assigned]
    free_positions = [p for p in range(1, n + 1) if p not in used_positions]

    if free_indices:
        gumbel_noise = rng.gumbel(loc=0.0, scale=1.0, size=len(free_indices))
        scores = utilities[free_indices] + gumbel_noise
        order = np.argsort(-scores)
        for rank_idx, free_idx in enumerate(order):
            assigned[drivers[free_indices[free_idx]]] = free_positions[rank_idx]

    return assigned


class MonteCarloChampionshipForecaster:
    """Simulates remaining season rounds to produce WDC/WCC title probabilities."""

    def __init__(self, analytics: ChampionshipAnalytics) -> None:
        self.analytics = analytics

    def _build_strictly_prior_analytics(self, season: int, as_of_round: int) -> ChampionshipAnalytics:
        """Create a cutoff-isolated ChampionshipAnalytics view containing ONLY rounds <= as_of_round."""
        rr = self.analytics.df_results
        sp = self.analytics.df_sprints
        ds = self.analytics.df_d_stand
        cs = self.analytics.df_c_stand

        rr_cut = rr[(rr["season"] == season) & (rr["round"] <= as_of_round)].copy() if not rr.empty else rr
        sp_cut = sp[(sp["season"] == season) & (sp["round"] <= as_of_round)].copy() if (not sp.empty and "season" in sp.columns) else sp
        ds_cut = ds[(ds["season"] == season) & (ds["round"] <= as_of_round)].copy() if not ds.empty else ds
        cs_cut = cs[(cs["season"] == season) & (cs["round"] <= as_of_round)].copy() if not cs.empty else cs

        return ChampionshipAnalytics(
            df_race_results=rr_cut,
            df_sprints=sp_cut,
            df_driver_standings=ds_cut,
            df_constructor_standings=cs_cut,
        )

    def forecast(
        self,
        season: int,
        as_of_round: int,
        total_rounds: int,
        n_simulations: int = 500,
        random_seed: int = 42,
        sprint_rounds: Optional[Sequence[int]] = None,
        round_predictions: Optional[Dict[int, MonteCarloResult]] = None,
        round_event_features: Optional[Dict[int, pd.DataFrame]] = None,
        driver_constructors: Optional[Dict[str, str]] = None,
        driver_strengths: Optional[Dict[str, float]] = None,
        what_if_scenarios: Optional[Sequence[WhatIfScenario]] = None,
        mc_laps_per_round: int = 50,
        fallback_dnf_prob: float = 0.08,
    ) -> ChampionshipForecastResult:
        """Forecast WDC and WCC outcomes across rounds (as_of_round + 1 .. total_rounds)."""
        if n_simulations < 1:
            raise ValueError(f"n_simulations must be >= 1, got {n_simulations}")
        if as_of_round < 0 or total_rounds < as_of_round:
            raise ValueError(f"Invalid round coordinates: as_of_round={as_of_round}, total_rounds={total_rounds}")

        rng = np.random.default_rng(random_seed)
        prior_analytics = self._build_strictly_prior_analytics(season, as_of_round)
        limitations: List[str] = []

        # Baseline standings strictly <= as_of_round
        if as_of_round > 0:
            d_stand = prior_analytics.get_driver_standings_as_of(season, as_of_round)
            c_stand = prior_analytics.get_constructor_standings_as_of(season, as_of_round)
            elim_d = prior_analytics.compute_elimination_status(season, as_of_round, total_rounds)
            elim_c = prior_analytics.compute_constructor_elimination_status(season, as_of_round, total_rounds)
        else:
            d_stand = pd.DataFrame(columns=["driver_id", "points", "position", "wins"])
            c_stand = pd.DataFrame(columns=["constructor_id", "points", "position", "wins"])
            elim_d = MathematicalEliminationReport(season, 0, total_rounds, total_rounds, 0, 0.0, "", 0.0, 0, 0, [], [], [], pd.DataFrame(), "driver")
            elim_c = MathematicalEliminationReport(season, 0, total_rounds, total_rounds, 0, 0.0, "", 0.0, 0, 0, [], [], [], pd.DataFrame(), "constructor")

        # Driver -> constructor mapping from prior race results + explicit overrides
        drv_to_con: Dict[str, str] = {}
        rr_prior = prior_analytics.df_results
        if not rr_prior.empty and {"driver_id", "constructor_id"}.issubset(rr_prior.columns):
            for _, row in rr_prior.sort_values("round").iterrows():
                drv_to_con[str(row["driver_id"])] = str(row["constructor_id"])
        if driver_constructors:
            drv_to_con.update({str(k): str(v) for k, v in driver_constructors.items()})

        all_drivers = sorted(set(d_stand["driver_id"].astype(str).tolist()) | set(drv_to_con.keys()))
        if round_predictions:
            for mc_res in round_predictions.values():
                for d in mc_res.drivers:
                    if d not in all_drivers:
                        all_drivers.append(d)
                    if d not in drv_to_con and d in mc_res.constructors:
                        drv_to_con[d] = mc_res.constructors[d]
            all_drivers = sorted(set(all_drivers))

        all_constructors = sorted(set(c_stand["constructor_id"].astype(str).tolist()) | set(drv_to_con.values()))
        if not all_drivers or not all_constructors:
            raise ValueError(f"No drivers or constructors found for season={season} as_of_round={as_of_round}.")

        base_d_pts = {d: 0.0 for d in all_drivers}
        for _, r in d_stand.iterrows():
            base_d_pts[str(r["driver_id"])] = float(r["points"])

        base_c_pts = {c: 0.0 for c in all_constructors}
        for _, r in c_stand.iterrows():
            base_c_pts[str(r["constructor_id"])] = float(r["points"])

        # Precompute completed finish position counts (<= as_of_round) for FIA countback
        base_d_counts: Dict[str, np.ndarray] = {d: np.zeros(25, dtype=int) for d in all_drivers}
        base_c_counts: Dict[str, np.ndarray] = {c: np.zeros(25, dtype=int) for c in all_constructors}
        if not rr_prior.empty:
            valid_rr = rr_prior[rr_prior["finish_position"].notna()]
            for _, row in valid_rr.iterrows():
                pos = int(row["finish_position"])
                if 1 <= pos <= 25:
                    d_id = str(row["driver_id"])
                    c_id = str(row.get("constructor_id", drv_to_con.get(d_id, "")))
                    if d_id in base_d_counts:
                        base_d_counts[d_id][pos - 1] += 1
                    if c_id in base_c_counts:
                        base_c_counts[c_id][pos - 1] += 1

        remaining_rounds = list(range(as_of_round + 1, total_rounds + 1))
        known_sprints = list(sprint_rounds) if sprint_rounds is not None else F1ScoringRules.get_known_sprint_rounds(season)
        remaining_sprints = [r for r in remaining_rounds if r in known_sprints]

        # Resolve per-round MonteCarloResult (running MonteCarloSimulationEngine if event_features provided)
        resolved_round_mc: Dict[int, MonteCarloResult] = dict(round_predictions or {})
        if round_event_features:
            engine = MonteCarloSimulationEngine(utility_scaling_factor=0.05, n_jobs=1)
            for r_num, ev_feats in round_event_features.items():
                if r_num in remaining_rounds and r_num not in resolved_round_mc and not ev_feats.empty:
                    c_id = str(ev_feats["circuit_id"].iloc[0]) if "circuit_id" in ev_feats.columns else "albert_park"
                    resolved_round_mc[r_num] = engine.run_simulations(
                        event_features=ev_feats,
                        n_simulations=min(100, max(20, n_simulations)),
                        total_laps=mc_laps_per_round,
                        circuit_id=c_id,
                        random_seed=int(random_seed + r_num),
                    )

        fallback_rounds = [r for r in remaining_rounds if r not in resolved_round_mc]
        if fallback_rounds:
            limitations.append(
                f"Rounds {fallback_rounds} had no pre-computed MonteCarloResult or event features; "
                f"simulated via Plackett-Luce Gumbel-Max from cumulative season points with "
                f"fallback_dnf_prob={fallback_dnf_prob:.2f} and {n_simulations} Monte Carlo draws "
                "(see mcse_title for finite-sample uncertainty)."
            )

        # Build fallback driver utilities from explicit strengths or current championship points
        if driver_strengths:
            fallback_utils = np.array([float(driver_strengths.get(d, 0.0)) for d in all_drivers], dtype=float)
        else:
            max_pts = max(base_d_pts.values()) if base_d_pts else 1.0
            scale = max(1.0, max_pts / 3.0)
            fallback_utils = np.array([base_d_pts[d] / scale for d in all_drivers], dtype=float)

        scenario_map: Dict[int, WhatIfScenario] = {sc.round_num: sc for sc in (what_if_scenarios or [])}

        gp_pts_dist = F1ScoringRules.get_gp_points_distribution(season)
        sp_pts_dist = F1ScoringRules.get_sprint_points_distribution(season)
        has_fl = F1ScoringRules.has_fastest_lap_point(season)
        fl_top10 = F1ScoringRules.fastest_lap_requires_top_10(season)

        n_d = len(all_drivers)
        n_c = len(all_constructors)
        d_idx = {d: i for i, d in enumerate(all_drivers)}
        c_idx = {c: i for i, c in enumerate(all_constructors)}

        d_final_pts = np.zeros((n_simulations, n_d), dtype=float)
        c_final_pts = np.zeros((n_simulations, n_c), dtype=float)
        d_rank_counts = np.zeros((n_d, n_d), dtype=int)
        c_rank_counts = np.zeros((n_c, n_c), dtype=int)

        for sim_i in range(n_simulations):
            sim_d_pts = dict(base_d_pts)
            sim_c_pts = dict(base_c_pts)
            sim_d_cnt = {d: base_d_counts[d].copy() for d in all_drivers}
            sim_c_cnt = {c: base_c_counts[c].copy() for c in all_constructors}

            for r_num in remaining_rounds:
                sc = scenario_map.get(r_num)

                # Sprint session if applicable
                if r_num in remaining_sprints:
                    sp_locks = sc.sprint_overrides if sc else None
                    if r_num in resolved_round_mc:
                        sp_order = _sample_permutation_from_mc_result(resolved_round_mc[r_num], all_drivers, rng, locked_positions=sp_locks)
                    else:
                        sp_order = _sample_gumbel_permutation(all_drivers, fallback_utils, rng, locked_positions=sp_locks)
                    for drv, pos in sp_order.items():
                        if 1 <= pos <= len(sp_pts_dist):
                            pts = float(sp_pts_dist[pos - 1])
                            sim_d_pts[drv] += pts
                            con = drv_to_con.get(drv)
                            if con in sim_c_pts:
                                sim_c_pts[con] += pts

                # Grand Prix session
                gp_locks = sc.driver_overrides if sc else None
                dnf_drivers: set[str] = set()
                if r_num in resolved_round_mc:
                    gp_order = _sample_permutation_from_mc_result(resolved_round_mc[r_num], all_drivers, rng, locked_positions=gp_locks)
                else:
                    # Sample fallback race DNF tail risk for unlocked drivers
                    effective_utils = fallback_utils.copy()
                    if fallback_dnf_prob > 0.0:
                        locked_set = set(gp_locks.keys()) if gp_locks else set()
                        for idx_d, drv_name in enumerate(all_drivers):
                            if drv_name not in locked_set and rng.uniform(0.0, 1.0) < fallback_dnf_prob:
                                dnf_drivers.add(drv_name)
                                effective_utils[idx_d] -= 20.0
                    gp_order = _sample_gumbel_permutation(all_drivers, effective_utils, rng, locked_positions=gp_locks)

                for drv, pos in gp_order.items():
                    if 1 <= pos <= 25:
                        sim_d_cnt[drv][pos - 1] += 1
                    con = drv_to_con.get(drv)
                    if con in sim_c_cnt and 1 <= pos <= 25:
                        sim_c_cnt[con][pos - 1] += 1
                    if drv not in dnf_drivers and 1 <= pos <= len(gp_pts_dist):
                        pts = float(gp_pts_dist[pos - 1])
                        sim_d_pts[drv] += pts
                        if con in sim_c_pts:
                            sim_c_pts[con] += pts

                if has_fl:
                    fl_drv = sc.fastest_lap_driver if (sc and sc.fastest_lap_driver in gp_order) else None
                    if fl_drv is None:
                        eligible = [d for d, p in gp_order.items() if (not fl_top10 or p <= 10)]
                        if eligible:
                            fl_drv = str(rng.choice(eligible))
                    if fl_drv is not None:
                        fl_pos = gp_order.get(fl_drv, 99)
                        if not fl_top10 or fl_pos <= 10:
                            sim_d_pts[fl_drv] += 1.0
                            con = drv_to_con.get(fl_drv)
                            if con in sim_c_pts:
                                sim_c_pts[con] += 1.0

            # Rank drivers & constructors with full FIA countback tiebreakers
            d_ranked = sorted(
                all_drivers,
                key=lambda d: (-sim_d_pts[d], tuple(-int(c) for c in sim_d_cnt[d]), d),
            )
            for rank0, drv in enumerate(d_ranked):
                i = d_idx[drv]
                d_final_pts[sim_i, i] = sim_d_pts[drv]
                d_rank_counts[i, rank0] += 1

            c_ranked = sorted(
                all_constructors,
                key=lambda c: (-sim_c_pts[c], tuple(-int(cnt) for cnt in sim_c_cnt[c]), c),
            )
            for rank0, con in enumerate(c_ranked):
                j = c_idx[con]
                c_final_pts[sim_i, j] = sim_c_pts[con]
                c_rank_counts[j, rank0] += 1

        d_rank_matrix = d_rank_counts / float(n_simulations)
        c_rank_matrix = c_rank_counts / float(n_simulations)

        elim_d_set = set(elim_d.eliminated_drivers)
        elim_c_set = set(elim_c.eliminated_drivers)

        d_rows = []
        for i, drv in enumerate(all_drivers):
            pts_arr = d_final_pts[:, i]
            p_title = float(d_rank_matrix[i, 0])
            p_top3 = float(d_rank_matrix[i, : min(3, n_d)].sum())
            exp_rank = float(np.sum(d_rank_matrix[i, :] * np.arange(1, n_d + 1)))
            mcse_title = math.sqrt(max(0.0, p_title * (1.0 - p_title)) / float(n_simulations))
            d_rows.append({
                "driver_id": drv,
                "constructor_id": drv_to_con.get(drv, "unknown"),
                "current_points": base_d_pts[drv],
                "max_possible_points": base_d_pts[drv] + elim_d.max_remaining_points,
                "is_mathematically_eliminated": drv in elim_d_set,
                "p_title": round(p_title, 6),
                "p_top3": round(p_top3, 6),
                "expected_final_points": round(float(np.mean(pts_arr)), 2),
                "points_p05": round(float(np.percentile(pts_arr, 5)), 2),
                "points_p95": round(float(np.percentile(pts_arr, 95)), 2),
                "points_std": round(float(np.std(pts_arr)), 2),
                "expected_final_rank": round(exp_rank, 2),
                "mcse_title": round(mcse_title, 6),
            })

        c_rows = []
        for j, con in enumerate(all_constructors):
            pts_arr = c_final_pts[:, j]
            p_title = float(c_rank_matrix[j, 0])
            p_top3 = float(c_rank_matrix[j, : min(3, n_c)].sum())
            exp_rank = float(np.sum(c_rank_matrix[j, :] * np.arange(1, n_c + 1)))
            mcse_title = math.sqrt(max(0.0, p_title * (1.0 - p_title)) / float(n_simulations))
            c_rows.append({
                "constructor_id": con,
                "current_points": base_c_pts[con],
                "max_possible_points": base_c_pts[con] + elim_c.max_remaining_points,
                "is_mathematically_eliminated": con in elim_c_set,
                "p_title": round(p_title, 6),
                "p_top3": round(p_top3, 6),
                "expected_final_points": round(float(np.mean(pts_arr)), 2),
                "points_p05": round(float(np.percentile(pts_arr, 5)), 2),
                "points_p95": round(float(np.percentile(pts_arr, 95)), 2),
                "points_std": round(float(np.std(pts_arr)), 2),
                "expected_final_rank": round(exp_rank, 2),
                "mcse_title": round(mcse_title, 6),
            })

        d_df = pd.DataFrame(d_rows).sort_values(
            by=["p_title", "expected_final_points"], ascending=[False, False]
        ).reset_index(drop=True)
        c_df = pd.DataFrame(c_rows).sort_values(
            by=["p_title", "expected_final_points"], ascending=[False, False]
        ).reset_index(drop=True)

        return ChampionshipForecastResult(
            season=season,
            as_of_round=as_of_round,
            total_rounds=total_rounds,
            remaining_rounds=remaining_rounds,
            remaining_sprint_rounds=remaining_sprints,
            n_simulations=n_simulations,
            random_seed=random_seed,
            driver_forecast=d_df,
            constructor_forecast=c_df,
            driver_rank_matrix=d_rank_matrix,
            constructor_rank_matrix=c_rank_matrix,
            driver_ids=all_drivers,
            constructor_ids=all_constructors,
            elimination_report_drivers=elim_d,
            elimination_report_constructors=elim_c,
            limitations=limitations,
        )
