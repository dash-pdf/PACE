"""PACE: Generalized Production Reporting Engine (Stage 6.3).

Generates race-agnostic, cutoff-isolated Markdown briefings and structured JSON
prediction artifacts for any supported Grand Prix, horizon (H1/H2/H3), and
Monte Carlo ensemble configuration.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from src.data.canonical_registry import get_canonical_registry
from src.data.championship_analytics import F1ScoringRules
from src.data.event_availability import EventDataAvailability, EventSupportStatus
from src.evaluation.explainability import PredictionExplainer
from src.features.cutoff import IsolationMode, PredictionCutoff
from src.simulation.monte_carlo import MonteCarloResult
from src.simulation.realism import SimulationRealismAuditor


def slugify_event_name(name: str) -> str:
    """Convert an event or circuit name into a deterministic lowercase filesystem slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "unknown_event"


def _resolve_event_metadata(
    cutoff: PredictionCutoff,
    availability: EventDataAvailability,
    event_name: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve human-readable event name and slug from canonical registry or circuit_id."""
    if event_name and event_name.strip():
        resolved_name = event_name.strip()
        return resolved_name, slugify_event_name(resolved_name)

    registry = get_canonical_registry()
    ev_res = registry.resolve_event(season=cutoff.season, round_num=cutoff.round_num, strict=False)
    if ev_res.is_resolved and ev_res.entity is not None:
        official = (
            getattr(ev_res.entity, "official_name", None)
            or getattr(ev_res.entity, "event_name", None)
            or getattr(ev_res.entity, "gp_name", None)
        )
        if official:
            return str(official), slugify_event_name(str(official))

    fallback = availability.circuit_id.replace("_", " ").title()
    return f"{fallback} Grand Prix", slugify_event_name(availability.circuit_id)


def _derive_limitations(
    cutoff: PredictionCutoff,
    availability: EventDataAvailability,
    extra_limitations: Optional[List[str]] = None,
) -> List[str]:
    """Collect honest availability, isolation, and missing-data disclosures."""
    disclosures: List[str] = []

    if cutoff.isolation_mode == IsolationMode.EVENT_TIME_ONLY:
        disclosures.append(
            "EVENT_TIME_ONLY isolation: Historical replay uses event-chronological filtering; "
            "no verified historical publication-time snapshot was supplied."
        )

    if availability.status != EventSupportStatus.FULLY_SUPPORTED:
        disclosures.append(
            f"Event support status is {availability.status.value}: "
            f"{availability.notes or 'reduced historical or session coverage.'}"
        )

    if availability.missing_optional_features:
        disclosures.append(
            "Missing optional features: " + ", ".join(availability.missing_optional_features)
        )

    for reason in availability.blocking_reasons:
        disclosures.append(f"Blocking/coverage warning: {reason}")

    if not availability.has_tum_geometry or not availability.tum_layout_compatible:
        disclosures.append(
            "TUM circuit geometry unavailable or layout-incompatible for this era; "
            "fallback circuit characteristics used."
        )

    if extra_limitations:
        for item in extra_limitations:
            if item and item not in disclosures:
                disclosures.append(item)

    return disclosures


def _build_driver_explanations(
    df_mc: pd.DataFrame,
    event_features: Optional[pd.DataFrame],
    explanations: Optional[List[Dict[str, Any]]],
    model_name: str,
) -> Dict[str, Dict[str, Any]]:
    """Map driver_id -> local additive explanation dictionary."""
    if explanations is not None:
        return {str(exp["driver_id"]): exp for exp in explanations if "driver_id" in exp}

    if event_features is None or event_features.empty:
        return {}

    feature_cols = [c for c in event_features.columns if c not in {"driver_id", "constructor_id"}]
    explainer = PredictionExplainer(feature_names=feature_cols)
    feat_indexed = event_features.set_index("driver_id")

    mapped: Dict[str, Dict[str, Any]] = {}
    for _, row in df_mc.iterrows():
        driver_id = str(row["driver_id"])
        if driver_id not in feat_indexed.index:
            continue
        driver_row = feat_indexed.loc[driver_id]
        if isinstance(driver_row, pd.DataFrame):
            driver_row = driver_row.iloc[0]
        mapped[driver_id] = explainer.explain_driver_prediction(
            driver_id=driver_id,
            driver_features=driver_row,
            predicted_rank=int(row["predicted_rank"]),
            grid_position=float(row.get("grid_position", driver_row.get("grid_position", 0.0))),
            model_name=model_name,
        )
    return mapped


class PredictionReportGenerator:
    """Produces structured JSON and Markdown briefing reports from Monte Carlo predictions."""

    SCHEMA_VERSION = "1.0.0"

    def __init__(self, output_dir: Path | str = Path("reports")) -> None:
        self.output_dir = Path(output_dir)

    def build_report_paths(
        self,
        season: int,
        round_num: int,
        event_slug: str,
        horizon: str,
    ) -> Tuple[Path, Path]:
        """Return canonical (markdown_path, json_path) for a given race and horizon."""
        season_dir = self.output_dir / str(int(season))
        prefix = f"round_{int(round_num):02d}_{event_slug}_{horizon.upper()}"
        return season_dir / f"{prefix}_briefing.md", season_dir / f"{prefix}_prediction.json"

    def build_payload(
        self,
        mc_result: MonteCarloResult,
        cutoff: PredictionCutoff,
        availability: EventDataAvailability,
        event_name: Optional[str] = None,
        random_seed: int = 42,
        event_features: Optional[pd.DataFrame] = None,
        explanations: Optional[List[Dict[str, Any]]] = None,
        realism_audit: Optional[Dict[str, Any]] = None,
        math_check: Optional[Dict[str, Any]] = None,
        limitations: Optional[List[str]] = None,
        model_name: str = "MonteCarlo+Ranker",
    ) -> Dict[str, Any]:
        """Build a strictly outcome-free, JSON-serializable prediction payload."""
        resolved_name, event_slug = _resolve_event_metadata(cutoff, availability, event_name)
        gp_pts = F1ScoringRules.get_gp_points_distribution(cutoff.season)
        scoring_rule_id = f"top_{len(gp_pts)}_win_{int(gp_pts[0])}pts"
        df_mc = mc_result.to_dataframe()
        driver_explanations = _build_driver_explanations(df_mc, event_features, explanations, model_name)

        computed_math = math_check if math_check is not None else mc_result.verify_mathematical_consistency()
        computed_realism = (
            realism_audit
            if realism_audit is not None
            else SimulationRealismAuditor.audit_event_frequencies(mc_result)
        )
        disclosures = _derive_limitations(cutoff, availability, limitations)

        predictions: List[Dict[str, Any]] = []
        for _, row in df_mc.iterrows():
            driver_id = str(row["driver_id"])
            pmf = [round(float(p), 6) for p in mc_result.get_driver_position_distribution(driver_id)]
            mcse_vals = mc_result.mcse.get(driver_id, {})

            predictions.append({
                "predicted_rank": int(row["predicted_rank"]),
                "driver_id": driver_id,
                "constructor_id": str(row["constructor_id"]),
                "grid_position": int(row["grid_position"]),
                "expected_position": float(row["expected_position"]),
                "expected_classified_position": float(row["expected_classified"]),
                "most_likely_position": int(row["most_likely_position"]),
                "median_position": float(row["median_position"]),
                "p_win": float(row["p_win"]),
                "p_podium": float(row["p_podium"]),
                "p_top5": float(row["p_top5"]),
                "p_points": float(row["p_points"]),
                "p_dnf_mech": float(row["p_dnf_mech"]),
                "p_dnf_inc": float(row["p_dnf_inc"]),
                "p_dnf_total": float(row["p_dnf_total"]),
                "p_classified": float(row["p_classified"]),
                "p_unclassified": round(float(mc_result.p_unclassified.get(driver_id, 0.0)), 4),
                "uncertainty": {
                    "p05": float(row["p05"]),
                    "p10": float(row["p10"]),
                    "p25": float(mc_result.percentiles[driver_id]["P25"]),
                    "p75": float(mc_result.percentiles[driver_id]["P75"]),
                    "p90": float(row["p90"]),
                    "p95": float(row["p95"]),
                    "iqr": float(row["iqr"]),
                    "std_dev": float(row["std_dev"]),
                    "entropy": float(row["entropy"]),
                    "mcse_win": float(mcse_vals.get("win", 0.0)),
                    "mcse_podium": float(mcse_vals.get("podium", 0.0)),
                    "mcse_points": float(mcse_vals.get("points", 0.0)),
                    "mcse_dnf": float(mcse_vals.get("dnf", 0.0)),
                },
                "position_distribution": pmf,
                "explanation": driver_explanations.get(driver_id),
            })

        return {
            "schema_version": self.SCHEMA_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "event": {
                "season": int(cutoff.season),
                "round_num": int(cutoff.round_num),
                "event_name": resolved_name,
                "event_slug": event_slug,
                "canonical_event_id": cutoff.canonical_event_id,
                "circuit_id": availability.circuit_id,
                "layout_id": availability.layout_id,
                "is_sprint_weekend": bool(cutoff.is_sprint_weekend),
                "scoring_rule_id": scoring_rule_id,
            },
            "cutoff": {
                "horizon": cutoff.horizon,
                "cutoff_timestamp_utc": cutoff.cutoff_timestamp_utc,
                "isolation_mode": cutoff.isolation_mode.value,
                "allowed_target_sessions": list(cutoff.allowed_target_sessions),
                "forbidden_target_sessions": list(cutoff.forbidden_target_sessions),
                "session_sequence": list(cutoff.session_sequence),
                "include_prior_sprint": bool(cutoff.include_prior_sprint),
            },
            "data_coverage": {
                "status": availability.status.value,
                "prior_events_count": int(availability.prior_events_count),
                "has_target_qualifying": bool(availability.has_target_qualifying),
                "has_target_practice": bool(availability.has_target_practice),
                "has_prior_laps": bool(availability.has_prior_laps),
                "has_tum_geometry": bool(availability.has_tum_geometry),
                "tum_layout_compatible": bool(availability.tum_layout_compatible),
                "missing_optional_features": list(availability.missing_optional_features),
                "blocking_reasons": list(availability.blocking_reasons),
                "notes": availability.notes,
            },
            "simulation": {
                "n_simulations": int(mc_result.n_simulations),
                "random_seed": int(random_seed),
                "n_grid": int(mc_result.n_grid),
                "model_name": model_name,
                "math_consistency": computed_math,
                "event_frequencies": {k: float(v) for k, v in mc_result.event_frequencies.items()},
                "realism_audit": computed_realism,
            },
            "predictions": predictions,
            "limitations": disclosures,
        }

    def render_markdown(self, payload: Dict[str, Any]) -> str:
        """Render a human-readable Markdown race briefing from a structured payload."""
        ev = payload["event"]
        co = payload["cutoff"]
        cov = payload["data_coverage"]
        sim = payload["simulation"]
        preds = payload["predictions"]
        lims = payload["limitations"]

        lines: List[str] = [
            f"# PACE Race Prediction Briefing — {ev['season']} Round {ev['round_num']:02d}: {ev['event_name']} ({co['horizon']})",
            "",
            "## 1. Cutoff & Provenance Metadata",
            f"- **Canonical Event ID:** `{ev['canonical_event_id']}`",
            f"- **Circuit / Layout:** `{ev['circuit_id']}` / `{ev['layout_id'] or 'N/A'}`",
            f"- **Prediction Horizon:** `{co['horizon']}` (Sprint Weekend: `{ev['is_sprint_weekend']}`)",
            f"- **Cutoff Timestamp (UTC):** `{co['cutoff_timestamp_utc'] or 'N/A (event-order fallback)'}`",
            f"- **Isolation Mode:** `{co['isolation_mode']}`",
            f"- **Allowed Target Sessions:** `{', '.join(co['allowed_target_sessions']) or 'None'}`",
            f"- **Forbidden Target Sessions:** `{', '.join(co['forbidden_target_sessions'])}`",
            f"- **Scoring Rule:** `{ev['scoring_rule_id']}`",
            f"- **Simulation Config:** `{sim['n_simulations']}` Monte Carlo runs (`seed={sim['random_seed']}`, `n_grid={sim['n_grid']}`)",
            "",
            "## 2. Data Coverage & Availability Limitations",
            f"- **Support Status:** `{cov['status']}` (Prior Events: `{cov['prior_events_count']}`)",
            f"- **Target Qualifying:** `{cov['has_target_qualifying']}` | **Target Practice:** `{cov['has_target_practice']}` | **Prior Laps:** `{cov['has_prior_laps']}`",
            f"- **TUM Geometry:** `{cov['has_tum_geometry']}` (Layout Compatible: `{cov['tum_layout_compatible']}`)",
        ]

        if lims:
            lines.append("- **Disclosed Limitations:**")
            for item in lims:
                lines.append(f"  - {item}")
        else:
            lines.append("- **Disclosed Limitations:** None.")

        lines.extend([
            "",
            "## 3. Predicted Finishing Order & Probabilities",
            "| Pos | Driver | Constructor | Grid | Exp Pos | Mode | P05–P95 | Win % | Podium % | Top 5 % | Points % | DNF % (Mech / Inc) | Std | Entropy |",
            "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])

        for p in preds:
            u = p["uncertainty"]
            lines.append(
                f"| P{p['predicted_rank']} | `{p['driver_id']}` | `{p['constructor_id']}` | "
                f"P{p['grid_position']} | {p['expected_position']:.2f} | P{p['most_likely_position']} | "
                f"P{int(round(u['p05']))}–P{int(round(u['p95']))} | "
                f"{p['p_win'] * 100:.1f}% | {p['p_podium'] * 100:.1f}% | "
                f"{p['p_top5'] * 100:.1f}% | {p['p_points'] * 100:.1f}% | "
                f"{p['p_dnf_total'] * 100:.1f}% ({p['p_dnf_mech'] * 100:.1f}% / {p['p_dnf_inc'] * 100:.1f}%) | "
                f"{u['std_dev']:.2f} | {u['entropy']:.2f} |"
            )

        lines.extend([
            "",
            "## 4. Driver Performance Explanations (Local Additive Attributions)",
        ])
        explained_count = 0
        for p in preds:
            exp = p.get("explanation")
            if not exp or not exp.get("attributions"):
                continue
            explained_count += 1
            narratives = "; ".join(
                f"**{a['factor']}** ({a['impact']}): {a['narrative']}"
                for a in exp["attributions"]
            )
            lines.append(f"- **P{p['predicted_rank']} `{p['driver_id']}`**: {narratives}")

        if explained_count == 0:
            lines.append("- No feature-level attributions available for this run.")

        math_ok = sim["math_consistency"].get("is_valid", False)
        realism_ok = sim["realism_audit"].get("all_frequencies_plausible", False)
        lines.extend([
            "",
            "## 5. Mathematical Consistency & Macro Realism",
            f"- **Doubly Stochastic & Partition Valid:** `{math_ok}`",
            f"- **Macro Event Frequencies Plausible:** `{realism_ok}`",
            f"- **Event Frequencies:** `{json.dumps(sim['event_frequencies'])}`",
            "",
        ])

        return "\n".join(lines)

    def export(
        self,
        mc_result: MonteCarloResult,
        cutoff: PredictionCutoff,
        availability: EventDataAvailability,
        event_name: Optional[str] = None,
        random_seed: int = 42,
        event_features: Optional[pd.DataFrame] = None,
        explanations: Optional[List[Dict[str, Any]]] = None,
        realism_audit: Optional[Dict[str, Any]] = None,
        math_check: Optional[Dict[str, Any]] = None,
        limitations: Optional[List[str]] = None,
        model_name: str = "MonteCarlo+Ranker",
    ) -> Dict[str, Any]:
        """Generate and write both Markdown briefing and JSON prediction artifacts."""
        payload = self.build_payload(
            mc_result=mc_result,
            cutoff=cutoff,
            availability=availability,
            event_name=event_name,
            random_seed=random_seed,
            event_features=event_features,
            explanations=explanations,
            realism_audit=realism_audit,
            math_check=math_check,
            limitations=limitations,
            model_name=model_name,
        )

        ev = payload["event"]
        md_path, json_path = self.build_report_paths(
            season=ev["season"],
            round_num=ev["round_num"],
            event_slug=ev["event_slug"],
            horizon=payload["cutoff"]["horizon"],
        )
        md_path.parent.mkdir(parents=True, exist_ok=True)

        md_content = self.render_markdown(payload)
        md_path.write_text(md_content, encoding="utf-8")
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        return {
            "markdown_path": str(md_path),
            "json_path": str(json_path),
            "payload": payload,
        }
