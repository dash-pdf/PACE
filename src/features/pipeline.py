"""PACE: Leak-Free Universal Feature Compilation Pipeline.

Assembles driver, constructor, circuit, telemetry, and session features
for any target Grand Prix at specified temporal horizons (H1, H2, H3)
with strict Event-Time Isolation, participant discovery hierarchy,
historical layout resolution, and X / y / metadata separation.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.data.canonical_registry import (
    get_canonical_registry,
    get_driver_substitutions,
    resolve_circuit_layout,
    resolve_constructor_for_season,
)
from src.data.event_availability import (
    EventDataAuditor,
    EventDataAvailability,
)
from src.features.cutoff import (
    PredictionCutoff,
    filter_prior_records,
    filter_target_practice_laps,
    filter_target_qualifying,
    resolve_prediction_cutoff,
)
from src.features.dpi import (
    Glicko2Engine,
    calculate_teammate_qualifying_deltas,
    calculate_teammate_race_deltas,
    calculate_rookie_learning_factor,
    calculate_pace_consistency_cv,
)
from src.features.cpi import (
    calculate_circuit_fuel_sensitivity,
    calculate_constructor_qualifying_pole_gap,
    calculate_constructor_reliability,
    calculate_constructor_rolling_trend,
)
from src.features.driver_circuit import (
    EmpiricalBayesCircuitAffinity,
    extract_circuit_topology_features,
)

logger = logging.getLogger("pace.features.pipeline")


FEATURE_COLUMNS: List[str] = [
    "dpi_rating",
    "dpi_uncertainty",
    "dpi_volatility",
    "driver_starts",
    "rookie_learning_factor",
    "driver_consistency_cv",
    "cpi_pole_gap_pct",
    "cpi_reliability",
    "cpi_development_trend",
    "circuit_affinity_mean",
    "circuit_affinity_se",
    "circuit_effective_starts",
    "circuit_length_km",
    "overtaking_difficulty",
    "tyre_stress_level",
    "downforce_level",
    "altitude_m",
    "fuel_sensitivity",
    "grid_position",
    "grid_x_overtaking",
    "deg_x_stress",
    "speed_x_length",
]

OUTCOME_COLUMNS: List[str] = [
    "finish_position",
    "is_classified",
    "is_dnf",
    "target_rank",
]


@dataclass
class FeatureBundle:
    """Strictly separated prediction features (X), optional outcomes (y), and metadata."""
    X: pd.DataFrame
    y: Optional[pd.DataFrame]
    metadata: pd.DataFrame
    cutoff: PredictionCutoff
    availability: EventDataAvailability


class FeaturePipeline:
    """End-to-End Leak-Free Feature Compiler for PACE."""

    def __init__(
        self,
        historical_race_results: pd.DataFrame,
        historical_qualifying: pd.DataFrame,
        historical_laps: pd.DataFrame,
        driver_circuit_appearances: pd.DataFrame,
        circuit_characteristics: pd.DataFrame,
        historical_practice_laps: Optional[pd.DataFrame] = None,
        sessions_df: Optional[pd.DataFrame] = None,
        events_df: Optional[pd.DataFrame] = None,
    ):
        self.race_results = historical_race_results.copy()
        self.qualifying = historical_qualifying.copy()
        self.laps = historical_laps.copy()
        self.appearances = driver_circuit_appearances.copy()
        self.circuit_chars = circuit_characteristics.copy()
        self.practice_laps = (
            historical_practice_laps.copy()
            if historical_practice_laps is not None
            else pd.DataFrame()
        )
        self.sessions_df = sessions_df.copy() if sessions_df is not None else pd.DataFrame()
        self.events_df = events_df.copy() if events_df is not None else pd.DataFrame()

        self.eb_affinity = EmpiricalBayesCircuitAffinity(kappa_0=5.0)
        self.registry = get_canonical_registry()
        self.auditor = EventDataAuditor()

    def _resolve_circuit_and_layout(self, season: int, round_num: int) -> Tuple[str, str, Optional[float]]:
        """Resolve canonical circuit_id and era-valid layout_id without reading race outcomes."""
        circuit_id = "unknown"

        ev_res = self.registry.resolve_event(season=season, round_num=round_num, strict=False)
        if ev_res.is_resolved and ev_res.entity is not None:
            circuit_id = ev_res.entity.circuit_id
        elif not self.events_df.empty:
            ev_sub = self.events_df[
                (self.events_df["season"] == season) & (self.events_df["round"] == round_num)
            ]
            if not ev_sub.empty:
                circuit_id = str(ev_sub["circuit_id"].iloc[0])

        if circuit_id == "unknown" and not self.appearances.empty:
            ev_app = self.appearances[
                (self.appearances["season"] == season) & (self.appearances["round"] == round_num)
            ]
            if not ev_app.empty:
                circuit_id = str(ev_app["circuit_id"].iloc[0])

        layout = resolve_circuit_layout(circuit_id, season)
        layout_id = layout.layout_id if layout else f"{circuit_id}:{season}_unspecified"
        layout_len_km = float(layout.lap_length_km) if layout else None
        return circuit_id, layout_id, layout_len_km

    def discover_participants(
        self,
        season: int,
        round_num: int,
        cutoff: PredictionCutoff,
        prior_races: pd.DataFrame,
        target_qual: pd.DataFrame,
        target_practice: pd.DataFrame,
        entry_list: Optional[List[Tuple[str, str]]] = None,
    ) -> Tuple[List[Tuple[str, str]], str, str]:
        """Discover (driver_id, constructor_id) using the 4-tier hierarchy without race_results.

        Returns:
            (participants_list, participant_source, participant_coverage_status)
        """
        # Tier 1: Explicit official event-specific entry list
        if entry_list:
            return list(entry_list), "OFFICIAL_ENTRY_LIST", "CONFIRMED"

        # Tier 2a: Target-event qualifying (H3)
        if cutoff.horizon == "H3" and not target_qual.empty:
            pairs = [
                (str(r["driver_id"]), str(r["constructor_id"]))
                for _, r in target_qual.iterrows()
                if pd.notna(r.get("driver_id"))
            ]
            if pairs:
                return pairs, "TARGET_QUALIFYING", "CONFIRMED"

        # Tier 2b: Target-event practice participation (H2 / H3 fallback)
        if cutoff.horizon in {"H2", "H3"} and not target_practice.empty and "driver_number" in target_practice.columns:
            nums = sorted(target_practice["driver_number"].dropna().astype(int).unique().tolist())
            pairs = []
            for num in nums:
                d_res = self.registry.resolve_driver(num, season=season, strict=False)
                if d_res.is_resolved and d_res.canonical_id:
                    d_id = d_res.canonical_id
                    # Find constructor from latest prior race in same season
                    d_prior = prior_races[(prior_races["season"] == season) & (prior_races["driver_id"] == d_id)]
                    if d_prior.empty:
                        d_prior = prior_races[prior_races["driver_id"] == d_id]
                    c_id = str(d_prior.sort_values(["season", "round"]).iloc[-1]["constructor_id"]) if not d_prior.empty else "unknown"
                    pairs.append((d_id, c_id))
            if pairs:
                return pairs, "TARGET_PRACTICE", "PRACTICE_OBSERVED"

        # Tier 3: Previous-round participants + documented substitutions (explicitly flagged fallback)
        if not prior_races.empty:
            same_season = prior_races[prior_races["season"] == season]
            ref_df = same_season if not same_season.empty else prior_races
            latest_s, latest_r = (
                ref_df[["season", "round"]]
                .drop_duplicates()
                .sort_values(["season", "round"])
                .iloc[-1]
            )
            prev_grid = ref_df[(ref_df["season"] == latest_s) & (ref_df["round"] == latest_r)]
            pair_map: Dict[str, str] = {
                str(r["driver_id"]): str(r["constructor_id"])
                for _, r in prev_grid.iterrows()
            }
            # Apply documented driver substitutions for target (season, round_num)
            for sub in get_driver_substitutions(season=season, round_num=round_num):
                if sub.original_driver_id in pair_map:
                    del pair_map[sub.original_driver_id]
                pair_map[sub.substitute_driver_id] = sub.constructor_id
            if pair_map:
                return list(pair_map.items()), "PRIOR_ROUND_PLUS_SUBSTITUTIONS", "FALLBACK_PRIOR_ROUND"

        # Tier 4: Unresolved
        return [], "NONE", "UNRESOLVED"

    def compile_event_bundle(
        self,
        season: int,
        round_num: int,
        horizon: str = "H3",
        affinity_hypothesis: str = "H1",
        cutoff: Optional[PredictionCutoff] = None,
        entry_list: Optional[List[Tuple[str, str]]] = None,
    ) -> FeatureBundle:
        """Compile strictly cutoff-isolated X and metadata (y=None) for a target event."""
        if cutoff is None:
            cutoff = resolve_prediction_cutoff(
                season=season,
                round_num=round_num,
                horizon=horizon,
                sessions_df=self.sessions_df,
            )

        circuit_id, layout_id, layout_len_km = self._resolve_circuit_and_layout(season, round_num)
        circuit_topo = extract_circuit_topology_features(self.circuit_chars, circuit_id)
        if layout_len_km is not None:
            circuit_topo["circuit_length_km"] = layout_len_km

        # Strictly prior historical datasets (Event-Time Isolation)
        prior_races = filter_prior_records(self.race_results, season, round_num)
        prior_qual = filter_prior_records(self.qualifying, season, round_num)
        prior_laps = filter_prior_records(self.laps, season, round_num)

        # Horizon-eligible target-weekend datasets
        target_qual = filter_target_qualifying(self.qualifying, cutoff)
        target_practice = filter_target_practice_laps(self.practice_laps, cutoff)

        participants, part_source, part_status = self.discover_participants(
            season=season,
            round_num=round_num,
            cutoff=cutoff,
            prior_races=prior_races,
            target_qual=target_qual,
            target_practice=target_practice,
            entry_list=entry_list,
        )

        availability = self.auditor.audit_event(
            season=season,
            round_num=round_num,
            horizon=cutoff.horizon,
            circuit_id=circuit_id,
            race_results=self.race_results,
            qualifying=self.qualifying,
            laps=self.laps,
            practice_laps=self.practice_laps,
            participant_count=len(participants),
        )

        if not participants:
            return FeatureBundle(
                X=pd.DataFrame(columns=FEATURE_COLUMNS),
                y=None,
                metadata=pd.DataFrame(),
                cutoff=cutoff,
                availability=availability,
            )

        # Fit Glicko-2 ratings chronologically on prior races/qualifying only
        glicko = self._build_glicko_ratings(prior_races, prior_qual)

        # Constructor metrics strictly prior to (season, round_num)
        constructor_rel = calculate_constructor_reliability(
            prior_races, target_season=season, target_round=round_num
        )
        pole_gaps = calculate_constructor_qualifying_pole_gap(prior_qual)
        constructor_trends = calculate_constructor_rolling_trend(
            pole_gaps, target_season=season, target_round=round_num
        )

        # Qualifying grid positions (ONLY in H3 from target qualifying; never from race_results)
        qual_pos_map = (
            dict(zip(target_qual["driver_id"], target_qual["qualifying_position"]))
            if not target_qual.empty
            else {}
        )

        # Practice pace signal (H2 / H3) if available
        practice_best_ms: Dict[int, float] = {}
        if not target_practice.empty and "lap_time_seconds" in target_practice.columns:
            valid_p = target_practice[target_practice["lap_time_seconds"].notna() & (target_practice["lap_time_seconds"] > 0)]
            if not valid_p.empty:
                practice_best_ms = (
                    valid_p.groupby("driver_number")["lap_time_seconds"].min() * 1000.0
                ).to_dict()

        x_rows = []
        meta_rows = []

        for d_id, raw_c_id in participants:
            era_c_id = resolve_constructor_for_season(raw_c_id, season) or raw_c_id

            rating = glicko.get_rating(d_id)
            starts = rating.starts
            f_learn = calculate_rookie_learning_factor(starts)

            # Fixed leak: pass strictly prior_laps rather than unfiltered self.laps
            cv_pace, _ = calculate_pace_consistency_cv(prior_laps, d_id)

            aff = self.eb_affinity.compute_affinity(
                appearances_df=self.appearances,
                driver_id=d_id,
                circuit_id=circuit_id,
                target_season=season,
                target_round=round_num,
                hypothesis=affinity_hypothesis,
            )

            c_rel = constructor_rel.get(era_c_id, constructor_rel.get(raw_c_id, 0.90))
            c_trend = constructor_trends.get(era_c_id, constructor_trends.get(raw_c_id, 0.0))

            if not pole_gaps.empty and "constructor_id" in pole_gaps.columns:
                team_prior_gaps = pole_gaps[pole_gaps["constructor_id"].isin([era_c_id, raw_c_id])].tail(3)
                c_pole_gap = float(team_prior_gaps["pole_gap_pct"].mean()) if not team_prior_gaps.empty else 0.03
            else:
                c_pole_gap = 0.03

            if cutoff.horizon == "H3" and d_id in qual_pos_map and pd.notna(qual_pos_map[d_id]) and float(qual_pos_map[d_id]) > 0:
                grid_pos = float(qual_pos_map[d_id])
            else:
                driver_prior_q = prior_qual[prior_qual["driver_id"] == d_id].tail(5)
                grid_pos = float(driver_prior_q["qualifying_position"].mean()) if not driver_prior_q.empty else 12.0

            fuel_sens = calculate_circuit_fuel_sensitivity(
                circuit_length_km=circuit_topo["circuit_length_km"],
                tyre_stress_level=circuit_topo["tyre_stress_level"],
                overtaking_difficulty=circuit_topo["overtaking_difficulty"],
            )

            grid_x_overtaking = grid_pos * circuit_topo["overtaking_difficulty"]
            tyre_deg_proxy = 0.05 * (1.0 - c_rel + 0.1)
            deg_x_stress = tyre_deg_proxy * circuit_topo["tyre_stress_level"]
            speed_x_length = (1.0 - c_pole_gap) * circuit_topo["circuit_length_km"]

            x_rows.append({
                "dpi_rating": rating.rating,
                "dpi_uncertainty": rating.rd,
                "dpi_volatility": rating.volatility,
                "driver_starts": starts,
                "rookie_learning_factor": f_learn,
                "driver_consistency_cv": cv_pace,
                "cpi_pole_gap_pct": c_pole_gap,
                "cpi_reliability": c_rel,
                "cpi_development_trend": c_trend,
                "circuit_affinity_mean": aff.shrinkage_mean,
                "circuit_affinity_se": aff.uncertainty,
                "circuit_effective_starts": aff.sample_size,
                "circuit_length_km": circuit_topo["circuit_length_km"],
                "overtaking_difficulty": circuit_topo["overtaking_difficulty"],
                "tyre_stress_level": circuit_topo["tyre_stress_level"],
                "downforce_level": circuit_topo["downforce_level"],
                "altitude_m": circuit_topo["altitude_m"],
                "fuel_sensitivity": fuel_sens,
                "grid_position": grid_pos,
                "grid_x_overtaking": grid_x_overtaking,
                "deg_x_stress": deg_x_stress,
                "speed_x_length": speed_x_length,
            })

            d_obj = self.registry.get_driver(d_id)
            p_lap_ms = practice_best_ms.get(d_obj.permanent_number, np.nan) if d_obj else np.nan
            meta_rows.append({
                "season": season,
                "round": round_num,
                "circuit_id": circuit_id,
                "layout_id": layout_id,
                "driver_id": d_id,
                "constructor_id": era_c_id,
                "horizon": cutoff.horizon,
                "cutoff_timestamp_utc": cutoff.cutoff_timestamp_utc,
                "isolation_mode": cutoff.isolation_mode.value,
                "participant_source": part_source,
                "participant_coverage_status": part_status,
                "practice_best_ms": p_lap_ms,
            })

        return FeatureBundle(
            X=pd.DataFrame(x_rows, columns=FEATURE_COLUMNS),
            y=None,
            metadata=pd.DataFrame(meta_rows),
            cutoff=cutoff,
            availability=availability,
        )

    def attach_target_outcomes(self, bundle: FeatureBundle) -> FeatureBundle:
        """Attach actual target-race outcomes to a FeatureBundle strictly for training/evaluation."""
        if bundle.metadata.empty:
            bundle.y = pd.DataFrame(columns=OUTCOME_COLUMNS)
            return bundle

        season = int(bundle.metadata["season"].iloc[0])
        round_num = int(bundle.metadata["round"].iloc[0])
        target_results = self.race_results[
            (self.race_results["season"] == season) & (self.race_results["round"] == round_num)
        ]
        res_map = {str(r["driver_id"]): r for _, r in target_results.iterrows()}

        y_rows = []
        for d_id in bundle.metadata["driver_id"]:
            race_row = res_map.get(str(d_id))
            if race_row is None:
                y_rows.append({
                    "finish_position": np.nan,
                    "is_classified": False,
                    "is_dnf": False,
                    "target_rank": np.nan,
                })
            else:
                fin_val = race_row.get("finish_position")
                finish_pos = float(fin_val) if (fin_val is not None and pd.notna(fin_val) and float(fin_val) > 0) else 20.0
                y_rows.append({
                    "finish_position": finish_pos,
                    "is_classified": bool(race_row.get("is_classified", False)),
                    "is_dnf": bool(race_row.get("is_dnf", False)),
                    "target_rank": finish_pos,
                })

        bundle.y = pd.DataFrame(y_rows, columns=OUTCOME_COLUMNS)
        return bundle

    def compile_features_for_event(
        self,
        season: int,
        round_num: int,
        horizon: str = "H3",
        affinity_hypothesis: str = "H1",
        include_outcomes: bool = False,
        cutoff: Optional[PredictionCutoff] = None,
        entry_list: Optional[List[Tuple[str, str]]] = None,
    ) -> pd.DataFrame:
        """Compile cutoff-isolated features for an event.

        Args:
            include_outcomes: If False (inference mode), returns only metadata + X
                with zero target outcome columns. If True (training/backtest mode),
                attaches outcomes post-construction via `attach_target_outcomes()`.
        """
        bundle = self.compile_event_bundle(
            season=season,
            round_num=round_num,
            horizon=horizon,
            affinity_hypothesis=affinity_hypothesis,
            cutoff=cutoff,
            entry_list=entry_list,
        )
        if bundle.X.empty:
            return pd.DataFrame()

        if include_outcomes:
            self.attach_target_outcomes(bundle)
            combined = pd.concat([bundle.metadata, bundle.X, bundle.y], axis=1)
            return combined[combined["target_rank"].notna()].reset_index(drop=True)

        return pd.concat([bundle.metadata, bundle.X], axis=1)

    def _build_glicko_ratings(
        self,
        prior_races: pd.DataFrame,
        prior_qual: pd.DataFrame,
    ) -> Glicko2Engine:
        """Run Glicko-2 engine chronologically across all prior races and qualifying sessions."""
        glicko = Glicko2Engine()
        if prior_races.empty:
            return glicko

        events = (
            prior_races[["season", "round"]]
            .drop_duplicates()
            .sort_values(["season", "round"])
            .values
        )

        for s, r in events:
            matches: List[Tuple[str, str, float]] = []

            sub_q = prior_qual[(prior_qual["season"] == s) & (prior_qual["round"] == r)]
            if not sub_q.empty:
                q_deltas = calculate_teammate_qualifying_deltas(sub_q)
                for _, row in q_deltas.iterrows():
                    matches.append((
                        row["driver_id"],
                        row["teammate_id"],
                        float(row["h2h_qual_win"]),
                    ))

            sub_r = prior_races[(prior_races["season"] == s) & (prior_races["round"] == r)]
            if not sub_r.empty:
                r_deltas = calculate_teammate_race_deltas(sub_r)
                for _, row in r_deltas.iterrows():
                    if not row.get("is_confounded", False):
                        matches.append((
                            row["driver_id"],
                            row["teammate_id"],
                            float(row["h2h_race_win"]),
                        ))

            if matches:
                glicko.update_period(matches)

        return glicko
