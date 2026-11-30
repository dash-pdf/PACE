"""PACE: Event Data Availability & Support Classifier.

Audits data coverage for any requested (season, round, horizon) prior to
prediction, distinguishing fully supported events from partial, legacy, or
unsupported events without fabricating missing telemetry or geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional
import pandas as pd

from src.data.canonical_registry import (
    get_canonical_registry,
    resolve_circuit_layout,
)
from src.data.storage import DEFAULT_BASE_DIR, get_tum_path


class EventSupportStatus(str, Enum):
    """Explicit classification of data readiness for a target Grand Prix."""
    FULLY_SUPPORTED = "FULLY_SUPPORTED"
    SUPPORTED_MISSING_OPTIONAL = "SUPPORTED_MISSING_OPTIONAL"
    LIMITED_HISTORICAL_COVERAGE = "LIMITED_HISTORICAL_COVERAGE"
    UNSUPPORTED_EVENT = "UNSUPPORTED_EVENT"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass
class EventDataAvailability:
    """Structured diagnostic report of available data for a target prediction."""
    season: int
    round_num: int
    circuit_id: str
    layout_id: Optional[str]
    horizon: str
    status: EventSupportStatus
    prior_events_count: int
    has_target_qualifying: bool
    has_target_practice: bool
    has_prior_laps: bool
    has_tum_geometry: bool
    tum_layout_compatible: bool
    missing_optional_features: List[str] = field(default_factory=list)
    blocking_reasons: List[str] = field(default_factory=list)
    notes: str = ""


class EventDataAuditor:
    """Evaluates source coverage and era/layout readiness for any Grand Prix."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = base_dir or DEFAULT_BASE_DIR
        self.registry = get_canonical_registry()

    def audit_event(
        self,
        season: int,
        round_num: int,
        horizon: str,
        circuit_id: str,
        race_results: pd.DataFrame,
        qualifying: pd.DataFrame,
        laps: pd.DataFrame,
        practice_laps: Optional[pd.DataFrame] = None,
        participant_count: int = 0,
        min_train_events: int = 5,
    ) -> EventDataAvailability:
        """Audit data coverage and classify event support without fabricating data."""
        missing_opt: List[str] = []
        blocking: List[str] = []

        if season < 1950 or round_num < 1:
            blocking.append(f"Invalid championship coordinates: season={season}, round={round_num}.")
            return EventDataAvailability(
                season=season,
                round_num=round_num,
                circuit_id=circuit_id,
                layout_id=None,
                horizon=horizon,
                status=EventSupportStatus.UNSUPPORTED_EVENT,
                prior_events_count=0,
                has_target_qualifying=False,
                has_target_practice=False,
                has_prior_laps=False,
                has_tum_geometry=False,
                tum_layout_compatible=False,
                missing_optional_features=missing_opt,
                blocking_reasons=blocking,
                notes="Event outside Formula 1 World Championship range (>= 1950).",
            )

        prior_rr = race_results[
            (race_results["season"] < season)
            | ((race_results["season"] == season) & (race_results["round"] < round_num))
        ] if not race_results.empty else pd.DataFrame()
        prior_events_cnt = int(len(prior_rr[["season", "round"]].drop_duplicates())) if not prior_rr.empty else 0

        if prior_events_cnt < min_train_events:
            blocking.append(f"Only {prior_events_cnt} prior events available (minimum required: {min_train_events}).")
        if participant_count == 0:
            blocking.append("No eligible participants could be discovered for target event.")

        prior_laps = laps[
            (laps["season"] < season)
            | ((laps["season"] == season) & (laps["round"] < round_num))
        ] if laps is not None and not laps.empty else pd.DataFrame()
        has_prior_laps = not prior_laps.empty

        has_target_qual = False
        if qualifying is not None and not qualifying.empty:
            has_target_qual = not qualifying[
                (qualifying["season"] == season) & (qualifying["round"] == round_num)
            ].empty

        has_target_prac = False
        if practice_laps is not None and not practice_laps.empty:
            has_target_prac = not practice_laps[
                (practice_laps["season"] == season) & (practice_laps["round"] == round_num)
            ].empty

        # Check circuit layout & TUM coverage
        layout = resolve_circuit_layout(circuit_id, season)
        layout_id = layout.layout_id if layout else f"{circuit_id}:{season}_unspecified"
        tum_geom_path = get_tum_path(f"{circuit_id}_track_geometry.parquet", base_dir=self.base_dir)
        has_tum_geom = tum_geom_path.exists()
        tum_compat = bool(layout.tum_compatible) if layout else has_tum_geom

        if not has_prior_laps:
            missing_opt.append("prior_lap_timing")
        if not has_tum_geom or not tum_compat:
            missing_opt.append("tum_compatible_geometry")
        if horizon in {"H2", "H3"} and not has_target_prac:
            missing_opt.append("target_practice_laps")
        if horizon == "H3" and not has_target_qual:
            missing_opt.append("target_qualifying_results")

        if blocking:
            status = EventSupportStatus.INSUFFICIENT_DATA
            note = "; ".join(blocking)
        elif season < 2011 or (horizon == "H3" and not has_target_qual):
            status = EventSupportStatus.LIMITED_HISTORICAL_COVERAGE
            note = f"Historical/partial telemetry coverage for {season} R{round_num:02d} ({horizon})."
        elif missing_opt:
            status = EventSupportStatus.SUPPORTED_MISSING_OPTIONAL
            note = f"Supported with missing optional data: {', '.join(missing_opt)}."
        else:
            status = EventSupportStatus.FULLY_SUPPORTED
            note = f"All required and optional datasets available for {season} R{round_num:02d} ({horizon})."

        return EventDataAvailability(
            season=season,
            round_num=round_num,
            circuit_id=circuit_id,
            layout_id=layout_id,
            horizon=horizon,
            status=status,
            prior_events_count=prior_events_cnt,
            has_target_qualifying=has_target_qual,
            has_target_practice=has_target_prac,
            has_prior_laps=has_prior_laps,
            has_tum_geometry=has_tum_geom,
            tum_layout_compatible=tum_compat,
            missing_optional_features=missing_opt,
            blocking_reasons=blocking,
            notes=note,
        )
