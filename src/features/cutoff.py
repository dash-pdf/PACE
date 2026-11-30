"""PACE: Temporal Cutoff & Two-Layer Isolation Engine.

Enforces strict Event-Time Isolation and honest Availability-Time reporting
across horizons H1 (Pre-Weekend), H2 (Post-FP2), and H3 (Post-Qualifying),
including Sprint-weekend session chronology.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
from typing import List, Optional, Tuple
import pandas as pd

from src.data.canonical_registry import get_canonical_registry
from src.data.unified_contracts import SessionType, parse_iso_utc

logger = logging.getLogger("pace.features.cutoff")


class IsolationMode(str, Enum):
    """Honest classification of historical replay isolation fidelity."""
    AS_KNOWN_AT_THE_TIME = "AS_KNOWN_AT_THE_TIME"
    EVENT_TIME_ONLY = "EVENT_TIME_ONLY"


ALL_TARGET_SESSIONS: Tuple[str, ...] = (
    SessionType.FP1.value,
    SessionType.FP2.value,
    SessionType.FP3.value,
    SessionType.SPRINT_QUALIFYING.value,
    SessionType.SPRINT.value,
    SessionType.QUALIFYING.value,
    SessionType.RACE.value,
)


@dataclass(frozen=True)
class PredictionCutoff:
    """Immutable specification of temporal eligibility for a single race prediction."""
    season: int
    round_num: int
    canonical_event_id: str
    horizon: str
    cutoff_timestamp_utc: Optional[str]
    isolation_mode: IsolationMode
    allowed_target_sessions: Tuple[str, ...]
    forbidden_target_sessions: Tuple[str, ...]
    is_sprint_weekend: bool = False
    session_sequence: Tuple[str, ...] = ()
    include_prior_sprint: bool = False

    def is_session_allowed(self, session_type: str) -> bool:
        """Check if a target-weekend session type is eligible under this cutoff."""
        st = SessionType.from_string(session_type).value
        return st in self.allowed_target_sessions


def resolve_prediction_cutoff(
    season: int,
    round_num: int,
    horizon: str = "H3",
    sessions_df: Optional[pd.DataFrame] = None,
    cutoff_timestamp_utc: Optional[str] = None,
    has_verified_publication_snapshot: bool = False,
    include_prior_sprint: bool = False,
) -> PredictionCutoff:
    """Construct a formally isolated PredictionCutoff for (season, round_num, horizon).

    Notes:
        - `retrieved_at` alone never qualifies for `AS_KNOWN_AT_THE_TIME`.
          `has_verified_publication_snapshot=True` and a valid `cutoff_timestamp_utc`
          are required; otherwise `IsolationMode.EVENT_TIME_ONLY` is assigned.
        - Target Grand Prix `race` is strictly forbidden at all horizons.
    """
    h = horizon.upper().strip()
    if h not in {"H1", "H2", "H3"}:
        raise ValueError(f"Unsupported prediction horizon '{horizon}'. Must be one of H1, H2, H3.")

    registry = get_canonical_registry()
    ev_res = registry.resolve_event(season=season, round_num=round_num, strict=False)
    canon_event_id = ev_res.canonical_id if ev_res.is_resolved and ev_res.canonical_id else f"{season}_{round_num:02d}"

    # Inspect actual session sequence for this event if provided
    session_seq: List[str] = []
    session_times: dict[str, Optional[str]] = {}
    is_sprint = False

    if sessions_df is not None and not sessions_df.empty:
        sub = sessions_df[
            (sessions_df["season"] == season) & (sessions_df["round"] == round_num)
        ].copy()
        if not sub.empty:
            if "start_time_utc" in sub.columns:
                sub = sub.sort_values("start_time_utc", na_position="last")
            for _, row in sub.iterrows():
                st = SessionType.from_string(row.get("session_type") or row.get("session_name")).value
                if st != SessionType.UNKNOWN.value and st not in session_seq:
                    session_seq.append(st)
                    ts_raw = row.get("end_time_utc") or row.get("start_time_utc")
                    ts_utc, _ = parse_iso_utc(str(ts_raw)) if pd.notna(ts_raw) else (None, None)
                    session_times[st] = ts_utc
                if st in {SessionType.SPRINT.value, SessionType.SPRINT_QUALIFYING.value}:
                    is_sprint = True

    # Determine horizon-specific allowed target sessions
    if h == "H1":
        allowed_list: List[str] = []
    elif h == "H2":
        allowed_list = [SessionType.FP1.value, SessionType.FP2.value]
    else:  # H3
        allowed_list = [
            SessionType.FP1.value,
            SessionType.FP2.value,
            SessionType.FP3.value,
            SessionType.QUALIFYING.value,
        ]
        # Sprint results may enter H3 ONLY if explicitly enabled AND Sprint occurred before Qualifying
        if include_prior_sprint and SessionType.SPRINT.value in session_seq:
            if SessionType.QUALIFYING.value in session_seq:
                if session_seq.index(SessionType.SPRINT.value) < session_seq.index(SessionType.QUALIFYING.value):
                    allowed_list.append(SessionType.SPRINT.value)
            else:
                allowed_list.append(SessionType.SPRINT.value)

    # Filter by cutoff_timestamp_utc if both cutoff and session timestamps are known
    norm_cutoff_utc, _ = parse_iso_utc(cutoff_timestamp_utc) if cutoff_timestamp_utc else (None, None)
    if norm_cutoff_utc is None and h in {"H2", "H3"}:
        # Derive nominal event-time cutoff from the latest allowed session timestamp if available
        candidate_ts = [session_times[s] for s in allowed_list if session_times.get(s)]
        if candidate_ts:
            norm_cutoff_utc = max(candidate_ts)

    if norm_cutoff_utc is not None:
        filtered_allowed: List[str] = []
        for s in allowed_list:
            s_ts = session_times.get(s)
            if s_ts is None or s_ts <= norm_cutoff_utc:
                filtered_allowed.append(s)
        allowed_list = filtered_allowed

    # Target race is strictly prohibited at all horizons
    allowed_tuple = tuple(s for s in allowed_list if s != SessionType.RACE.value)
    forbidden_tuple = tuple(s for s in ALL_TARGET_SESSIONS if s not in allowed_tuple)

    # Honest availability-time isolation mode
    iso_mode = (
        IsolationMode.AS_KNOWN_AT_THE_TIME
        if (has_verified_publication_snapshot and norm_cutoff_utc is not None)
        else IsolationMode.EVENT_TIME_ONLY
    )

    return PredictionCutoff(
        season=season,
        round_num=round_num,
        canonical_event_id=canon_event_id,
        horizon=h,
        cutoff_timestamp_utc=norm_cutoff_utc,
        isolation_mode=iso_mode,
        allowed_target_sessions=allowed_tuple,
        forbidden_target_sessions=forbidden_tuple,
        is_sprint_weekend=is_sprint,
        session_sequence=tuple(session_seq),
        include_prior_sprint=include_prior_sprint,
    )


def filter_prior_records(df: pd.DataFrame, season: int, round_num: int) -> pd.DataFrame:
    """Strictly filter a DataFrame to events occurring before (season, round_num)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=df.columns if df is not None else [])
    mask = (df["season"] < season) | ((df["season"] == season) & (df["round"] < round_num))
    return df[mask].copy()


def filter_target_practice_laps(practice_df: pd.DataFrame, cutoff: PredictionCutoff) -> pd.DataFrame:
    """Return only target-event practice laps permitted by the PredictionCutoff."""
    if practice_df is None or practice_df.empty or not cutoff.allowed_target_sessions:
        return pd.DataFrame(columns=practice_df.columns if practice_df is not None else [])

    sub = practice_df[
        (practice_df["season"] == cutoff.season) & (practice_df["round"] == cutoff.round_num)
    ].copy()
    if sub.empty:
        return sub

    if "session_type" in sub.columns:
        allowed_mask = sub["session_type"].apply(lambda x: cutoff.is_session_allowed(str(x)))
        sub = sub[allowed_mask].copy()
    return sub


def filter_target_qualifying(qual_df: pd.DataFrame, cutoff: PredictionCutoff) -> pd.DataFrame:
    """Return target-event qualifying rows ONLY if qualifying is allowed by cutoff (H3)."""
    if qual_df is None or qual_df.empty or not cutoff.is_session_allowed(SessionType.QUALIFYING.value):
        return pd.DataFrame(columns=qual_df.columns if qual_df is not None else [])
    return qual_df[
        (qual_df["season"] == cutoff.season) & (qual_df["round"] == cutoff.round_num)
    ].copy()


def filter_target_sprint(sprint_df: pd.DataFrame, cutoff: PredictionCutoff) -> pd.DataFrame:
    """Return target-event sprint rows ONLY if sprint is explicitly allowed by cutoff."""
    if sprint_df is None or sprint_df.empty or not cutoff.is_session_allowed(SessionType.SPRINT.value):
        return pd.DataFrame(columns=sprint_df.columns if sprint_df is not None else [])
    return sprint_df[
        (sprint_df["season"] == cutoff.season) & (sprint_df["round"] == cutoff.round_num)
    ].copy()
