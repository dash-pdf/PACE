"""PACE: High-Resolution Telemetry Engineering & Speed-Downforce Trade-Off Module (Stage 6.4).

Extracts strictly cutoff-isolated telemetry features from historical practice and
prior race lap datasets without fabricating missing measurements.

Features & Provenance:
- Straight-line speed trap (st_speed) and intermediate speeds (i1_speed, i2_speed).
- Technical sector pace (sector_1/2/3_seconds) and speed-trap vs. downforce balance.
- Explicit TelemetryCoverageReport disclosing availability, coverage %, and limitations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.features.cutoff import PredictionCutoff
from src.features.pipeline import filter_prior_records, filter_target_practice_laps


@dataclass
class TelemetryCoverageReport:
    """Explicit provenance and coverage audit for telemetry feature extraction."""
    season: int
    round_num: int
    horizon: str
    n_target_practice_laps: int
    n_prior_practice_laps: int
    n_prior_race_laps: int
    speed_trap_coverage_pct: float
    sector_coverage_pct: float
    telemetry_available: bool
    missing_fields: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)


class TelemetryFeatureExtractor:
    """Cutoff-isolated extractor for speed-trap, sector, and aero trade-off telemetry."""

    SPEED_COLS: Tuple[str, ...] = ("st_speed", "i1_speed", "i2_speed")
    SECTOR_COLS: Tuple[str, ...] = ("sector_1_seconds", "sector_2_seconds", "sector_3_seconds")

    @staticmethod
    def _clean_practice_laps(df: Optional[pd.DataFrame]) -> pd.DataFrame:
        """Filter out invalid or pit-out laps without altering underlying raw records."""
        if df is None or df.empty:
            return pd.DataFrame()
        out = df.copy()
        if "is_pit_out_lap" in out.columns:
            out = out[~out["is_pit_out_lap"].fillna(False).astype(bool)]
        if "lap_time_seconds" in out.columns:
            out = out[out["lap_time_seconds"].notna() & (out["lap_time_seconds"] > 0)]
        return out

    @classmethod
    def extract_for_event(
        cls,
        cutoff: PredictionCutoff,
        participants: List[Tuple[str, str]],
        practice_laps: Optional[pd.DataFrame] = None,
        prior_race_laps: Optional[pd.DataFrame] = None,
        driver_number_map: Optional[Dict[str, int]] = None,
    ) -> Tuple[pd.DataFrame, TelemetryCoverageReport]:
        """Extract strictly cutoff-valid telemetry features for target event participants.

        - H1: Target-weekend practice laps are strictly forbidden (returns prior-event baseline only,
          or NaN with telemetry_available=False if no prior telemetry exists).
        - H2 / H3: Uses cutoff-eligible target-weekend practice laps (e.g., FP1/FP2 for H2;
          FP1/FP2/FP3 for H3) plus prior-event history if available.
        """
        missing_fields: List[str] = []
        limitations: List[str] = []

        # 1. Target-weekend practice laps (strictly gated by PredictionCutoff)
        target_practice_raw = filter_target_practice_laps(practice_laps, cutoff)
        target_practice = cls._clean_practice_laps(target_practice_raw)

        # 2. Strictly prior practice laps (Event-Time Isolation: < (season, round_num))
        prior_practice_raw = filter_prior_records(practice_laps, cutoff.season, cutoff.round_num)
        prior_practice = cls._clean_practice_laps(prior_practice_raw)

        # 3. Strictly prior race laps
        prior_laps = filter_prior_records(prior_race_laps, cutoff.season, cutoff.round_num)

        if cutoff.horizon == "H1":
            limitations.append(
                "H1 pre-weekend cutoff forbids target-weekend practice telemetry; "
                "target-session speed traps and sector times are unavailable."
            )

        active_practice = target_practice if not target_practice.empty else pd.DataFrame()
        if active_practice.empty and cutoff.horizon in {"H2", "H3"}:
            limitations.append(
                f"No cutoff-eligible target-weekend practice telemetry found for {cutoff.season} "
                f"Round {cutoff.round_num} ({cutoff.horizon}); telemetry features left NaN."
            )

        # Coverage computation on active target-weekend practice laps
        n_target_laps = int(len(active_practice))
        speed_cov = 0.0
        sector_cov = 0.0

        if n_target_laps > 0:
            avail_speed = [c for c in cls.SPEED_COLS if c in active_practice.columns]
            avail_sec = [c for c in cls.SECTOR_COLS if c in active_practice.columns]
            if not avail_speed:
                missing_fields.extend(cls.SPEED_COLS)
            else:
                speed_cov = float(active_practice[avail_speed].notna().any(axis=1).mean() * 100.0)
            if not avail_sec:
                missing_fields.extend(cls.SECTOR_COLS)
            else:
                sector_cov = float(active_practice[avail_sec].notna().all(axis=1).mean() * 100.0)
        else:
            missing_fields.extend(list(cls.SPEED_COLS) + list(cls.SECTOR_COLS))

        # Session-level reference baselines (only from cutoff-eligible active_practice)
        session_st_median = (
            float(active_practice["st_speed"].median())
            if n_target_laps > 0 and "st_speed" in active_practice.columns and active_practice["st_speed"].notna().any()
            else np.nan
        )
        session_i1_median = (
            float(active_practice["i1_speed"].median())
            if n_target_laps > 0 and "i1_speed" in active_practice.columns and active_practice["i1_speed"].notna().any()
            else np.nan
        )
        session_i2_median = (
            float(active_practice["i2_speed"].median())
            if n_target_laps > 0 and "i2_speed" in active_practice.columns and active_practice["i2_speed"].notna().any()
            else np.nan
        )

        # Compute session best technical sector sum (S2 + S3) as downforce/cornering reference
        session_tech_best = np.nan
        if n_target_laps > 0 and {"sector_2_seconds", "sector_3_seconds"}.issubset(active_practice.columns):
            tech_series = active_practice["sector_2_seconds"] + active_practice["sector_3_seconds"]
            if tech_series.notna().any():
                session_tech_best = float(tech_series.min())

        # Index prior race lap pace consistency per driver_id if available
        prior_lap_cv: Dict[str, float] = {}
        if not prior_laps.empty and {"driver_id", "lap_time_ms"}.issubset(prior_laps.columns):
            valid_pl = prior_laps[prior_laps["lap_time_ms"].notna() & (prior_laps["lap_time_ms"] > 0)]
            for d_id, grp in valid_pl.groupby("driver_id"):
                if len(grp) >= 3:
                    mean_ms = float(grp["lap_time_ms"].mean())
                    if mean_ms > 0:
                        prior_lap_cv[str(d_id)] = float(grp["lap_time_ms"].std(ddof=1) / mean_ms)

        rows: List[Dict[str, Any]] = []
        num_map = driver_number_map or {}

        for driver_id, constructor_id in participants:
            drv_prac = pd.DataFrame()
            if n_target_laps > 0:
                if "driver_id" in active_practice.columns:
                    drv_prac = active_practice[active_practice["driver_id"] == driver_id]
                if drv_prac.empty and "driver_number" in active_practice.columns and driver_id in num_map:
                    drv_prac = active_practice[active_practice["driver_number"] == num_map[driver_id]]

            st_max = (
                float(drv_prac["st_speed"].max())
                if not drv_prac.empty and "st_speed" in drv_prac.columns and drv_prac["st_speed"].notna().any()
                else np.nan
            )
            st_delta = (st_max - session_st_median) if (not np.isnan(st_max) and not np.isnan(session_st_median)) else np.nan

            i1_max = (
                float(drv_prac["i1_speed"].max())
                if not drv_prac.empty and "i1_speed" in drv_prac.columns and drv_prac["i1_speed"].notna().any()
                else np.nan
            )
            i1_delta = (i1_max - session_i1_median) if (not np.isnan(i1_max) and not np.isnan(session_i1_median)) else np.nan

            i2_max = (
                float(drv_prac["i2_speed"].max())
                if not drv_prac.empty and "i2_speed" in drv_prac.columns and drv_prac["i2_speed"].notna().any()
                else np.nan
            )
            i2_delta = (i2_max - session_i2_median) if (not np.isnan(i2_max) and not np.isnan(session_i2_median)) else np.nan

            tech_delta_pct = np.nan
            if (
                not drv_prac.empty
                and not np.isnan(session_tech_best)
                and session_tech_best > 0
                and {"sector_2_seconds", "sector_3_seconds"}.issubset(drv_prac.columns)
            ):
                drv_tech = (drv_prac["sector_2_seconds"] + drv_prac["sector_3_seconds"]).dropna()
                if not drv_tech.empty:
                    tech_delta_pct = float((drv_tech.min() - session_tech_best) / session_tech_best)

            # Speed-trap vs. cornering downforce trade-off index:
            # Positive values indicate straight-line speed advantage relative to cornering deficit
            aero_tradeoff = np.nan
            if not np.isnan(st_delta) and not np.isnan(tech_delta_pct) and not np.isnan(session_st_median) and session_st_median > 0:
                aero_tradeoff = float((st_delta / session_st_median) - tech_delta_pct)

            rows.append({
                "driver_id": driver_id,
                "constructor_id": constructor_id,
                "telem_st_speed_max_kph": st_max,
                "telem_st_speed_delta_kph": st_delta,
                "telem_i1_speed_delta_kph": i1_delta,
                "telem_i2_speed_delta_kph": i2_delta,
                "telem_tech_sector_delta_pct": tech_delta_pct,
                "telem_aero_tradeoff_index": aero_tradeoff,
                "telem_prior_lap_cv": prior_lap_cv.get(driver_id, np.nan),
                "telem_target_lap_count": int(len(drv_prac)),
                "telem_available": bool(not drv_prac.empty and (not np.isnan(st_max) or not np.isnan(tech_delta_pct))),
            })

        report = TelemetryCoverageReport(
            season=cutoff.season,
            round_num=cutoff.round_num,
            horizon=cutoff.horizon,
            n_target_practice_laps=n_target_laps,
            n_prior_practice_laps=int(len(prior_practice)),
            n_prior_race_laps=int(len(prior_laps)),
            speed_trap_coverage_pct=round(speed_cov, 2),
            sector_coverage_pct=round(sector_cov, 2),
            telemetry_available=bool(n_target_laps > 0 and (speed_cov > 0.0 or sector_cov > 0.0)),
            missing_fields=sorted(set(missing_fields)),
            limitations=limitations,
        )
        return pd.DataFrame(rows), report
