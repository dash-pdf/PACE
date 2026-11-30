"""PACE: Reusable Circuit-Specific Performance & Calibration Profiles (Stage 6.4).

Unifies circuit geometry, DRS/overtaking calibration, pit-lane transit loss,
tyre warm-up / track temperature sensitivity, and downforce demand into a
reusable, race-agnostic profile registry. Preserves existing Las Vegas Strip
calibration alongside other distinct F1 venues without special-casing any
prediction target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from src.data.canonical_registry import get_canonical_registry
from src.features.circuit_geometry import CircuitGeometryAnalysis
from src.simulation.pit_model import PitStopModel
from src.simulation.traffic import CIRCUIT_DRS_PROFILES, CircuitDRSConfig, DEFAULT_DRS_CONFIG


@dataclass(frozen=True)
class CircuitCalibrationProfile:
    """Reusable physical and aerodynamic calibration profile for an F1 circuit."""
    circuit_id: str
    display_name: str
    length_km: float
    longest_straight_m: float
    downforce_demand: float          # 1.0 (lowest drag, e.g. Monza/Vegas) .. 5.0 (max DF, e.g. Monaco)
    tyre_warmup_latency_laps: float  # Laps required to reach optimal tyre window (higher in cold night venues)
    nominal_track_temp_c: float
    pit_transit_loss_s: float
    base_lap_time_s: float
    tyre_stress_level: float
    drs_config: CircuitDRSConfig
    is_calibrated_profile: bool = True
    notes: str = ""

    @classmethod
    def from_tum_geometry(
        cls,
        analysis: CircuitGeometryAnalysis,
        base_profile: Optional["CircuitCalibrationProfile"] = None,
    ) -> "CircuitCalibrationProfile":
        """Enrich or construct a circuit profile from physical TUM centerline geometry (REQ-D2)."""
        ref = base_profile or get_circuit_profile(analysis.circuit_id)
        spec = analysis.spectrum
        # Downforce demand scales with low/medium/high corner share vs. straight share
        corner_pct = spec.low_speed_pct + spec.medium_speed_pct + spec.high_speed_pct
        inferred_df = round(max(1.0, min(5.0, 1.0 + (corner_pct / 100.0) * 4.5)), 2)
        longest_straight = max((s.length_m for s in analysis.straights), default=ref.longest_straight_m)
        return cls(
            circuit_id=ref.circuit_id,
            display_name=ref.display_name,
            length_km=round(analysis.track_length_m / 1000.0, 3),
            longest_straight_m=round(longest_straight, 1),
            downforce_demand=inferred_df,
            tyre_warmup_latency_laps=ref.tyre_warmup_latency_laps,
            nominal_track_temp_c=ref.nominal_track_temp_c,
            pit_transit_loss_s=ref.pit_transit_loss_s,
            base_lap_time_s=ref.base_lap_time_s,
            tyre_stress_level=ref.tyre_stress_level,
            drs_config=ref.drs_config,
            is_calibrated_profile=True,
            notes=f"Geometry enriched from TUM ({len(analysis.corners)} corners, {len(analysis.straights)} straights).",
        )


def _pit_loss(circuit_id: str, fallback: float = 21.0) -> float:
    return float(PitStopModel.DEFAULT_CIRCUIT_TRANSIT_LOSS.get(circuit_id, fallback))


def _drs_config(circuit_id: str) -> CircuitDRSConfig:
    return CIRCUIT_DRS_PROFILES.get(circuit_id, DEFAULT_DRS_CONFIG)


CIRCUIT_CALIBRATION_PROFILES: Dict[str, CircuitCalibrationProfile] = {
    "vegas": CircuitCalibrationProfile(
        circuit_id="vegas",
        display_name="Las Vegas Strip Street Circuit",
        length_km=6.201,
        longest_straight_m=1900.0,
        downforce_demand=1.4,
        tyre_warmup_latency_laps=2.5,
        nominal_track_temp_c=15.0,
        pit_transit_loss_s=_pit_loss("vegas", 20.5),
        base_lap_time_s=94.5,
        tyre_stress_level=2.2,
        drs_config=_drs_config("vegas"),
        notes="Low-downforce 1.9 km Strip straight with cold night-race tyre warm-up latency.",
    ),
    "monza": CircuitCalibrationProfile(
        circuit_id="monza",
        display_name="Autodromo Nazionale Monza",
        length_km=5.793,
        longest_straight_m=1120.0,
        downforce_demand=1.1,
        tyre_warmup_latency_laps=1.0,
        nominal_track_temp_c=35.0,
        pit_transit_loss_s=_pit_loss("monza", 24.0),
        base_lap_time_s=82.0,
        tyre_stress_level=2.8,
        drs_config=_drs_config("monza"),
        notes="Ultra-low downforce temple of speed.",
    ),
    "monaco": CircuitCalibrationProfile(
        circuit_id="monaco",
        display_name="Circuit de Monaco",
        length_km=3.337,
        longest_straight_m=510.0,
        downforce_demand=5.0,
        tyre_warmup_latency_laps=1.5,
        nominal_track_temp_c=38.0,
        pit_transit_loss_s=_pit_loss("monaco", 19.5),
        base_lap_time_s=74.0,
        tyre_stress_level=1.8,
        drs_config=_drs_config("monaco"),
        notes="Maximum downforce street circuit with minimal overtaking.",
    ),
    "silverstone": CircuitCalibrationProfile(
        circuit_id="silverstone",
        display_name="Silverstone Circuit",
        length_km=5.891,
        longest_straight_m=770.0,
        downforce_demand=3.8,
        tyre_warmup_latency_laps=1.2,
        nominal_track_temp_c=26.0,
        pit_transit_loss_s=_pit_loss("silverstone", 20.0),
        base_lap_time_s=88.5,
        tyre_stress_level=4.5,
        drs_config=_drs_config("silverstone"),
        notes="High-speed lateral energy circuit with elevated tyre stress.",
    ),
    "spa": CircuitCalibrationProfile(
        circuit_id="spa",
        display_name="Circuit de Spa-Francorchamps",
        length_km=7.004,
        longest_straight_m=1180.0,
        downforce_demand=2.6,
        tyre_warmup_latency_laps=1.8,
        nominal_track_temp_c=23.0,
        pit_transit_loss_s=_pit_loss("spa", 22.5),
        base_lap_time_s=106.0,
        tyre_stress_level=4.0,
        drs_config=_drs_config("spa"),
        notes="Mixed high-speed sectors and long Kemmel straight.",
    ),
    "bahrain": CircuitCalibrationProfile(
        circuit_id="bahrain",
        display_name="Bahrain International Circuit",
        length_km=5.412,
        longest_straight_m=1090.0,
        downforce_demand=3.0,
        tyre_warmup_latency_laps=0.8,
        nominal_track_temp_c=31.0,
        pit_transit_loss_s=_pit_loss("bahrain", 22.8),
        base_lap_time_s=93.5,
        tyre_stress_level=4.2,
        drs_config=_drs_config("bahrain"),
        notes="Abrasive rear-limited night circuit with strong DRS passing.",
    ),
    "albert_park": CircuitCalibrationProfile(
        circuit_id="albert_park",
        display_name="Albert Park Circuit",
        length_km=5.278,
        longest_straight_m=840.0,
        downforce_demand=3.2,
        tyre_warmup_latency_laps=1.2,
        nominal_track_temp_c=28.0,
        pit_transit_loss_s=_pit_loss("albert_park", 19.8),
        base_lap_time_s=82.0,
        tyre_stress_level=3.0,
        drs_config=_drs_config("albert_park"),
        notes="Semi-permanent fast street-parkland layout.",
    ),
}


def get_circuit_profile(circuit_id: str) -> CircuitCalibrationProfile:
    """Resolve a canonical or alias circuit identifier to its calibration profile."""
    registry = get_canonical_registry()
    res = registry.resolve_circuit(circuit_id, strict=False)
    canon = res.canonical_id if res.is_resolved and res.canonical_id else circuit_id.strip().lower()

    if canon in CIRCUIT_CALIBRATION_PROFILES:
        return CIRCUIT_CALIBRATION_PROFILES[canon]

    return CircuitCalibrationProfile(
        circuit_id=canon,
        display_name=canon.replace("_", " ").title(),
        length_km=5.200,
        longest_straight_m=850.0,
        downforce_demand=3.0,
        tyre_warmup_latency_laps=1.0,
        nominal_track_temp_c=28.0,
        pit_transit_loss_s=_pit_loss(canon, 21.0),
        base_lap_time_s=88.0,
        tyre_stress_level=3.0,
        drs_config=_drs_config(canon),
        is_calibrated_profile=False,
        notes="Default uncalibrated circuit profile fallback.",
    )
