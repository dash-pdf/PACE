"""PACE: Collisions, Incidents, Debris & Damage Module (Stage 5).

Models:
1. Context-dependent incident generation (Lap 1 Turn 1 scramble, close overtake contact,
   dense midfield DRS trains, wet surface aquaplaning).
2. Multi-car collision dependencies (primary and secondary car damage coupling).
3. Aerodynamic and mechanical damage penalties affecting subsequent lap performance.
4. Carbon-fibre debris scattering across sectors and secondary puncture risk.
5. Neutralisation triggers (VSC, Safety Car, Red Flag requests).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from src.simulation.state import CarState, CarStatus, RaceMode, RaceState, TrackCondition
from src.simulation.events import EventDispatcher, EventType, SimulationEvent


class IncidentSeverity(str, Enum):
    SOLO_SPIN = "solo_spin"                  # Minor off-track excursion / spin (time loss, no retirement)
    MINOR_AERO_DAMAGE = "minor_aero_damage"  # Front wing / endplate damage (+0.35s to +0.80s/lap)
    PUNCTURE = "puncture"                    # Instant deflation (limps to pit lane +35s)
    SUSPENSION_TERMINAL = "suspension_terminal"  # Terminal single-car DNF
    MULTI_CAR_COLLISION = "multi_car_collision"  # Both cars suffer terminal DNF


class NeutralisationTrigger(str, Enum):
    NONE = "none"
    LOCAL_YELLOW = "local_yellow"
    VSC = "vsc"
    SAFETY_CAR = "safety_car"
    RED_FLAG = "red_flag"


@dataclass
class IncidentResult:
    """Outcome of an incident occurrence."""

    occurred: bool
    severity: Optional[IncidentSeverity] = None
    primary_driver_id: str = ""
    secondary_driver_id: Optional[str] = None
    sector: int = 1
    debris_generated: bool = False
    neutralisation_recommended: NeutralisationTrigger = NeutralisationTrigger.NONE
    time_loss_s: float = 0.0
    is_stranded: bool = False
    details: Dict[str, object] = field(default_factory=dict)


class IncidentEngine:
    """Evaluates context-dependent collision hazards, damage accumulation, and debris."""

    def __init__(
        self,
        base_lap_incident_rate: float = 0.0014,
        turn1_incident_prob: float = 0.045,
        overtake_contact_prob: float = 0.006,
    ):
        self.base_rate = base_lap_incident_rate
        self.turn1_prob = turn1_incident_prob
        self.overtake_prob = overtake_contact_prob

    def evaluate_turn1_scramble(
        self,
        race: RaceState,
        rng: Optional[np.random.RandomState] = None,
        deterministic: bool = False,
    ) -> Optional[IncidentResult]:
        """Evaluate Lap 1 Turn 1 multi-car incident hazard under dense pack conditions."""
        if race.current_lap != 1 or deterministic:
            return None

        # Draw probability for Turn 1 chaos
        draw = rng.uniform(0.0, 1.0) if rng is not None else 1.0
        # Wet weather triples Turn 1 incident probability
        wet_mult = 2.5 if race.track_condition in (TrackCondition.DAMP, TrackCondition.WET) else 1.0
        effective_prob = self.turn1_prob * wet_mult

        if draw >= effective_prob:
            return None

        # Pick two cars in the mid-pack (P6 to P18) where congestion is maximum
        active_cars = [c for c in race.get_ordered_field() if c.status.is_active]
        if len(active_cars) < 4:
            return None

        midpack_cars = [c for c in active_cars if 4 <= c.track_position <= min(18, len(active_cars))]
        if len(midpack_cars) < 2:
            midpack_cars = active_cars

        idx1, idx2 = rng.choice(len(midpack_cars), size=2, replace=False) if rng is not None else (0, 1)
        c1 = midpack_cars[idx1]
        c2 = midpack_cars[idx2]

        # 30% chance of double DNF, 70% chance of front wing damage
        is_terminal = rng.uniform(0.0, 1.0) < 0.30 if rng is not None else False
        if is_terminal:
            severity = IncidentSeverity.MULTI_CAR_COLLISION
            c1.retire(lap=1, reason=CarStatus.DNF_INCIDENT)
            c2.retire(lap=1, reason=CarStatus.DNF_INCIDENT)
            neut = NeutralisationTrigger.SAFETY_CAR
        else:
            severity = IncidentSeverity.MINOR_AERO_DAMAGE
            c1.damage_factor = min(2.0, c1.damage_factor + 0.55)
            c2.damage_factor = min(2.0, c2.damage_factor + 0.40)
            neut = NeutralisationTrigger.VSC

        c1.incident_involvement_count += 1
        c2.incident_involvement_count += 1
        race.active_debris_sectors.add(1)

        return IncidentResult(
            occurred=True,
            severity=severity,
            primary_driver_id=c1.driver_id,
            secondary_driver_id=c2.driver_id,
            sector=1,
            debris_generated=True,
            neutralisation_recommended=neut,
            details={
                "incident_type": "turn1_standing_start_collision",
                "lap": 1,
                "c1": c1.driver_id,
                "c2": c2.driver_id,
                "is_terminal": is_terminal,
            },
        )

    def evaluate_overtake_contact(
        self,
        attacker: CarState,
        defender: CarState,
        gap_ahead: float,
        sector: int,
        race: RaceState,
        rng: Optional[np.random.RandomState] = None,
        deterministic: bool = False,
    ) -> Optional[IncidentResult]:
        """Evaluate wheel-to-wheel contact during close-quarters overtaking attempts."""
        if deterministic or gap_ahead > 0.45:
            return None

        # Contact probability scaled by dampness and driver aggression
        wet_mult = 1.8 if race.track_condition in (TrackCondition.DAMP, TrackCondition.WET) else 1.0
        prob = self.overtake_prob * wet_mult

        draw = rng.uniform(0.0, 1.0) if rng is not None else 1.0
        if draw >= prob:
            return None

        # Collision occurred!
        draw_sev = rng.uniform(0.0, 1.0) if rng is not None else 0.5
        if draw_sev < 0.12:
            # Multi-car terminal crash
            severity = IncidentSeverity.MULTI_CAR_COLLISION
            attacker.retire(lap=race.current_lap, reason=CarStatus.DNF_INCIDENT)
            defender.retire(lap=race.current_lap, reason=CarStatus.DNF_INCIDENT)
            neut = NeutralisationTrigger.SAFETY_CAR
        elif draw_sev < 0.30:
            # Single car suspension damage (terminal for attacker or defender)
            severity = IncidentSeverity.SUSPENSION_TERMINAL
            victim = attacker if (rng is not None and rng.uniform(0.0, 1.0) < 0.5) else defender
            survivor = defender if victim == attacker else attacker
            victim.retire(lap=race.current_lap, reason=CarStatus.DNF_INCIDENT)
            survivor.damage_factor = min(2.0, survivor.damage_factor + 0.60)
            neut = NeutralisationTrigger.SAFETY_CAR
        elif draw_sev < 0.55:
            # Puncture from carbon wing contact
            severity = IncidentSeverity.PUNCTURE
            attacker.damage_factor = min(2.0, attacker.damage_factor + 0.45)
            # Defender suffers puncture, must limp to pits
            defender.elapsed_time += 32.0
            neut = NeutralisationTrigger.VSC
        else:
            # Front wing / floor endplate clipping
            severity = IncidentSeverity.MINOR_AERO_DAMAGE
            attacker.damage_factor = min(2.0, attacker.damage_factor + 0.45)
            defender.damage_factor = min(2.0, defender.damage_factor + 0.25)
            neut = NeutralisationTrigger.LOCAL_YELLOW

        attacker.incident_involvement_count += 1
        defender.incident_involvement_count += 1
        race.active_debris_sectors.add(sector)

        return IncidentResult(
            occurred=True,
            severity=severity,
            primary_driver_id=attacker.driver_id,
            secondary_driver_id=defender.driver_id,
            sector=sector,
            debris_generated=True,
            neutralisation_recommended=neut,
            details={
                "incident_type": "wheel_to_wheel_overtake_contact",
                "lap": race.current_lap,
                "sector": sector,
                "severity": severity.value,
                "is_terminal": severity in (IncidentSeverity.MULTI_CAR_COLLISION, IncidentSeverity.SUSPENSION_TERMINAL),
            },
        )

    def evaluate_solo_incident(
        self,
        car: CarState,
        race: RaceState,
        rng: Optional[np.random.RandomState] = None,
        deterministic: bool = False,
    ) -> Optional[IncidentResult]:
        """Evaluate per-car, per-lap solo/unforced incident hazard under green-flag racing.

        Gated to active cars on lap >= 2 under GREEN mode, excluding immediate SC restart laps.
        """
        if deterministic or not car.status.is_active or race.current_lap < 2:
            return None
        if race.race_mode != RaceMode.GREEN:
            return None
        if race.sc_restart_lap is not None and race.current_lap == race.sc_restart_lap:
            return None
        if self.base_rate <= 0.0:
            return None

        # Modifiers grounded in existing simulation state:
        # 1. Weather (damp/wet increases unforced error risk, matching overtake contact 1.8x)
        wet_mult = 1.8 if race.track_condition in (TrackCondition.DAMP, TrackCondition.WET) else 1.0
        # 2. Traffic / dirty-air wake turbulence (<= 1.20s matches ReliabilityEngine wake threshold)
        traffic_mult = 1.15 if (0.0 < car.gap_to_car_ahead <= 1.20) else 1.0
        # 3. High tyre wear or existing aero damage slightly elevates lockup/spin risk
        wear_mult = 1.15 if (car.tyre_age > 25 or car.damage_factor > 0.30) else 1.0
        # 4. Track length normalization around 5.5 km so per-km exposure scales with lap length
        length_mult = float(np.clip(race.circuit_length_km / 5.5, 0.75, 1.30))

        effective_prob = float(np.clip(self.base_rate * wet_mult * traffic_mult * wear_mult * length_mult, 0.0, 0.05))
        draw = rng.uniform(0.0, 1.0) if rng is not None else 1.0
        if draw >= effective_prob:
            return None

        sector = int(rng.randint(1, 4)) if rng is not None else 1
        draw_sev = rng.uniform(0.0, 1.0) if rng is not None else 0.2

        is_terminal = False
        is_stranded = False
        time_loss_s = 0.0
        debris_generated = False
        neut = NeutralisationTrigger.NONE

        if draw_sev < 0.35:
            # Minor off-track excursion / spin: time loss only, no damage or retirement
            severity = IncidentSeverity.SOLO_SPIN
            time_loss_s = float(rng.uniform(2.5, 6.0)) if rng is not None else 4.0
        elif draw_sev < 0.50:
            # Wall graze / kerb strike: aero/floor damage + time loss, no retirement
            severity = IncidentSeverity.MINOR_AERO_DAMAGE
            car.damage_factor = min(2.0, car.damage_factor + 0.35)
            time_loss_s = float(rng.uniform(3.0, 7.0)) if rng is not None else 4.5
            debris_generated = True
            race.active_debris_sectors.add(sector)
        else:
            # Terminal solo crash / barrier impact
            severity = IncidentSeverity.SUSPENSION_TERMINAL
            is_terminal = True
            car.retire(lap=race.current_lap, reason=CarStatus.DNF_INCIDENT)
            debris_generated = True
            race.active_debris_sectors.add(sector)
            is_stranded = bool(rng.uniform(0.0, 1.0) < 0.65) if rng is not None else True
            if is_stranded:
                neut = (
                    NeutralisationTrigger.SAFETY_CAR
                    if (rng is not None and rng.uniform(0.0, 1.0) < 0.35)
                    else NeutralisationTrigger.VSC
                )

        car.incident_involvement_count += 1

        return IncidentResult(
            occurred=True,
            severity=severity,
            primary_driver_id=car.driver_id,
            sector=sector,
            debris_generated=debris_generated,
            neutralisation_recommended=neut,
            time_loss_s=time_loss_s,
            is_stranded=is_stranded,
            details={
                "incident_type": "solo_unforced_incident",
                "lap": race.current_lap,
                "sector": sector,
                "severity": severity.value,
                "is_terminal": is_terminal,
                "is_stranded": is_stranded,
                "time_loss_s": round(time_loss_s, 3),
                "effective_prob": round(effective_prob, 6),
            },
        )

    def evaluate_debris_hazard(
        self,
        car: CarState,
        sector: int,
        race: RaceState,
        rng: Optional[np.random.RandomState] = None,
        deterministic: bool = False,
    ) -> bool:
        """Evaluate puncture risk when a car traverses a sector with active carbon debris."""
        if deterministic or sector not in race.active_debris_sectors:
            return False

        # Only applies during active green flag (under SC/VSC marshals clear or cars drive slow)
        if race.race_mode != RaceMode.GREEN:
            return False

        # 6% hazard of tyre puncture or floor damage from running over sharp carbon shards
        draw = rng.uniform(0.0, 1.0) if rng is not None else 1.0
        if draw < 0.06:
            car.damage_factor = min(2.0, car.damage_factor + 0.35)
            return True
        return False
