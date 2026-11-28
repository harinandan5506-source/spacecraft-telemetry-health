"""
schema.py — Single source of truth for the telemetry schema and operational limits.

Every other module (data generator, database, health engine, API, evaluation)
imports from here, so a limit changed in this file changes everywhere at once.

Three ranges are defined per parameter, per orbit phase:

  nominal  : the band the parameter normally sits in for that context
             (shown as the green "expected" band on the UI range bars).
  yellow   : SOFT limits. Leaving this band is a warning, not an emergency.
  red      : HARD limits (Out-Of-Limits, OOL). Leaving this band is a
             deterministic CRITICAL event that overrides all ML/NLP layers.

Nesting is always:  red_low < yellow_low <= nominal_low < nominal_high <= yellow_high < red_high
A limit of None means "no limit on that side" (e.g. SNR has no upper limit).

The structure mirrors ECSS-E-ST-70-31C style monitoring: each parameter has
a soft (warning) and hard (alarm) limit set that may depend on spacecraft
mode/context — here the context is SUNLIGHT vs ECLIPSE.
"""

from __future__ import annotations

from typing import Optional

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------
SUBSYSTEMS: tuple[str, ...] = ("EPS", "THERMAL", "COMMS", "ADCS")
ORBIT_PHASES: tuple[str, ...] = ("SUNLIGHT", "ECLIPSE")

SEVERITY_LEVELS: tuple[str, ...] = ("NOMINAL", "WATCH", "ACTION_REQUIRED", "CRITICAL")
SEVERITY_RANK: dict[str, int] = {name: rank for rank, name in enumerate(SEVERITY_LEVELS)}

OPERATOR_ACTIONS: tuple[str, ...] = ("CONFIRMED", "OVERRIDDEN")
CONFIRMATION_STATUSES: tuple[str, ...] = ("PENDING", "CONFIRMED", "OVERRIDDEN")

# Intent of an operator note (ground-truth label used to train the NLP layer).
#   NOMINAL   : routine, nothing to report
#   RESOLVED  : mentions a problem but states it is cleared / negated / planned
#   CAUTION   : trend concern, not urgent
#   FAULT     : urgent fault report
#   UNCERTAIN : hedged, ambiguous, operator cannot tell
NOTE_INTENTS: tuple[str, ...] = ("NOMINAL", "RESOLVED", "CAUTION", "FAULT", "UNCERTAIN")

DATASET_SPLITS: tuple[str, ...] = ("train", "test", "showcase")

CONTEXT_FIELDS: tuple[str, ...] = (
    "pass_id",
    "timestamp",
    "orbit_phase",
    "elevation_deg",
    "pass_duration_sec",
)


def _both_phases(limits: dict) -> dict:
    """Use the same limit set for SUNLIGHT and ECLIPSE."""
    return {"SUNLIGHT": dict(limits), "ECLIPSE": dict(limits)}


# ---------------------------------------------------------------------------
# Parameter specifications
# ---------------------------------------------------------------------------
PARAMETER_SPECS: dict[str, dict] = {
    # ---------------- EPS (Electrical Power Subsystem) ----------------
    "battery_voltage_v": {
        "label": "Battery Voltage",
        "unit": "V",
        "subsystem": "EPS",
        "decimals": 2,
        # Eclipse: the battery alone carries the bus, so a dip is EXPECTED.
        "nominal": {"SUNLIGHT": (27.0, 28.6), "ECLIPSE": (26.2, 27.5)},
        "limits": _both_phases(
            {"red_low": 24.5, "yellow_low": 25.8, "yellow_high": 29.0, "red_high": 29.6}
        ),
        "display_range": (22.0, 31.0),
    },
    "bus_current_a": {
        "label": "Bus Current",
        "unit": "A",
        "subsystem": "EPS",
        "decimals": 2,
        "nominal": {"SUNLIGHT": (0.9, 2.3), "ECLIPSE": (1.0, 2.4)},
        "limits": _both_phases(
            {"red_low": 0.2, "yellow_low": 0.5, "yellow_high": 3.0, "red_high": 3.8}
        ),
        "display_range": (0.0, 4.5),
    },
    "solar_array_power_w": {
        "label": "Solar Array Power",
        "unit": "W",
        "subsystem": "EPS",
        "decimals": 1,
        "nominal": {"SUNLIGHT": (45.0, 65.0), "ECLIPSE": (0.0, 3.0)},
        "limits": {
            # In sunlight, low array output means array/drive failure.
            "SUNLIGHT": {"red_low": 20.0, "yellow_low": 38.0, "yellow_high": 70.0, "red_high": 80.0},
            # In eclipse, ~0 W is correct; any real output suggests a sensor
            # fault or a wrong eclipse prediction.
            "ECLIPSE": {"red_low": None, "yellow_low": None, "yellow_high": 10.0, "red_high": 80.0},
        },
        "display_range": (0.0, 90.0),
    },
    # ---------------- THERMAL ----------------
    "battery_temp_c": {
        "label": "Battery Temp",
        "unit": "°C",
        "subsystem": "THERMAL",
        "decimals": 1,
        "nominal": {"SUNLIGHT": (12.0, 30.0), "ECLIPSE": (10.0, 26.0)},
        "limits": _both_phases(
            {"red_low": 0.0, "yellow_low": 5.0, "yellow_high": 35.0, "red_high": 45.0}
        ),
        "display_range": (-5.0, 55.0),
    },
    "transceiver_temp_c": {
        "label": "Transceiver Temp",
        "unit": "°C",
        "subsystem": "THERMAL",
        "decimals": 1,
        "nominal": {"SUNLIGHT": (15.0, 45.0), "ECLIPSE": (15.0, 45.0)},
        "limits": _both_phases(
            {"red_low": 0.0, "yellow_low": 10.0, "yellow_high": 52.0, "red_high": 60.0}
        ),
        "display_range": (-5.0, 70.0),
    },
    # ---------------- COMMS ----------------
    "downlink_snr_db": {
        "label": "Downlink SNR",
        "unit": "dB",
        "subsystem": "COMMS",
        "decimals": 1,
        "nominal": {"SUNLIGHT": (9.0, 18.0), "ECLIPSE": (9.0, 18.0)},
        "limits": _both_phases(
            {"red_low": 4.0, "yellow_low": 7.0, "yellow_high": None, "red_high": None}
        ),
        "display_range": (0.0, 24.0),
    },
    "packet_loss_pct": {
        "label": "Packet Loss",
        "unit": "%",
        "subsystem": "COMMS",
        "decimals": 2,
        "nominal": {"SUNLIGHT": (0.0, 2.0), "ECLIPSE": (0.0, 2.0)},
        "limits": _both_phases(
            {"red_low": None, "yellow_low": None, "yellow_high": 5.0, "red_high": 15.0}
        ),
        "display_range": (0.0, 25.0),
    },
    # ---------------- ADCS (Attitude Determination & Control) ----------------
    "pointing_error_deg": {
        "label": "Pointing Error",
        "unit": "°",
        "subsystem": "ADCS",
        "decimals": 2,
        "nominal": {"SUNLIGHT": (0.1, 1.2), "ECLIPSE": (0.1, 1.2)},
        "limits": _both_phases(
            {"red_low": None, "yellow_low": None, "yellow_high": 2.0, "red_high": 5.0}
        ),
        "display_range": (0.0, 6.0),
    },
    "reaction_wheel_rpm": {
        "label": "Reaction Wheel",
        "unit": "RPM",
        "subsystem": "ADCS",
        "decimals": 0,
        # Very low RPM (near zero-crossing) risks stiction -> soft low limit.
        # Above ~5500 RPM the wheel is close to saturation -> hard high limit.
        "nominal": {"SUNLIGHT": (500.0, 3500.0), "ECLIPSE": (500.0, 3500.0)},
        "limits": _both_phases(
            {"red_low": None, "yellow_low": 300.0, "yellow_high": 4500.0, "red_high": 5500.0}
        ),
        "display_range": (0.0, 6500.0),
    },
}

TELEMETRY_FIELDS: tuple[str, ...] = tuple(PARAMETER_SPECS.keys())

SUBSYSTEM_PARAMETERS: dict[str, tuple[str, ...]] = {
    subsystem: tuple(k for k, v in PARAMETER_SPECS.items() if v["subsystem"] == subsystem)
    for subsystem in SUBSYSTEMS
}

# Context thresholds used for data-quality assessment.
LOW_ELEVATION_DEG = 15.0      # below this, link geometry is poor
SHORT_PASS_SEC = 240.0        # below this, too few frames to trust trends


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def _check_phase(orbit_phase: str) -> str:
    if orbit_phase not in ORBIT_PHASES:
        raise ValueError(f"orbit_phase must be one of {ORBIT_PHASES}, got {orbit_phase!r}")
    return orbit_phase


def get_nominal_range(param: str, orbit_phase: str) -> tuple[float, float]:
    """Expected operating band for a parameter in the given orbit phase."""
    return PARAMETER_SPECS[param]["nominal"][_check_phase(orbit_phase)]


def get_limits(param: str, orbit_phase: str) -> dict[str, Optional[float]]:
    """Soft (yellow) and hard (red) limit set for a parameter in the given orbit phase."""
    return dict(PARAMETER_SPECS[param]["limits"][_check_phase(orbit_phase)])


def classify_zone(param: str, value: Optional[float], orbit_phase: str) -> str:
    """
    Place a value into a limit zone.

    Returns:
      "MISSING" : value is None / NaN (telemetry not received)
      "RED"     : strictly beyond a hard limit (OOL breach)
      "YELLOW"  : beyond a soft limit but within hard limits
      "GREEN"   : within soft limits
    """
    if value is None or value != value:  # value != value is True only for NaN
        return "MISSING"
    lim = get_limits(param, orbit_phase)
    if lim["red_low"] is not None and value < lim["red_low"]:
        return "RED"
    if lim["red_high"] is not None and value > lim["red_high"]:
        return "RED"
    if lim["yellow_low"] is not None and value < lim["yellow_low"]:
        return "YELLOW"
    if lim["yellow_high"] is not None and value > lim["yellow_high"]:
        return "YELLOW"
    return "GREEN"


def validate_spec_nesting() -> None:
    """Check that every limit set satisfies red < yellow <= nominal. Raises on error."""
    for param, spec in PARAMETER_SPECS.items():
        for phase in ORBIT_PHASES:
            lo, hi = spec["nominal"][phase]
            lim = spec["limits"][phase]
            if not lo < hi:
                raise AssertionError(f"{param}/{phase}: nominal low must be < high")
            if lim["yellow_low"] is not None and lim["yellow_low"] > lo:
                raise AssertionError(f"{param}/{phase}: yellow_low above nominal low")
            if lim["yellow_high"] is not None and lim["yellow_high"] < hi:
                raise AssertionError(f"{param}/{phase}: yellow_high below nominal high")
            if lim["red_low"] is not None and lim["yellow_low"] is not None:
                if not lim["red_low"] < lim["yellow_low"]:
                    raise AssertionError(f"{param}/{phase}: red_low must be < yellow_low")
            if lim["red_high"] is not None and lim["yellow_high"] is not None:
                if not lim["red_high"] > lim["yellow_high"]:
                    raise AssertionError(f"{param}/{phase}: red_high must be > yellow_high")


def spec_for_api() -> dict:
    """JSON-serialisable copy of the parameter specs (sent to the frontend)."""
    out = {}
    for param, spec in PARAMETER_SPECS.items():
        out[param] = {
            "label": spec["label"],
            "unit": spec["unit"],
            "subsystem": spec["subsystem"],
            "decimals": spec["decimals"],
            "nominal": {ph: list(rng) for ph, rng in spec["nominal"].items()},
            "limits": {ph: dict(lim) for ph, lim in spec["limits"].items()},
            "display_range": list(spec["display_range"]),
        }
    return out


validate_spec_nesting()
