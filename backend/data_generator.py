"""
data_generator.py — Deterministic, physics-informed LEO pass generator.

Produces:
  * 200 historical passes (labelled, split 70/30 train/test, stratified)
  * 6 curated Showcase Passes (PASS-101 .. PASS-106) with hand-set values

Everything is driven by numpy.random.default_rng(SEED) with SEED = 42, so the
same dataset is produced on every machine and every run.

Physics model (simplified, but every relationship is physically motivated):
  EPS
    - Sunlight: solar array delivers 45-65 W and charges the battery, so the
      bus sits at 27.0-28.6 V. Voltage rises with array power and falls with
      load current (battery internal resistance: V = V0 + k*P - R*I).
    - Eclipse: array output ~0 W, the battery alone carries the bus, so the
      voltage dips to 26.2-27.5 V and current is slightly higher (heaters on).
  THERMAL
    - Battery is a few degrees cooler in eclipse.
    - Transceiver warms with transmit time (longer pass = warmer) and solar load.
  COMMS
    - SNR grows with elevation (shorter slant range, less atmosphere):
      SNR ~ 8.8 + 8.5*sin(elevation).
    - Packet loss falls exponentially as SNR rises above the demod threshold.
    - Pass duration grows with max elevation (overhead passes last longer).
  ADCS
    - Pointing jitter rises when the wheel spins fast (more vibration/
      momentum near saturation).

Ground-truth labelling rules (the "answer key" for evaluation):
  NOMINAL         : every parameter inside soft (yellow) limits, note benign
                    (routine OR a resolved/negated issue).
  WATCH           : exactly one soft-limit excursion, OR telemetry nominal but
                    the operator suspects something, OR telemetry incomplete.
  ACTION_REQUIRED : correlated multi-parameter degradation inside hard limits.
  CRITICAL        : at least one hard (red) limit breached.
These invariants are asserted for every generated pass (see _validate_record).

Usage:
    python data_generator.py            # writes data/passes.csv + prints summary
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from schema import (
    PARAMETER_SPECS,
    SEVERITY_LEVELS,
    SUBSYSTEMS,
    TELEMETRY_FIELDS,
    classify_zone,
    get_nominal_range,
)

SEED = 42
N_HISTORICAL = 200
TRAIN_FRACTION = 0.70
ECLIPSE_PROBABILITY = 0.35          # typical LEO fraction of passes in shadow
HISTORY_START = datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc)

GROUND_STATIONS = ("Svalbard SG-1", "Kiruna KIR-2", "Bengaluru BLR-1", "Hartebeesthoek HBK-1")

# How many historical passes of each scenario to generate (sums to 200).
SCENARIO_COUNTS: dict[str, int] = {
    "nominal_sunlight": 60,
    "nominal_eclipse": 40,
    "nominal_resolved_note": 15,   # alarming words, but negated/resolved
    "watch_soft_limit": 25,        # one parameter beyond a soft limit
    "watch_note_concern": 10,      # numbers fine, operator suspects a fault
    "watch_degraded_data": 10,     # missing / noisy telemetry, short low pass
    "action_multivariable": 25,    # correlated degradation inside hard limits
    "critical_hard_limit": 15,     # at least one red limit breached
}

SCENARIO_GROUND_TRUTH: dict[str, str] = {
    "nominal_sunlight": "NOMINAL",
    "nominal_eclipse": "NOMINAL",
    "nominal_resolved_note": "NOMINAL",
    "watch_soft_limit": "WATCH",
    "watch_note_concern": "WATCH",
    "watch_degraded_data": "WATCH",
    "action_multivariable": "ACTION_REQUIRED",
    "critical_hard_limit": "CRITICAL",
}

# ---------------------------------------------------------------------------
# Operator note library
# ---------------------------------------------------------------------------
NOMINAL_NOTES: tuple[str, ...] = (
    "All subsystems nominal. Clean lock at AOS, full frame count received.",
    "Routine pass. Telemetry within expected bands, no anomalies observed.",
    "Nominal contact. Housekeeping downlink complete, CRC errors negligible.",
    "Steady carrier lock through LOS, bus and thermal readings look healthy.",
    "Pass completed as planned. Payload idle, platform stable.",
    "Good pass. Wheel speeds and pointing steady, power positive.",
    "Uneventful contact, stored telemetry dumped successfully.",
    "Health check green across EPS, thermal, comms and ADCS.",
    "Clean downlink, link margin as predicted for this geometry.",
    "Command uplink verified, all acknowledgements received. Platform nominal.",
    "Standard housekeeping pass, everything reading as expected.",
    "Telemetry looks normal, nothing to report this contact.",
)

NOMINAL_ECLIPSE_NOTES: tuple[str, ...] = (
    "Eclipse pass. Battery discharge tracking predicted profile, no concerns.",
    "In eclipse for the full contact. Voltage dip is the expected depth of discharge.",
    "Eclipse contact, solar array output zero as expected, battery carrying the bus normally.",
    "Battery on discharge during eclipse, survival heaters cycling normally.",
    "Eclipse geometry, expected voltage sag observed, within predicted envelope.",
    "Shadow pass, power budget as planned, all readings consistent with eclipse.",
)

RESOLVED_NOTES: dict[str, tuple[str, ...]] = {
    "EPS": (
        "Voltage dip cleared after eclipse exit, bus back to nominal.",
        "Earlier undervoltage flag was a stale limit table, corrected. No real EPS issue.",
        "Bus current spike was the planned payload power-on, not a fault.",
        "No battery anomaly. State of charge recovered fully after sunlight entry.",
    ),
    "THERMAL": (
        "No thermal runaway. Heater checkout completed as scheduled.",
        "Battery temperature bump was the scheduled heater test, now returning to nominal.",
        "Transceiver warm-up is expected after the long downlink, not a concern.",
        "Thermal alarm from last pass was a sensor glitch, cleared after reset.",
    ),
    "COMMS": (
        "Earlier SNR fade traced to ground antenna mispointing, not spacecraft. Resolved.",
        "Packet loss at AOS was a ground modem resync, cleared within seconds.",
        "No downlink degradation, rain fade at the station only.",
        "Lock dropouts from yesterday not repeated, link margin back to normal.",
    ),
    "ADCS": (
        "No anomaly on wheel speeds after the momentum dump, rates stable.",
        "Pointing excursion was the planned calibration slew, settled as expected.",
        "Wheel speed increase is the scheduled desaturation sequence, no concern.",
        "Attitude jitter not present this pass, earlier report was ground tracking.",
    ),
}

CAUTION_NOTES: dict[str, tuple[str, ...]] = {
    "EPS": (
        "Battery voltage slightly lower than usual for this phase, trending down over last few passes.",
        "Bus current creeping up compared to last week, no obvious load change.",
        "Solar array output a bit below prediction, possible degradation.",
        "Charge rate looks sluggish, voltage recovering slower than normal.",
    ),
    "THERMAL": (
        "Slight thermal creep on battery pack over the last few orbits.",
        "Battery temperature trending upward pass over pass.",
        "Transceiver running warmer than usual for this pass length.",
        "Heater duty cycle looks higher than expected, watching thermal margins.",
    ),
    "COMMS": (
        "Link margin lower than predicted for this elevation, some packet loss.",
        "SNR weaker than usual at high elevation, possible transmitter degradation.",
        "Elevated CRC errors mid-pass, downlink quality degrading.",
        "Carrier lock a bit unstable, slight increase in frame drops.",
    ),
    "ADCS": (
        "Wheel speed higher than usual, momentum building up.",
        "Pointing error drifting upward compared to recent passes.",
        "Reaction wheel current draw rising, possible bearing friction.",
        "Small attitude oscillation visible after slew settle.",
    ),
}

FAULT_NOTES: dict[str, tuple[str, ...]] = {
    "EPS": (
        "Battery undervoltage alarm at AOS, bus voltage dropping fast. Recommend safe mode prep.",
        "Severe power deficit, solar array output collapsed in sunlight.",
        "Bus overcurrent alarm, possible short on a payload line.",
        "Battery voltage critical, load shedding may be required.",
    ),
    "THERMAL": (
        "Battery overtemperature alarm, temperature rising rapidly.",
        "Transceiver overheating, thermal shutdown risk.",
        "Thermal runaway suspected on battery pack, urgent.",
        "Critical temperature on transceiver, downlink at risk.",
    ),
    "COMMS": (
        "Lost lock repeatedly, severe packet loss, transponder possibly failing.",
        "Downlink SNR collapsed despite high elevation, critical comms fault.",
        "Massive frame loss, telemetry largely unusable this pass.",
        "Carrier lost mid-pass, could not reacquire, urgent comms issue.",
    ),
    "ADCS": (
        "Large pointing error, spacecraft appears to be tumbling.",
        "Reaction wheel saturated, attitude control lost.",
        "Wheel overspeed alarm, possible wheel failure.",
        "Attitude control fault, pointing well outside tolerance.",
    ),
}

UNCERTAIN_NOTES: dict[str, tuple[str, ...]] = {
    "EPS": (
        "Possible voltage flicker on bus, unsure if real or telemetry quantization.",
        "Battery reading looked odd for a moment, maybe a sensor glitch, not sure.",
        "Intermittent current spikes, unclear if load switching or fault.",
    ),
    "THERMAL": (
        "Battery temp reading noisy, maybe a thermistor issue, cannot tell.",
        "Possible warm spot on transceiver, unsure if sensor or real heating.",
        "Thermal readings seem inconsistent between sensors, unclear cause.",
    ),
    "COMMS": (
        "Intermittent dropouts, unsure if ground station or spacecraft side.",
        "Partial lock only, pass too short to judge link quality.",
        "Some frames missing, maybe ground modem, maybe onboard.",
    ),
    "ADCS": (
        "Intermittent attitude wobble in the data, unsure if ground tracking or spacecraft.",
        "Pointing looked slightly unstable, possibly ground tracking error.",
        "Maybe some wheel noise in the data, hard to say from this pass.",
    ),
}

# Words that tie a note body to a specific parameter, so a battery-temperature
# breach is logged as a battery note rather than a transceiver note.
PARAM_NOTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "battery_voltage_v": ("voltage", "charge", "undervoltage", "battery reading"),
    "bus_current_a": ("current", "overcurrent", "load"),
    "solar_array_power_w": ("solar", "array", "power deficit"),
    "battery_temp_c": ("battery temp", "battery pack", "battery overtemp", "heater", "thermal creep"),
    "transceiver_temp_c": ("transceiver",),
    "downlink_snr_db": ("snr", "link", "carrier", "lock"),
    "packet_loss_pct": ("packet", "frame", "crc", "lock"),
    "pointing_error_deg": ("pointing", "attitude", "tumbling", "oscillation", "wobble"),
    "reaction_wheel_rpm": ("wheel",),
}

# Parameter each multi-variable mode is "about" (used to pick a matching note).
MODE_FOCUS_PARAM: dict[str, str] = {
    "thermal_creep": "battery_temp_c",
    "power_degradation": "solar_array_power_w",
    "comms_degradation": "downlink_snr_db",
    "wheel_friction": "reaction_wheel_rpm",
}

NOTE_CLOSERS: dict[str, tuple[str, ...]] = {
    "NOMINAL": ("", "Logged.", "Nominal ops continue.", "No action."),
    "RESOLVED": ("", "No further action.", "Closing the item.", "Logged for record."),
    "CAUTION": ("", "Monitor next pass.", "Flagging for trend review.", "Will re-check on next contact."),
    "FAULT": ("", "Notify flight engineer.", "Recommend immediate review.", "Escalating to on-call FE."),
    "UNCERTAIN": ("", "Need another pass to confirm.", "Cannot confirm from this pass.", "Requesting second look."),
}

# ---------------------------------------------------------------------------
# Showcase passes — hand-set values, each one demonstrates a specific behaviour
# ---------------------------------------------------------------------------
SHOWCASE_PASSES: tuple[dict, ...] = (
    {
        "pass_id": "PASS-101",
        "showcase_title": "Nominal Eclipse",
        "showcase_description": "Normal eclipse battery dip with a calm operator note.",
        "expected_behavior": "Must NOT false-alarm: the voltage dip is normal for eclipse (context awareness).",
        "orbit_phase": "ECLIPSE",
        "elevation_deg": 52.0, "pass_duration_sec": 540.0,
        "battery_voltage_v": 26.38,   # low for sunlight, normal for eclipse
        "bus_current_a": 1.82, "solar_array_power_w": 0.4,
        "battery_temp_c": 15.2, "transceiver_temp_c": 27.5,
        "downlink_snr_db": 14.6, "packet_loss_pct": 0.35,
        "pointing_error_deg": 0.42, "reaction_wheel_rpm": 1820.0,
        "operator_note": (
            "Eclipse pass. Battery voltage sagging as expected on discharge, tracking the "
            "predicted depth-of-discharge curve. Heaters cycling normally. No concerns."
        ),
        "ground_truth_severity": "NOMINAL", "note_intent": "NOMINAL",
        "fault_mode": "none",
    },
    {
        "pass_id": "PASS-102",
        "showcase_title": "Hard-Limit Critical",
        "showcase_description": "Battery voltage at 23.8 V breaches the 24.5 V red limit; the note is calm.",
        "expected_behavior": "Layer 1 guardrail overrides everything and forces CRITICAL; flags that the note missed it.",
        "orbit_phase": "ECLIPSE",
        "elevation_deg": 47.0, "pass_duration_sec": 510.0,
        "battery_voltage_v": 23.80,   # < red_low 24.5  -> hard OOL breach
        "bus_current_a": 2.15, "solar_array_power_w": 0.3,
        "battery_temp_c": 14.1, "transceiver_temp_c": 26.9,
        "downlink_snr_db": 13.8, "packet_loss_pct": 0.60,
        "pointing_error_deg": 0.55, "reaction_wheel_rpm": 2100.0,
        "operator_note": (
            "Routine contact, AOS on time. Housekeeping dump complete, nothing unusual noted on console."
        ),
        "ground_truth_severity": "CRITICAL", "note_intent": "NOMINAL",
        "fault_mode": "hard_breach:battery_voltage_v",
    },
    {
        "pass_id": "PASS-103",
        "showcase_title": "Subtle Multi-Variable Degradation",
        "showcase_description": "Every value is inside hard and soft limits, but battery temp and bus current are both elevated.",
        "expected_behavior": "ML + NLP fusion catches the emerging thermal fault -> ACTION REQUIRED.",
        "orbit_phase": "SUNLIGHT",
        "elevation_deg": 61.0, "pass_duration_sec": 600.0,
        "battery_voltage_v": 27.05,
        "bus_current_a": 2.82,        # above nominal 2.3, below soft 3.0
        "solar_array_power_w": 51.8,
        "battery_temp_c": 33.6,       # above nominal 30, below soft 35
        "transceiver_temp_c": 43.8,   # top of nominal band
        "downlink_snr_db": 15.9, "packet_loss_pct": 0.50,
        "pointing_error_deg": 0.62, "reaction_wheel_rpm": 2250.0,
        "operator_note": (
            "Slight thermal creep over last two orbits on the battery pack. Bus current also "
            "reading a bit higher than usual. Nothing alarming yet but worth a closer look."
        ),
        "ground_truth_severity": "ACTION_REQUIRED", "note_intent": "CAUTION",
        "fault_mode": "thermal_creep",
    },
    {
        "pass_id": "PASS-104",
        "showcase_title": "Uncertain: Modality Conflict",
        "showcase_description": "Telemetry looks nominal, but the operator reports intermittent attitude jitter.",
        "expected_behavior": "WATCH with LOW confidence, explaining the telemetry-vs-note disagreement.",
        "orbit_phase": "SUNLIGHT",
        "elevation_deg": 38.0, "pass_duration_sec": 470.0,
        "battery_voltage_v": 27.90, "bus_current_a": 1.62, "solar_array_power_w": 55.2,
        "battery_temp_c": 21.0, "transceiver_temp_c": 31.5,
        "downlink_snr_db": 12.9, "packet_loss_pct": 0.80,
        "pointing_error_deg": 1.05,   # high end of nominal, not out of limits
        "reaction_wheel_rpm": 2950.0,
        "operator_note": (
            "Intermittent attitude jitter noticed on live waterfall, unsure if ground antenna "
            "or spacecraft. Telemetry numbers look okay."
        ),
        "ground_truth_severity": "WATCH", "note_intent": "UNCERTAIN",
        "fault_mode": "note_only:ADCS",
    },
    {
        "pass_id": "PASS-105",
        "showcase_title": "Uncertain: Borderline & Noisy Data",
        "showcase_description": "SNR missing, noisy packet loss, pointing error just under its soft limit, 11.5 deg pass.",
        "expected_behavior": "Refuses to fake certainty: low confidence, recommends manual inspection.",
        "orbit_phase": "SUNLIGHT",
        "elevation_deg": 11.5, "pass_duration_sec": 185.0,
        "battery_voltage_v": 27.60, "bus_current_a": 1.70, "solar_array_power_w": 52.4,
        "battery_temp_c": 19.5, "transceiver_temp_c": 28.0,
        "downlink_snr_db": None,      # not received
        "packet_loss_pct": 4.60,      # noisy, just under soft limit 5.0
        "pointing_error_deg": 1.92,   # just under soft limit 2.0
        "reaction_wheel_rpm": 3300.0,
        "operator_note": "Short pass, partial lock. Comms metrics incomplete.",
        "ground_truth_severity": "WATCH", "note_intent": "UNCERTAIN",
        "fault_mode": "missing:downlink_snr_db",
    },
    {
        "pass_id": "PASS-106",
        "showcase_title": "Negation / False-Alarm Resistance",
        "showcase_description": "Temperatures and current slightly elevated during a planned heater test.",
        "expected_behavior": "Negation + planned-activity context prevent an unnecessary escalation.",
        "orbit_phase": "SUNLIGHT",
        "elevation_deg": 55.0, "pass_duration_sec": 580.0,
        "battery_voltage_v": 27.40,
        "bus_current_a": 2.45,        # heater load
        "solar_array_power_w": 57.0,
        "battery_temp_c": 31.8,       # heater test
        "transceiver_temp_c": 46.5,
        "downlink_snr_db": 15.2, "packet_loss_pct": 0.40,
        "pointing_error_deg": 0.50, "reaction_wheel_rpm": 1700.0,
        "operator_note": (
            "Heater test completed as planned. Battery and transceiver temps elevated during "
            "the test, no thermal runaway, readings already trending back toward nominal."
        ),
        "ground_truth_severity": "NOMINAL", "note_intent": "RESOLVED",
        "fault_mode": "planned_heater_test",
    },
)


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------
def _bounded_normal(rng: np.random.Generator, mean: float, sd: float, lo: float, hi: float) -> float:
    """Normal sample re-drawn until it lands in [lo, hi] (truncated normal by rejection)."""
    for _ in range(200):
        x = float(rng.normal(mean, sd))
        if lo <= x <= hi:
            return x
    return float(min(max(mean, lo), hi))


def _uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def _pick(rng: np.random.Generator, options):
    return options[int(rng.integers(0, len(options)))]


def _round_record(record: dict) -> dict:
    """Round each telemetry value to its display precision."""
    for field in TELEMETRY_FIELDS:
        value = record.get(field)
        if value is not None:
            decimals = PARAMETER_SPECS[field]["decimals"]
            record[field] = float(round(value, decimals)) if decimals > 0 else float(round(value))
    record["elevation_deg"] = float(round(record["elevation_deg"], 1))
    record["pass_duration_sec"] = float(round(record["pass_duration_sec"]))
    return record


# ---------------------------------------------------------------------------
# Physics model for a healthy pass
# ---------------------------------------------------------------------------
def _sample_geometry(rng: np.random.Generator, elev_lo: float = 15.0, elev_hi: float = 85.0) -> tuple[float, float]:
    """Max elevation and pass duration. Overhead passes last longer."""
    elevation = _uniform(rng, elev_lo, elev_hi)
    duration = 200.0 + 6.5 * (elevation - 10.0) + float(rng.normal(0.0, 25.0))
    return elevation, float(min(max(duration, 150.0), 720.0))


def _nominal_telemetry(rng: np.random.Generator, phase: str, elevation: float, duration: float) -> dict:
    """Healthy telemetry for the given orbit phase and pass geometry."""
    t: dict[str, float] = {}

    # --- EPS ---
    if phase == "SUNLIGHT":
        t["solar_array_power_w"] = _bounded_normal(rng, 56.0, 4.5, 45.5, 64.5)
        t["bus_current_a"] = _bounded_normal(rng, 1.55, 0.25, 0.95, 2.25)
        v = (27.9 + 0.012 * (t["solar_array_power_w"] - 55.0)
             - 0.25 * (t["bus_current_a"] - 1.55) + float(rng.normal(0.0, 0.18)))
        t["battery_voltage_v"] = float(min(max(v, 27.05), 28.55))
    else:  # ECLIPSE: battery carries the bus, heaters on
        t["solar_array_power_w"] = _bounded_normal(rng, 0.6, 0.5, 0.0, 2.5)
        t["bus_current_a"] = _bounded_normal(rng, 1.70, 0.25, 1.05, 2.35)
        v = 26.85 - 0.35 * (t["bus_current_a"] - 1.70) + float(rng.normal(0.0, 0.18))
        t["battery_voltage_v"] = float(min(max(v, 26.25), 27.45))

    # --- THERMAL ---
    if phase == "SUNLIGHT":
        t["battery_temp_c"] = _bounded_normal(rng, 20.0, 3.5, 12.5, 28.5)
        solar_heat = 3.0
    else:
        t["battery_temp_c"] = _bounded_normal(rng, 16.0, 3.0, 10.5, 24.5)
        solar_heat = 0.0
    tx = 24.0 + 0.012 * duration + solar_heat + float(rng.normal(0.0, 2.0))
    t["transceiver_temp_c"] = float(min(max(tx, 17.0), 42.0))

    # --- COMMS ---
    snr = 8.8 + 8.5 * math.sin(math.radians(elevation)) + float(rng.normal(0.0, 0.7))
    t["downlink_snr_db"] = float(min(max(snr, 9.2), 17.8))
    loss = 0.15 + 1.2 * math.exp(-(t["downlink_snr_db"] - 9.0) / 3.0) + abs(float(rng.normal(0.0, 0.2)))
    t["packet_loss_pct"] = float(min(max(loss, 0.0), 1.9))

    # --- ADCS ---
    t["reaction_wheel_rpm"] = _bounded_normal(rng, 1900.0, 650.0, 600.0, 3400.0)
    jitter = 0.35 + 0.00015 * max(t["reaction_wheel_rpm"] - 1500.0, 0.0) + abs(float(rng.normal(0.0, 0.15)))
    t["pointing_error_deg"] = float(min(max(jitter, 0.12), 1.15))
    return t


# ---------------------------------------------------------------------------
# Scenario modifiers (applied on top of a healthy pass)
# ---------------------------------------------------------------------------
# Soft-limit excursions: value lands strictly between the yellow and red limit.
SOFT_EXCURSIONS: dict[str, dict] = {
    "battery_voltage_v": {"range": (24.9, 25.7), "phases": ("SUNLIGHT", "ECLIPSE")},
    "bus_current_a": {"range": (3.05, 3.6), "phases": ("SUNLIGHT", "ECLIPSE")},
    "solar_array_power_w": {"range": (23.0, 37.0), "phases": ("SUNLIGHT",)},
    "battery_temp_c": {"range": (35.6, 42.0), "phases": ("SUNLIGHT", "ECLIPSE")},
    "transceiver_temp_c": {"range": (52.6, 58.0), "phases": ("SUNLIGHT", "ECLIPSE")},
    "downlink_snr_db": {"range": (4.8, 6.8), "phases": ("SUNLIGHT", "ECLIPSE")},
    "packet_loss_pct": {"range": (5.4, 12.0), "phases": ("SUNLIGHT", "ECLIPSE")},
    "pointing_error_deg": {"range": (2.1, 4.4), "phases": ("SUNLIGHT", "ECLIPSE")},
    "reaction_wheel_rpm": {"range": (4600.0, 5300.0), "phases": ("SUNLIGHT", "ECLIPSE")},
}

# Hard-limit breaches: value lands beyond the red limit.
HARD_BREACHES: dict[str, dict] = {
    "battery_voltage_v": {"range": (22.6, 24.3), "phases": ("SUNLIGHT", "ECLIPSE")},
    "bus_current_a": {"range": (3.9, 4.8), "phases": ("SUNLIGHT", "ECLIPSE")},
    "solar_array_power_w": {"range": (4.0, 18.0), "phases": ("SUNLIGHT",)},
    "battery_temp_c": {"range": (46.0, 58.0), "phases": ("SUNLIGHT", "ECLIPSE")},
    "transceiver_temp_c": {"range": (61.0, 72.0), "phases": ("SUNLIGHT", "ECLIPSE")},
    "downlink_snr_db": {"range": (1.0, 3.6), "phases": ("SUNLIGHT", "ECLIPSE")},
    "packet_loss_pct": {"range": (16.0, 45.0), "phases": ("SUNLIGHT", "ECLIPSE")},
    "pointing_error_deg": {"range": (5.3, 14.0), "phases": ("SUNLIGHT", "ECLIPSE")},
    "reaction_wheel_rpm": {"range": (5600.0, 6400.0), "phases": ("SUNLIGHT", "ECLIPSE")},
}

# Multi-variable degradation modes: each pushes 2-3 physically linked
# parameters toward the edge of their band, all still inside hard limits.
MULTIVARIABLE_MODES: dict[str, dict] = {
    "thermal_creep": {"subsystem": "THERMAL", "phases": ("SUNLIGHT", "ECLIPSE")},
    "power_degradation": {"subsystem": "EPS", "phases": ("SUNLIGHT",)},
    "comms_degradation": {"subsystem": "COMMS", "phases": ("SUNLIGHT", "ECLIPSE")},
    "wheel_friction": {"subsystem": "ADCS", "phases": ("SUNLIGHT", "ECLIPSE")},
}


def _apply_correlated_effects(
    rng: np.random.Generator, t: dict, param: str, phase: str, soft_only: bool
) -> None:
    """
    Physically linked side effects of a single-parameter excursion/breach.
    soft_only=True keeps every side effect inside soft limits, so a WATCH
    "single soft-limit excursion" really has exactly one yellow parameter.
    """
    if param == "downlink_snr_db" and t["downlink_snr_db"] is not None:
        # Lower SNR -> more packet loss, recomputed from the same SNR->loss curve.
        snr = t["downlink_snr_db"]
        loss = 0.4 + 1.6 * math.exp(-(snr - 9.0) / 3.0) + abs(float(rng.normal(0.0, 0.3)))
        t["packet_loss_pct"] = min(loss, 4.8) if soft_only else loss
    elif param == "battery_temp_c" and t["battery_temp_c"] > 40.0:
        t["bus_current_a"] = max(t["bus_current_a"], _uniform(rng, 2.4, 2.9))
    elif param == "reaction_wheel_rpm":
        t["pointing_error_deg"] = max(t["pointing_error_deg"], _uniform(rng, 1.0, 1.9))
    elif param == "solar_array_power_w" and phase == "SUNLIGHT":
        # Less array power -> battery no longer charging -> lower voltage.
        t["battery_voltage_v"] = min(t["battery_voltage_v"], _uniform(rng, 26.3, 27.0))


def _apply_multivariable_mode(rng: np.random.Generator, t: dict, mode: str, ctx: dict) -> None:
    """Correlated, within-hard-limit degradation for ACTION_REQUIRED scenarios."""
    if mode == "thermal_creep":
        t["battery_temp_c"] = _uniform(rng, 30.5, 34.5)
        t["bus_current_a"] = _uniform(rng, 2.45, 2.95)
        t["transceiver_temp_c"] = min(t["transceiver_temp_c"] + _uniform(rng, 3.0, 6.0), 51.0)
    elif mode == "power_degradation":
        t["solar_array_power_w"] = _uniform(rng, 30.0, 42.0)
        t["battery_voltage_v"] = _uniform(rng, 26.3, 26.95)
        t["bus_current_a"] = _uniform(rng, 2.35, 2.85)
    elif mode == "comms_degradation":
        # Force a high pass: SNR should be ~15 dB here, so low SNR is NOT geometry.
        ctx["elevation_deg"] = _uniform(rng, 45.0, 85.0)
        ctx["pass_duration_sec"] = 200.0 + 6.5 * (ctx["elevation_deg"] - 10.0)
        t["downlink_snr_db"] = _uniform(rng, 6.2, 8.6)
        t["packet_loss_pct"] = _uniform(rng, 2.6, 4.9)
        t["transceiver_temp_c"] = _uniform(rng, 44.0, 50.0)
    elif mode == "wheel_friction":
        t["reaction_wheel_rpm"] = _uniform(rng, 3600.0, 4400.0)
        t["pointing_error_deg"] = _uniform(rng, 1.3, 1.95)
        t["bus_current_a"] = _uniform(rng, 2.35, 2.9)
    else:
        raise ValueError(f"unknown multivariable mode {mode!r}")


# ---------------------------------------------------------------------------
# Note composition
# ---------------------------------------------------------------------------
def _compose_note(
    rng: np.random.Generator,
    intent: str,
    subsystem: Optional[str],
    ctx: dict,
    focus_param: Optional[str] = None,
) -> str:
    """
    Build an operator note: optional context opener + body + optional closer.
    If focus_param is given, prefer note bodies that mention that parameter.
    """
    if intent == "NOMINAL":
        if ctx["orbit_phase"] == "ECLIPSE" and rng.random() < 0.6:
            body = _pick(rng, NOMINAL_ECLIPSE_NOTES)
        else:
            body = _pick(rng, NOMINAL_NOTES)
    else:
        library = {
            "RESOLVED": RESOLVED_NOTES,
            "CAUTION": CAUTION_NOTES,
            "FAULT": FAULT_NOTES,
            "UNCERTAIN": UNCERTAIN_NOTES,
        }[intent]
        candidates = library[subsystem or _pick(rng, SUBSYSTEMS)]
        if focus_param is not None:
            keywords = PARAM_NOTE_KEYWORDS[focus_param]
            matching = tuple(c for c in candidates if any(k in c.lower() for k in keywords))
            if matching:
                candidates = matching
        body = _pick(rng, candidates)

    openers = (
        "",
        "",
        f"{_pick(rng, GROUND_STATIONS)} contact.",
        f"Max el {ctx['elevation_deg']:.0f} deg.",
        f"AOS {ctx['aos_hhmm']}Z.",
    )
    parts = [_pick(rng, openers), body, _pick(rng, NOTE_CLOSERS[intent])]
    return " ".join(p for p in parts if p)


def _weighted_intent(rng: np.random.Generator, weights: dict[str, float]) -> str:
    names = list(weights.keys())
    probs = np.array(list(weights.values()), dtype=float)
    probs = probs / probs.sum()
    return names[int(rng.choice(len(names), p=probs))]


# ---------------------------------------------------------------------------
# One historical pass
# ---------------------------------------------------------------------------
def _choose_phase(rng: np.random.Generator, scenario: str) -> str:
    if scenario == "nominal_sunlight":
        return "SUNLIGHT"
    if scenario == "nominal_eclipse":
        return "ECLIPSE"
    return "ECLIPSE" if rng.random() < ECLIPSE_PROBABILITY else "SUNLIGHT"


def _generate_historical_pass(rng: np.random.Generator, index: int, scenario: str, timestamp: datetime) -> dict:
    phase = _choose_phase(rng, scenario)

    if scenario == "watch_degraded_data":
        elevation = _uniform(rng, 7.0, 13.5)
        duration = _uniform(rng, 150.0, 260.0)
    else:
        elevation, duration = _sample_geometry(rng)

    ctx = {
        "orbit_phase": phase,
        "elevation_deg": elevation,
        "pass_duration_sec": duration,
        "aos_hhmm": timestamp.strftime("%H:%M"),
    }
    t = _nominal_telemetry(rng, phase, elevation, duration)
    fault_mode = "none"
    note_subsystem: Optional[str] = None
    focus_param: Optional[str] = None

    if scenario in ("nominal_sunlight", "nominal_eclipse"):
        intent = _weighted_intent(rng, {"NOMINAL": 0.9, "RESOLVED": 0.1})
        note_subsystem = _pick(rng, SUBSYSTEMS)

    elif scenario == "nominal_resolved_note":
        intent = "RESOLVED"
        note_subsystem = _pick(rng, SUBSYSTEMS)
        fault_mode = "resolved_issue"

    elif scenario == "watch_soft_limit":
        candidates = [p for p, cfg in SOFT_EXCURSIONS.items() if phase in cfg["phases"]]
        param = _pick(rng, candidates)
        t[param] = _uniform(rng, *SOFT_EXCURSIONS[param]["range"])
        _apply_correlated_effects(rng, t, param, phase, soft_only=True)
        fault_mode = f"soft_excursion:{param}"
        focus_param = param
        note_subsystem = PARAMETER_SPECS[param]["subsystem"]
        intent = _weighted_intent(rng, {"CAUTION": 0.6, "NOMINAL": 0.25, "UNCERTAIN": 0.15})

    elif scenario == "watch_note_concern":
        note_subsystem = _pick(rng, SUBSYSTEMS)
        fault_mode = f"note_only:{note_subsystem}"
        intent = _weighted_intent(rng, {"UNCERTAIN": 0.6, "CAUTION": 0.4})

    elif scenario == "watch_degraded_data":
        # Short, low pass: weaker link, and some comms fields never arrive.
        t["downlink_snr_db"] = None if rng.random() < 0.7 else _uniform(rng, 7.4, 9.5)
        if rng.random() < 0.5:
            t["packet_loss_pct"] = None
        else:
            t["packet_loss_pct"] = _uniform(rng, 2.5, 4.8)
        if rng.random() < 0.2:
            t["transceiver_temp_c"] = None
        if all(t[f] is not None for f in ("downlink_snr_db", "packet_loss_pct", "transceiver_temp_c")):
            t["downlink_snr_db"] = None  # guarantee at least one missing field
        missing = [f for f in TELEMETRY_FIELDS if t[f] is None]
        fault_mode = "missing:" + ",".join(missing)
        note_subsystem = "COMMS"
        intent = _weighted_intent(rng, {"UNCERTAIN": 0.8, "NOMINAL": 0.2})

    elif scenario == "action_multivariable":
        candidates = [m for m, cfg in MULTIVARIABLE_MODES.items() if phase in cfg["phases"]]
        mode = _pick(rng, candidates)
        _apply_multivariable_mode(rng, t, mode, ctx)
        elevation, duration = ctx["elevation_deg"], ctx["pass_duration_sec"]
        fault_mode = mode
        focus_param = MODE_FOCUS_PARAM[mode]
        note_subsystem = MULTIVARIABLE_MODES[mode]["subsystem"]
        intent = _weighted_intent(rng, {"CAUTION": 0.65, "FAULT": 0.15, "NOMINAL": 0.20})

    elif scenario == "critical_hard_limit":
        candidates = [p for p, cfg in HARD_BREACHES.items() if phase in cfg["phases"]]
        param = _pick(rng, candidates)
        t[param] = _uniform(rng, *HARD_BREACHES[param]["range"])
        _apply_correlated_effects(rng, t, param, phase, soft_only=False)
        fault_mode = f"hard_breach:{param}"
        focus_param = param
        note_subsystem = PARAMETER_SPECS[param]["subsystem"]
        # 30% of critical passes carry a calm note: the operator missed it.
        intent = _weighted_intent(rng, {"FAULT": 0.55, "NOMINAL": 0.30, "UNCERTAIN": 0.15})

    else:
        raise ValueError(f"unknown scenario {scenario!r}")

    note = _compose_note(rng, intent, note_subsystem, {**ctx, "elevation_deg": elevation}, focus_param)

    record = {
        "pass_id": f"HIST-{index:04d}",
        "timestamp": timestamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "orbit_phase": phase,
        "elevation_deg": elevation,
        "pass_duration_sec": duration,
        **t,
        "operator_note": note,
        "is_showcase": False,
        "showcase_order": None,
        "showcase_title": None,
        "showcase_description": None,
        "expected_behavior": None,
        "scenario": scenario,
        "fault_mode": fault_mode,
        "ground_truth_severity": SCENARIO_GROUND_TRUTH[scenario],
        "note_intent": intent,
        "split": None,  # assigned later (stratified)
    }
    return _round_record(record)


# ---------------------------------------------------------------------------
# Validation of labelling invariants
# ---------------------------------------------------------------------------
def _zones(record: dict) -> dict[str, str]:
    return {f: classify_zone(f, record[f], record["orbit_phase"]) for f in TELEMETRY_FIELDS}


def _validate_record(record: dict) -> None:
    """Assert the ground-truth label is consistent with the limit zones."""
    zones = _zones(record)
    n_red = sum(z == "RED" for z in zones.values())
    n_yellow = sum(z == "YELLOW" for z in zones.values())
    n_missing = sum(z == "MISSING" for z in zones.values())
    label = record["ground_truth_severity"]
    scenario = record["scenario"]
    pid = record["pass_id"]

    if label == "CRITICAL":
        assert n_red >= 1, f"{pid}: CRITICAL without a red breach"
        return
    assert n_red == 0, f"{pid}: {label} pass has a red breach {zones}"

    if scenario in ("nominal_sunlight", "nominal_eclipse", "nominal_resolved_note", "watch_note_concern"):
        assert n_yellow == 0 and n_missing == 0, f"{pid}: {scenario} must be fully green {zones}"
    elif scenario == "watch_soft_limit":
        assert n_yellow == 1 and n_missing == 0, f"{pid}: soft-limit scenario needs exactly 1 yellow {zones}"
    elif scenario == "watch_degraded_data":
        assert n_missing >= 1, f"{pid}: degraded-data scenario needs a missing field"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def _assign_stratified_split(rng: np.random.Generator, records: list[dict]) -> None:
    """70/30 train/test split, stratified by ground-truth severity."""
    for severity in SEVERITY_LEVELS:
        idx = [i for i, r in enumerate(records) if r["ground_truth_severity"] == severity]
        order = rng.permutation(len(idx))
        n_train = int(round(TRAIN_FRACTION * len(idx)))
        for rank, j in enumerate(order):
            records[idx[j]]["split"] = "train" if rank < n_train else "test"


def generate_showcase_passes(start: datetime) -> list[dict]:
    """The 6 curated passes, timestamped after the historical archive."""
    out = []
    for order, spec in enumerate(SHOWCASE_PASSES, start=1):
        ts = start + timedelta(minutes=97 * order)
        record = {f: spec.get(f) for f in TELEMETRY_FIELDS}
        record.update({
            "pass_id": spec["pass_id"],
            "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "orbit_phase": spec["orbit_phase"],
            "elevation_deg": spec["elevation_deg"],
            "pass_duration_sec": spec["pass_duration_sec"],
            "operator_note": spec["operator_note"],
            "is_showcase": True,
            "showcase_order": order,
            "showcase_title": spec["showcase_title"],
            "showcase_description": spec["showcase_description"],
            "expected_behavior": spec["expected_behavior"],
            "scenario": "showcase",
            "fault_mode": spec["fault_mode"],
            "ground_truth_severity": spec["ground_truth_severity"],
            "note_intent": spec["note_intent"],
            "split": "showcase",
        })
        out.append(_round_record(record))
    return out


def generate_dataset(seed: int = SEED) -> list[dict]:
    """
    Generate the full dataset: 200 historical passes followed by 6 showcase passes.
    Deterministic for a given seed.
    """
    if sum(SCENARIO_COUNTS.values()) != N_HISTORICAL:
        raise AssertionError("SCENARIO_COUNTS must sum to N_HISTORICAL")

    rng = np.random.default_rng(seed)
    scenarios = [name for name, n in SCENARIO_COUNTS.items() for _ in range(n)]
    scenarios = [scenarios[i] for i in rng.permutation(len(scenarios))]

    records: list[dict] = []
    ts = HISTORY_START
    for i, scenario in enumerate(scenarios, start=1):
        ts = ts + timedelta(minutes=int(rng.integers(95, 720)))  # next station contact
        records.append(_generate_historical_pass(rng, i, scenario, ts))

    _assign_stratified_split(rng, records)
    records.extend(generate_showcase_passes(ts))

    for r in records:
        _validate_record(r)
    return records


def dataset_to_dataframe(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame.from_records(records)


def summarize(records: list[dict]) -> str:
    df = dataset_to_dataframe(records)
    hist = df[~df["is_showcase"]]
    lines = [
        f"Total passes: {len(df)}  (historical={len(hist)}, showcase={int(df['is_showcase'].sum())})",
        "",
        "Ground truth x split (historical):",
        pd.crosstab(hist["ground_truth_severity"], hist["split"]).reindex(list(SEVERITY_LEVELS)).to_string(),
        "",
        "Orbit phase (historical):",
        hist["orbit_phase"].value_counts().to_string(),
        "",
        "Note intent (historical):",
        hist["note_intent"].value_counts().to_string(),
        "",
        "Missing values per field:",
        df[list(TELEMETRY_FIELDS)].isna().sum().to_string(),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic LEO pass dataset.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()

    records = generate_dataset(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "passes.csv"
    dataset_to_dataframe(records).to_csv(csv_path, index=False)
    print(summarize(records))
    print(f"\nWrote {len(records)} passes to {csv_path}")
    # Sanity check on context baselines, for the interview walkthrough:
    df = dataset_to_dataframe(records)
    nominal = df[(df["ground_truth_severity"] == "NOMINAL") & (~df["is_showcase"])]
    print("\nMean battery voltage on NOMINAL passes by phase:")
    print(nominal.groupby("orbit_phase")["battery_voltage_v"].mean().round(2).to_string())
    print("Expected bands:",
          {ph: get_nominal_range("battery_voltage_v", ph) for ph in ("SUNLIGHT", "ECLIPSE")})


if __name__ == "__main__":
    main()
