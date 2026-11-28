"""
engine.py — The 4-Layer Hybrid Health Engine.

  Layer 1  Deterministic hard operational limits (OOL guardrails)
  Layer 2  Context-aware statistical + ML anomaly scorer
           (context-conditioned z-scores + IsolationForest)
  Layer 3  Transparent operator-note analyzer
           (aerospace lexicon + windowed negation/resolution + TF-IDF/LogReg)
  Layer 4  Multimodal fusion, 4-level severity scheme, confidence & uncertainty

Design rule: every number that leaves this module can be traced to a named
constant or a formula in this file. Nothing is learned that cannot be printed.

Usage:
    engine = HealthEngine().fit(train_passes)
    result = engine.assess(pass_record)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from schema import (
    LOW_ELEVATION_DEG,
    NOTE_INTENTS,
    ORBIT_PHASES,
    PARAMETER_SPECS,
    SEVERITY_LEVELS,
    SEVERITY_RANK,
    SHORT_PASS_SEC,
    SUBSYSTEMS,
    TELEMETRY_FIELDS,
    classify_zone,
    get_limits,
    get_nominal_range,
)

ENGINE_VERSION = "1.0.0"
RANDOM_STATE = 42
IF_N_ESTIMATORS = 300

SEVERITY_DISPLAY = {
    "NOMINAL": "NOMINAL",
    "WATCH": "WATCH",
    "ACTION_REQUIRED": "ACTION REQUIRED",
    "CRITICAL": "CRITICAL",
}

# ===========================================================================
# LAYER 2 constants — context-aware anomaly scoring
# ===========================================================================
# Which direction of deviation is harmful for each parameter. A very LOW
# pointing error is good news, so it must never raise risk.
RISK_DIRECTION: dict[str, dict[str, str]] = {
    "battery_voltage_v": {"SUNLIGHT": "both", "ECLIPSE": "both"},
    "bus_current_a": {"SUNLIGHT": "high", "ECLIPSE": "high"},
    "solar_array_power_w": {"SUNLIGHT": "low", "ECLIPSE": "high"},
    "battery_temp_c": {"SUNLIGHT": "both", "ECLIPSE": "both"},
    "transceiver_temp_c": {"SUNLIGHT": "high", "ECLIPSE": "high"},
    "downlink_snr_db": {"SUNLIGHT": "low", "ECLIPSE": "low"},
    "packet_loss_pct": {"SUNLIGHT": "high", "ECLIPSE": "high"},
    "pointing_error_deg": {"SUNLIGHT": "high", "ECLIPSE": "high"},
    "reaction_wheel_rpm": {"SUNLIGHT": "high", "ECLIPSE": "high"},
}

# Standard deviation floor = (nominal band width) / STD_FLOOR_DIVISOR.
# Stops a very tight training distribution from turning a harmless 0.1 V
# wobble into a "5-sigma" event.
STD_FLOOR_DIVISOR = 4.0
SNR_RESIDUAL_STD_FLOOR_DB = 1.0

# A parameter is "elevated" when its harmful-direction z-score reaches this.
Z_ELEVATED = 2.5
# Per-parameter risk ramps linearly from 0 at Z_RISK_START to 1 at Z_RISK_FULL.
Z_RISK_START = 2.0
Z_RISK_FULL = 5.0
# Weight of one fully-anomalous parameter inside the noisy-OR combination.
Z_PARAM_WEIGHT = 0.55
# Weight of the IsolationForest inside the telemetry noisy-OR.
IF_WEIGHT = 0.5
# Soft-limit (yellow) excursions guarantee at least this telemetry risk.
SOFT_LIMIT_RISK_FLOOR = 0.40

# ===========================================================================
# LAYER 3 constants — operator note lexicon
# ===========================================================================
# Categories:
#   FAULT      urgent fault cue                       (red highlight)
#   CAUTION    trend / degradation cue                (amber)
#   HEDGE      uncertainty / hedging cue              (amber)
#   BENIGN     routine, healthy wording               (green)
#   CONTEXT    planned / expected activity            (green, dampens risk in its sentence)
#   RESOLUTION issue cleared / explained              (green, dampens risk in its sentence)
LEXICON: dict[str, tuple[str, ...]] = {
    "FAULT": (
        "alarm", "alarming", "critical", "failure", "failing", "failed", "collapsed",
        "collapsing", "thermal runaway", "runaway", "overheating", "overtemperature",
        "tumbling", "saturated", "lost lock", "carrier lost", "could not reacquire",
        "lost", "short circuit", "overcurrent", "undervoltage", "overspeed",
        "safe mode", "urgent", "shutdown", "fault", "load shedding", "dropping fast",
        "rising rapidly", "unusable", "severe", "massive", "power deficit",
        "outside tolerance", "control lost",
    ),
    "CAUTION": (
        "thermal creep", "creep", "creeping", "trending upward", "trending down",
        "trending", "drift", "drifting", "degradation", "degrading", "degraded",
        "elevated", "higher than usual", "lower than usual", "higher than expected",
        "lower than predicted", "below prediction", "warmer than usual", "weaker than usual",
        "a bit higher", "slightly lower", "unstable", "rising", "sluggish",
        "oscillation", "jitter", "wobble", "spike", "spikes", "dropouts", "frame drops",
        "packet loss", "crc errors", "momentum building", "bearing friction",
        "unusual", "concern", "anomaly", "worth a closer look", "watching", "issue",
        "frames missing", "flicker", "noisy", "odd", "warm spot",
    ),
    "HEDGE": (
        "unsure", "not sure", "maybe", "possibly", "possible", "unclear", "cannot tell",
        "hard to say", "intermittent", "partial lock", "partial", "incomplete",
        "seem", "seems", "suspect", "suspected", "cannot confirm", "need another pass",
        "inconsistent", "looked odd", "might", "could be", "uncertain", "too short",
    ),
    "BENIGN": (
        "nominal", "all subsystems nominal", "routine", "normal", "normally", "healthy",
        "stable", "steady", "clean", "clean lock", "no concerns", "no anomalies",
        "nothing to report", "uneventful", "good pass", "look okay", "okay", "green",
        "power positive", "successfully", "complete", "completed", "within expected",
        "not a concern", "no concern", "no further action", "no real eps issue",
    ),
    "CONTEXT": (
        "as planned", "planned", "as scheduled", "scheduled", "heater test", "test",
        "checkout", "calibration", "as expected", "expected", "the expected",
        "as predicted", "predicted profile", "predicted envelope", "predicted depth",
        "depth of discharge", "depth-of-discharge", "on discharge", "eclipse",
        "desaturation sequence", "momentum dump", "payload power-on",
    ),
    "RESOLUTION": (
        "cleared", "resolved", "recovered", "back to nominal", "back to normal",
        "returning to nominal", "back toward nominal", "trending back", "settled",
        "corrected", "not repeated", "not present", "traced to", "sensor glitch",
        "closing the item", "was a", "ground antenna mispointing", "rain fade",
        "ground modem resync", "ground tracking",
    ),
}
RISK_CATEGORIES = ("FAULT", "CAUTION", "HEDGE")
TERM_WEIGHTS = {"FAULT": 1.6, "CAUTION": 0.55, "HEDGE": 0.25}

NEGATION_CUES = frozenset({
    "no", "not", "never", "without", "none", "nothing", "isn't", "wasn't", "aren't",
    "didn't", "doesn't", "don't", "zero", "nor",
})
NEGATION_WINDOW_TOKENS = 4          # look this many tokens back for a negation cue
# Negation scope ends at a comma/colon or a contrastive conjunction:
# "nothing alarming yet but worth a closer look" -> "worth a closer look" is NOT negated.
_SCOPE_BREAK = re.compile(r"[,:]|\b(?:but|however|yet|although|though|whereas)\b")
RESOLUTION_DAMPING = 0.25           # risk terms in a "cleared/resolved" sentence
CONTEXT_DAMPING = 0.35              # risk terms in a "planned/expected" sentence

SUBSYSTEM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "EPS": ("battery voltage", "voltage", "bus", "current", "solar", "array", "power",
            "charge", "undervoltage", "overcurrent", "load", "discharge", "eps", "battery"),
    "THERMAL": ("temp", "temps", "temperature", "thermal", "heater", "heaters", "overheating",
                "warm", "warmer", "hot", "cold", "thermistor", "overtemperature", "runaway"),
    "COMMS": ("snr", "link", "lock", "packet", "frame", "frames", "crc", "downlink",
              "carrier", "transponder", "modem", "signal", "comms", "dropouts"),
    "ADCS": ("attitude", "pointing", "wheel", "wheels", "jitter", "tumbling", "slew",
             "momentum", "wobble", "oscillation", "desaturation", "adcs"),
}

# Risk value of each note intent, used to turn LogReg class probabilities
# into one expected-risk number:  ml_risk = sum_k P(intent_k) * value_k
INTENT_RISK_VALUE = {
    "NOMINAL": 0.02, "RESOLVED": 0.08, "UNCERTAIN": 0.45, "CAUTION": 0.60, "FAULT": 0.95,
}
LEXICON_BLEND = 0.6                 # note_risk = 0.6 * lexicon + 0.4 * ML

# ===========================================================================
# LAYER 4 constants — fusion, severity and confidence
# ===========================================================================
# Noisy-OR fusion: R = 1 - (1 - w_t*T)(1 - w_n*N)
# "Probability that at least one evidence source is signalling a real problem."
# Telemetry is weighted higher than free-text operator notes.
FUSION_W_TELEMETRY = 0.90
FUSION_W_NOTE = 0.60

THRESHOLD_WATCH = 0.30
THRESHOLD_ACTION = 0.55
THRESHOLD_CRITICAL = 0.85
SEVERITY_THRESHOLDS = (THRESHOLD_WATCH, THRESHOLD_ACTION, THRESHOLD_CRITICAL)

NOTE_FAULT_LEVEL = 0.70             # note risk that counts as an explicit fault report
NOTE_CONCERN_LEVEL = 0.35           # note risk that counts as a concern
AMBIGUITY_WATCH_FLOOR = 0.50        # ambiguity that forbids calling a pass NOMINAL
BENIGN_DISCOUNT_MAX = 0.65          # max telemetry-risk discount from operator explanation

CONFIDENCE_BASE = 97.0
CONFIDENCE_MIN, CONFIDENCE_MAX = 15.0, 99.0
HARD_LIMIT_CONFIDENCE = 97.0
LOW_CONFIDENCE_THRESHOLD = 70.0
# Penalties (percentage points)
PEN_DISAGREEMENT_MAX = 40.0         # cross-modal disagreement
DISAGREEMENT_FREE = 0.15            # |T - N| below this costs nothing
DISAGREEMENT_FULL = 0.65            # |T - N| at/above this costs the max
PEN_BOUNDARY_MAX = 22.0             # fused risk sitting on a severity threshold
BOUNDARY_WINDOW = 0.08
PEN_MISSING_FIELD = 12.0
PEN_MISSING_MAX = 30.0
PEN_LOW_ELEVATION = 8.0
PEN_SHORT_PASS = 6.0
PEN_NEAR_LIMIT = 6.0                # per parameter within 5% of a soft limit
NEAR_LIMIT_FRACTION = 0.05
PEN_AMBIGUITY_MAX = 25.0
PEN_NO_NOTE = 5.0


# ===========================================================================
# Helpers
# ===========================================================================
def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _clip01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


def _r(x: Optional[float], nd: int = 3) -> Optional[float]:
    return None if x is None else float(round(float(x), nd))


def _fmt(param: str, value: float) -> str:
    d = PARAMETER_SPECS[param]["decimals"]
    return f"{value:.{d}f}" if d > 0 else f"{value:.0f}"


def _normalize_pass(record: dict) -> dict:
    """Validate and coerce one pass (from DB or from the live simulator)."""
    phase = str(record.get("orbit_phase", "")).upper()
    if phase not in ORBIT_PHASES:
        raise ValueError(f"orbit_phase must be one of {ORBIT_PHASES}")
    out = {
        "pass_id": record.get("pass_id") or "LIVE-SIM",
        "orbit_phase": phase,
        "elevation_deg": None if _is_missing(record.get("elevation_deg")) else float(record["elevation_deg"]),
        "pass_duration_sec": None if _is_missing(record.get("pass_duration_sec")) else float(record["pass_duration_sec"]),
        "operator_note": (record.get("operator_note") or "").strip(),
    }
    for f in TELEMETRY_FIELDS:
        v = record.get(f)
        out[f] = None if _is_missing(v) else float(v)
    return out


# ===========================================================================
# LAYER 1 — Hard operational limits
# ===========================================================================
def check_limits(p: dict) -> dict:
    """
    Compare every parameter against its context's soft and hard limits.
    Any hard (red) breach -> override = True. Pure rules, no learning.
    """
    phase = p["orbit_phase"]
    breaches, soft_warnings, missing = [], [], []
    for f in TELEMETRY_FIELDS:
        value = p[f]
        zone = classify_zone(f, value, phase)
        spec = PARAMETER_SPECS[f]
        if zone == "MISSING":
            missing.append(f)
            continue
        if zone in ("RED", "YELLOW"):
            lim = get_limits(f, phase)
            prefix = "red" if zone == "RED" else "yellow"
            low, high = lim[f"{prefix}_low"], lim[f"{prefix}_high"]
            if low is not None and value < low:
                side, limit = "LOW", low
            else:
                side, limit = "HIGH", high
            item = {
                "parameter": f,
                "label": spec["label"],
                "subsystem": spec["subsystem"],
                "unit": spec["unit"],
                "value": value,
                "limit": limit,
                "side": side,
                "limit_type": "HARD_RED" if zone == "RED" else "SOFT_YELLOW",
                "message": (
                    f"{spec['label']} {_fmt(f, value)} {spec['unit']} "
                    f"{'below' if side == 'LOW' else 'above'} "
                    f"{'hard red' if zone == 'RED' else 'soft yellow'} limit "
                    f"{_fmt(f, limit)} {spec['unit']} ({phase.lower()})"
                ),
            }
            (breaches if zone == "RED" else soft_warnings).append(item)

    override = len(breaches) > 0
    if override:
        status, summary = "BREACH", f"{len(breaches)} HARD RED limit breach(es): " + "; ".join(b["message"] for b in breaches)
    elif soft_warnings:
        status, summary = "SOFT_WARNING", f"{len(soft_warnings)} soft limit excursion(s): " + "; ".join(w["message"] for w in soft_warnings)
    else:
        status, summary = "CLEAR", "All received parameters inside soft and hard limits."
    return {
        "status": status,
        "override": override,
        "breaches": breaches,
        "soft_warnings": soft_warnings,
        "missing_fields": missing,
        "summary": summary,
    }


# ===========================================================================
# LAYER 2 — Context-aware statistical + ML scorer
# ===========================================================================
@dataclass
class Baseline:
    mean: float
    std: float          # effective std (after floor)
    raw_std: float
    n: int


class TelemetryScorer:
    """
    Context-conditioned z-scores + IsolationForest.

    Baselines are learned from NOMINAL passes of the training split, separately
    for SUNLIGHT and ECLIPSE, so a normal eclipse voltage dip has z ~ 0.
    SNR is additionally conditioned on elevation: expected SNR = a + b*sin(el),
    because a low pass legitimately has a weaker link.
    """

    def __init__(self) -> None:
        self.baselines: dict[str, dict[str, Baseline]] = {}
        self.snr_model: dict[str, float] = {}
        self.iforest: Optional[IsolationForest] = None
        self.if_ref: dict[str, float] = {}
        self.n_train = 0

    # ---------------- fitting ----------------
    def fit(self, nominal_passes: list[dict]) -> "TelemetryScorer":
        if len(nominal_passes) < 20:
            raise ValueError("need at least 20 nominal passes to fit baselines")
        self.n_train = len(nominal_passes)

        for phase in ORBIT_PHASES:
            rows = [p for p in nominal_passes if p["orbit_phase"] == phase]
            if len(rows) < 8:
                raise ValueError(f"need at least 8 nominal {phase} passes")
            self.baselines[phase] = {}
            for f in TELEMETRY_FIELDS:
                vals = np.array([p[f] for p in rows if not _is_missing(p[f])], dtype=float)
                lo, hi = get_nominal_range(f, phase)
                raw_std = float(vals.std(ddof=1))
                self.baselines[phase][f] = Baseline(
                    mean=float(vals.mean()),
                    std=max(raw_std, (hi - lo) / STD_FLOOR_DIVISOR),
                    raw_std=raw_std,
                    n=int(vals.size),
                )

        # Elevation-conditioned SNR: least squares on sin(elevation).
        pts = [(math.sin(math.radians(p["elevation_deg"])), p["downlink_snr_db"])
               for p in nominal_passes if not _is_missing(p["downlink_snr_db"])]
        x = np.array([a for a, _ in pts])
        y = np.array([b for _, b in pts])
        b, a = np.polyfit(x, y, 1)
        resid = y - (a + b * x)
        self.snr_model = {
            "intercept": float(a),
            "slope_per_sin_el": float(b),
            "residual_std": max(float(resid.std(ddof=2)), SNR_RESIDUAL_STD_FLOOR_DB),
        }

        # IsolationForest on the signed, context-normalized z-vector.
        X = np.array([self._z_vector(p) for p in nominal_passes])
        self.iforest = IsolationForest(
            n_estimators=IF_N_ESTIMATORS, contamination="auto", random_state=RANDOM_STATE
        ).fit(X)
        s = -self.iforest.score_samples(X)         # higher = more anomalous
        self.if_ref = {
            "p50": float(np.percentile(s, 50)),
            "p95": float(np.percentile(s, 95)),
            "max": float(s.max()),
        }
        return self

    # ---------------- z-scores ----------------
    def expected_value(self, f: str, p: dict) -> float:
        if f == "downlink_snr_db" and p.get("elevation_deg") is not None:
            m = self.snr_model
            return m["intercept"] + m["slope_per_sin_el"] * math.sin(math.radians(p["elevation_deg"]))
        return self.baselines[p["orbit_phase"]][f].mean

    def expected_std(self, f: str, p: dict) -> float:
        if f == "downlink_snr_db" and p.get("elevation_deg") is not None:
            return self.snr_model["residual_std"]
        return self.baselines[p["orbit_phase"]][f].std

    def z_score(self, f: str, p: dict) -> Optional[float]:
        if _is_missing(p[f]):
            return None
        return (p[f] - self.expected_value(f, p)) / self.expected_std(f, p)

    @staticmethod
    def directional(f: str, z: Optional[float], phase: str) -> float:
        """Keep only the harmful direction of the deviation."""
        if z is None:
            return 0.0
        d = RISK_DIRECTION[f][phase]
        if d == "high":
            return max(z, 0.0)
        if d == "low":
            return max(-z, 0.0)
        return abs(z)

    def _z_vector(self, p: dict) -> list[float]:
        """Signed z for every field; missing -> 0 (= "assume typical"), flagged elsewhere."""
        return [0.0 if (z := self.z_score(f, p)) is None else float(np.clip(z, -10, 10))
                for f in TELEMETRY_FIELDS]

    # ---------------- scoring ----------------
    def score(self, p: dict, layer1: dict) -> dict:
        phase = p["orbit_phase"]
        params = []
        for f in TELEMETRY_FIELDS:
            spec = PARAMETER_SPECS[f]
            z = self.z_score(f, p)
            dz = self.directional(f, z, phase)
            r = _clip01((dz - Z_RISK_START) / (Z_RISK_FULL - Z_RISK_START))
            params.append({
                "parameter": f,
                "label": spec["label"],
                "unit": spec["unit"],
                "subsystem": spec["subsystem"],
                "value": p[f],
                "zone": classify_zone(f, p[f], phase),
                "z_score": _r(z, 2),
                "directional_z": _r(dz, 2),
                "param_risk": _r(r, 3),
                "elevated": dz >= Z_ELEVATED,
                "expected": _r(self.expected_value(f, p), 3),
                "expected_std": _r(self.expected_std(f, p), 3),
                "nominal_range": list(get_nominal_range(f, phase)),
                "limits": get_limits(f, phase),
                "display_range": list(spec["display_range"]),
                "risk_direction": RISK_DIRECTION[f][phase],
                "decimals": spec["decimals"],
            })

        # (a) z-score component: noisy-OR over per-parameter risks
        prod = 1.0
        for item in params:
            prod *= 1.0 - Z_PARAM_WEIGHT * item["param_risk"]
        z_risk = 1.0 - prod

        # (b) IsolationForest component (multivariate correlation)
        x = np.array([self._z_vector(p)])
        s = float(-self.iforest.score_samples(x)[0])
        span = max(self.if_ref["max"] - self.if_ref["p95"], 1e-6) * 2.0
        if_risk = _clip01((s - self.if_ref["p95"]) / span)

        # (c) telemetry risk: noisy-OR of both, floored by soft-limit excursions
        t_risk = 1.0 - (1.0 - z_risk) * (1.0 - IF_WEIGHT * if_risk)
        soft_floor_applied = bool(layer1["soft_warnings"]) and t_risk < SOFT_LIMIT_RISK_FLOOR
        if layer1["soft_warnings"]:
            t_risk = max(t_risk, SOFT_LIMIT_RISK_FLOOR)

        elevated = [i for i in params if i["elevated"]]
        top = sorted(params, key=lambda i: i["directional_z"] or 0.0, reverse=True)[:3]
        top3 = [{
            "parameter": i["parameter"], "label": i["label"], "subsystem": i["subsystem"],
            "value": i["value"], "unit": i["unit"], "z_score": i["z_score"],
            "directional_z": i["directional_z"], "nominal_range": i["nominal_range"],
            "expected": i["expected"],
        } for i in top if (i["directional_z"] or 0) > 0]

        if elevated:
            summary = (f"{len(elevated)} parameter(s) elevated vs {phase.lower()} baseline "
                       f"(|z| >= {Z_ELEVATED}): " + ", ".join(
                           f"{i['label']} z={i['z_score']:+.1f}" for i in elevated))
        else:
            summary = f"All parameters within {Z_ELEVATED} sigma of the {phase.lower()} baseline."
        return {
            "telemetry_risk_score": _r(t_risk),
            "z_component": _r(z_risk),
            "isolation_forest_component": _r(if_risk),
            "isolation_forest_raw_score": _r(s, 4),
            "isolation_forest_reference": {k: _r(v, 4) for k, v in self.if_ref.items()},
            "soft_limit_floor_applied": soft_floor_applied,
            "elevated_parameters": [i["parameter"] for i in elevated],
            "elevated_subsystems": sorted({i["subsystem"] for i in elevated}),
            "top_contributors": top3,
            "parameters": params,
            "context": phase,
            "summary": summary,
        }

    def describe(self) -> dict:
        return {
            "trained_on_nominal_passes": self.n_train,
            "baselines": {
                ph: {f: {"mean": _r(b.mean, 3), "std": _r(b.std, 3), "raw_std": _r(b.raw_std, 3), "n": b.n}
                     for f, b in fb.items()}
                for ph, fb in self.baselines.items()
            },
            "snr_model": {k: _r(v, 3) for k, v in self.snr_model.items()},
            "isolation_forest": {"n_estimators": IF_N_ESTIMATORS, "features": list(TELEMETRY_FIELDS),
                                 "reference_scores": {k: _r(v, 4) for k, v in self.if_ref.items()}},
        }


# ===========================================================================
# LAYER 3 — Operator note analyzer
# ===========================================================================
def _phrase_regex(phrase: str) -> re.Pattern:
    body = r"\s+".join(re.escape(w) for w in phrase.split())
    return re.compile(r"(?<![\w-])" + body + r"(?![\w-])")


# Longest phrases first so "thermal runaway" wins over "runaway".
_LEXICON_PATTERNS: list[tuple[str, str, re.Pattern]] = sorted(
    [(phrase, cat, _phrase_regex(phrase)) for cat, phrases in LEXICON.items() for phrase in phrases],
    key=lambda t: len(t[0]),
    reverse=True,
)
_SUBSYSTEM_PATTERNS = {s: [_phrase_regex(k) for k in kws] for s, kws in SUBSYSTEM_KEYWORDS.items()}
_SENTENCE_SPLIT = re.compile(r"[^.!?;]+[.!?;]?")
_TOKEN = re.compile(r"[a-z0-9']+")


class NoteAnalyzer:
    """
    Deterministic lexicon analysis blended with a TF-IDF + Logistic Regression
    intent classifier trained on the synthetic note corpus.
    """

    def __init__(self) -> None:
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.clf: Optional[LogisticRegression] = None
        self.classes: list[str] = []
        self.n_train = 0

    def fit(self, notes: list[str], intents: list[str]) -> "NoteAnalyzer":
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)
        X = self.vectorizer.fit_transform(notes)
        self.clf = LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced",
                                      random_state=RANDOM_STATE)
        self.clf.fit(X, intents)
        self.classes = list(self.clf.classes_)
        self.n_train = len(notes)
        return self

    # ---------------- lexicon ----------------
    @staticmethod
    def _match_lexicon(text: str) -> list[dict]:
        """Non-overlapping longest-first lexicon matches with char spans."""
        lower = text.lower()
        taken = np.zeros(len(lower), dtype=bool)
        matches = []
        for phrase, cat, pat in _LEXICON_PATTERNS:
            for m in pat.finditer(lower):
                s, e = m.start(), m.end()
                if taken[s:e].any():
                    continue
                taken[s:e] = True
                matches.append({"start": s, "end": e, "text": text[s:e], "category": cat})
        matches.sort(key=lambda m: m["start"])
        return matches

    @staticmethod
    def _negated(lower: str, sent_start: int, match_start: int) -> Optional[str]:
        """Negation cue within NEGATION_WINDOW_TOKENS tokens before the term, same sentence."""
        preceding = lower[sent_start:match_start]
        breaks = list(_SCOPE_BREAK.finditer(preceding))
        if breaks:
            preceding = preceding[breaks[-1].end():]
        window = _TOKEN.findall(preceding)[-NEGATION_WINDOW_TOKENS:]
        for tok in reversed(window):
            if tok in NEGATION_CUES or tok.endswith("n't"):
                return tok
        return None

    def _lexicon_analysis(self, text: str) -> dict:
        lower = text.lower()
        matches = self._match_lexicon(text)
        sentences = [(m.start(), m.end()) for m in _SENTENCE_SPLIT.finditer(text) if m.group().strip()]

        def sentence_of(pos: int) -> tuple[int, int]:
            for s, e in sentences:
                if s <= pos < e:
                    return s, e
            return 0, len(text)

        risk_sum = 0.0
        hedge_weight = 0.0
        n_resolution = sum(m["category"] == "RESOLUTION" for m in matches)
        n_context = sum(m["category"] == "CONTEXT" for m in matches)
        n_benign = sum(m["category"] == "BENIGN" for m in matches)
        live_fault = False
        out = []
        for m in matches:
            cat = m["category"]
            s0, s1 = sentence_of(m["start"])
            in_sentence = [o for o in matches if s0 <= o["start"] < s1]
            item = {**m, "tag": cat, "weight": 0.0, "factor": 1.0, "reason": ""}
            if cat in RISK_CATEGORIES:
                neg = self._negated(lower, s0, m["start"])
                if neg:
                    item.update(tag="NEGATED", factor=0.0, reason=f"negated by '{neg}'")
                elif any(o["category"] == "RESOLUTION" for o in in_sentence):
                    item.update(tag="DAMPENED", factor=RESOLUTION_DAMPING,
                                reason="same sentence reports the issue resolved")
                elif any(o["category"] == "CONTEXT" for o in in_sentence):
                    item.update(tag="DAMPENED", factor=CONTEXT_DAMPING,
                                reason="same sentence describes planned/expected activity")
                item["weight"] = round(TERM_WEIGHTS[cat] * item["factor"], 3)
                risk_sum += item["weight"]
                if cat == "HEDGE":
                    hedge_weight += item["factor"]
                if cat == "FAULT" and item["factor"] == 1.0:
                    live_fault = True
            out.append(item)

        lexicon_risk = 1.0 - math.exp(-risk_sum)
        ambiguity = 1.0 - math.exp(-0.6 * hedge_weight)
        if live_fault and n_benign > 0:
            ambiguity += 0.15   # contradictory wording in one note
        benign_explanation = _clip01(0.5 * n_resolution + 0.4 * n_context)
        return {
            "matches": out,
            "lexicon_risk": _clip01(lexicon_risk),
            "lexicon_ambiguity": _clip01(ambiguity),
            "risk_points": round(risk_sum, 3),
            "benign_explanation": benign_explanation,
            "counts": {c: sum(m["category"] == c for m in matches) for c in LEXICON},
            "negated_terms": sum(i["tag"] == "NEGATED" for i in out),
            "dampened_terms": sum(i["tag"] == "DAMPENED" for i in out),
        }

    @staticmethod
    def _subsystems(text: str) -> list[str]:
        lower = text.lower()
        return [s for s in SUBSYSTEMS if any(p.search(lower) for p in _SUBSYSTEM_PATTERNS[s])]

    def _ml_analysis(self, text: str) -> dict:
        X = self.vectorizer.transform([text])
        probs = self.clf.predict_proba(X)[0]
        p = {c: float(v) for c, v in zip(self.classes, probs)}
        predicted = max(p, key=p.get)
        ml_risk = sum(p.get(c, 0.0) * INTENT_RISK_VALUE[c] for c in NOTE_INTENTS)
        # Top n-grams pushing toward the predicted class: tfidf_value * coefficient
        k = self.classes.index(predicted)
        coefs = self.clf.coef_[k] if self.clf.coef_.shape[0] > 1 else self.clf.coef_[0]
        names = self.vectorizer.get_feature_names_out()
        row = X.tocoo()
        contrib = sorted(((names[j], float(v * coefs[j])) for j, v in zip(row.col, row.data)),
                         key=lambda t: t[1], reverse=True)[:5]
        return {
            "intent_probabilities": {c: _r(v, 3) for c, v in p.items()},
            "predicted_intent": predicted,
            "ml_risk": _clip01(ml_risk),
            "top_ngrams": [{"ngram": n, "contribution": _r(c, 3)} for n, c in contrib if c > 0],
        }

    def analyze(self, text: str) -> dict:
        if not text:
            return {
                "note_present": False, "note_risk_score": 0.0, "note_ambiguity_score": 0.0,
                "lexicon_risk": 0.0, "ml_risk": 0.0, "detected_subsystems": [],
                "matched_phrases": [], "benign_explanation": 0.0,
                "ml": None, "counts": {}, "negated_terms": 0, "dampened_terms": 0,
                "summary": "No operator note provided.",
            }
        lex = self._lexicon_analysis(text)
        ml = self._ml_analysis(text)
        note_risk = LEXICON_BLEND * lex["lexicon_risk"] + (1 - LEXICON_BLEND) * ml["ml_risk"]
        ambiguity = 0.6 * lex["lexicon_ambiguity"] + 0.4 * ml["intent_probabilities"].get("UNCERTAIN", 0.0)
        subsystems = self._subsystems(text)
        parts = [f"Intent ~ {ml['predicted_intent']} (p={ml['intent_probabilities'][ml['predicted_intent']]:.2f})"]
        if lex["counts"]["FAULT"]:
            parts.append(f"{lex['counts']['FAULT']} fault cue(s)")
        if lex["counts"]["CAUTION"]:
            parts.append(f"{lex['counts']['CAUTION']} caution cue(s)")
        if lex["counts"]["HEDGE"]:
            parts.append(f"{lex['counts']['HEDGE']} hedge(s)")
        if lex["negated_terms"] or lex["dampened_terms"]:
            parts.append(f"{lex['negated_terms']} negated / {lex['dampened_terms']} dampened by context")
        return {
            "note_present": True,
            "note_risk_score": _r(_clip01(note_risk)),
            "note_ambiguity_score": _r(_clip01(ambiguity)),
            "lexicon_risk": _r(lex["lexicon_risk"]),
            "ml_risk": _r(ml["ml_risk"]),
            "risk_points": lex["risk_points"],
            "benign_explanation": _r(lex["benign_explanation"]),
            "detected_subsystems": subsystems,
            "matched_phrases": lex["matches"],
            "counts": lex["counts"],
            "negated_terms": lex["negated_terms"],
            "dampened_terms": lex["dampened_terms"],
            "ml": ml,
            "summary": "; ".join(parts) + ".",
        }


# ===========================================================================
# LAYER 4 — Fusion, severity, confidence
# ===========================================================================
def _severity_from_risk(r: float) -> str:
    if r >= THRESHOLD_CRITICAL:
        return "CRITICAL"
    if r >= THRESHOLD_ACTION:
        return "ACTION_REQUIRED"
    if r >= THRESHOLD_WATCH:
        return "WATCH"
    return "NOMINAL"


def _cap(sev: str, ceiling: str) -> str:
    return sev if SEVERITY_RANK[sev] <= SEVERITY_RANK[ceiling] else ceiling


def _floor(sev: str, floor: str) -> str:
    return sev if SEVERITY_RANK[sev] >= SEVERITY_RANK[floor] else floor


def _near_limit_params(p: dict) -> list[str]:
    """Green parameters within NEAR_LIMIT_FRACTION of display span from a soft limit."""
    out = []
    for f in TELEMETRY_FIELDS:
        v = p[f]
        if v is None or classify_zone(f, v, p["orbit_phase"]) != "GREEN":
            continue
        lim = get_limits(f, p["orbit_phase"])
        lo, hi = PARAMETER_SPECS[f]["display_range"]
        tol = NEAR_LIMIT_FRACTION * (hi - lo)
        for key in ("yellow_low", "yellow_high"):
            if lim[key] is not None and abs(v - lim[key]) <= tol:
                out.append(f)
                break
    return out


def _names(params: list[str]) -> str:
    return ", ".join(PARAMETER_SPECS[f]["label"] for f in params)


def fuse(p: dict, l1: dict, l2: dict, l3: dict) -> dict:
    phase = p["orbit_phase"]
    T = float(l2["telemetry_risk_score"])
    N = float(l3["note_risk_score"])
    A = float(l3["note_ambiguity_score"])
    rules: list[str] = []
    reasons: list[str] = []
    penalties: list[dict] = []

    # ---------------------------------------------------------------- Hard override
    if l1["override"]:
        b0 = l1["breaches"][0]
        if N < NOTE_CONCERN_LEVEL:
            reasons.append("Note did not report Red Limit breach — operator note is calm while "
                           "telemetry is out of limits; guardrail decision stands.")
        if l1["missing_fields"]:
            reasons.append(f"Missing telemetry: {_names(l1['missing_fields'])}.")
        rules.append("LAYER 1 OVERRIDE: hard red limit breached -> CRITICAL (Layers 2 & 3 advisory only).")
        action = (f"IMMEDIATE: {b0['label']} {_fmt(b0['parameter'], b0['value'])} {b0['unit']} is beyond "
                  f"the hard limit {_fmt(b0['parameter'], b0['limit'])} {b0['unit']}. Notify the flight "
                  f"director, verify on redundant sensor, and prepare the safe-mode command sequence.")
        return {
            "severity": "CRITICAL",
            "fused_risk_score": 1.0,
            "telemetry_risk_effective": T,
            "confidence": HARD_LIMIT_CONFIDENCE,
            "confidence_breakdown": [{"factor": "Deterministic hard-limit rule", "penalty": 0.0,
                                      "detail": "Red OOL breaches are rule-based, not estimated."}],
            "uncertainty_flag": False,
            "uncertainty_reasons": reasons,
            "recommended_action": action,
            "rules_applied": rules,
            "base_severity": "CRITICAL",
            "summary": f"Hard-limit override: {b0['message']}.",
        }

    # ---------------------------------------------------------------- Operator explanation discount
    elevated_subs = set(l2["elevated_subsystems"])
    note_subs = set(l3["detected_subsystems"])
    E = float(l3["benign_explanation"])
    T_eff = T
    if E > 0 and N < NOTE_CONCERN_LEVEL and (elevated_subs & note_subs or not elevated_subs):
        discount = BENIGN_DISCOUNT_MAX * E
        T_eff = T * (1.0 - discount)
        if T - T_eff >= 0.02:
            rules.append(f"Operator note explains {', '.join(sorted(note_subs)) or 'the pass'} "
                         f"(planned/resolved context) -> telemetry risk discounted {discount:.0%}.")
            if l2["elevated_parameters"]:
                reasons.append(f"Elevated {_names(l2['elevated_parameters'])} attributed to planned/resolved "
                               f"activity per operator note: verify against the activity schedule.")

    # ---------------------------------------------------------------- Noisy-OR fusion
    R = 1.0 - (1.0 - FUSION_W_TELEMETRY * T_eff) * (1.0 - FUSION_W_NOTE * N)
    base = _severity_from_risk(R)
    sev = base
    n_elev = len(l2["elevated_parameters"])

    # Gate 1: ACTION/CRITICAL require corroborated, multi-signal evidence.
    corroborated = n_elev >= 2 or (n_elev >= 1 and N >= NOTE_FAULT_LEVEL) or len(l1["soft_warnings"]) >= 2
    if SEVERITY_RANK[sev] >= SEVERITY_RANK["ACTION_REQUIRED"] and not corroborated:
        sev = "WATCH"
        rules.append("Single-signal evidence only -> capped at WATCH (ACTION REQUIRED needs "
                     "multi-parameter degradation or telemetry + explicit fault report).")
    # Gate 2: non-hard-limit CRITICAL needs severe, multi-subsystem degradation.
    if sev == "CRITICAL" and not (n_elev >= 3 and len(elevated_subs) >= 2):
        sev = "ACTION_REQUIRED"
        rules.append("No hard-limit breach and fewer than 3 elevated parameters across 2 subsystems "
                     "-> capped at ACTION REQUIRED.")
    # Gate 3: degraded data (telemetry missing on a low/short pass) cannot justify
    # escalation on its own. Without a limit excursion or an explicit fault report,
    # hold at WATCH and ask for manual inspection: don't fake certainty either way.
    el, dur = p.get("elevation_deg"), p.get("pass_duration_sec")
    poor_geometry = (el is not None and el < LOW_ELEVATION_DEG) or (dur is not None and dur < SHORT_PASS_SEC)
    degraded = bool(l1["missing_fields"]) and poor_geometry
    if (degraded and SEVERITY_RANK[sev] > SEVERITY_RANK["WATCH"]
            and not l1["soft_warnings"] and N < NOTE_FAULT_LEVEL):
        sev = "WATCH"
        rules.append("Degraded data quality (missing telemetry on a low/short pass) and no limit "
                     "excursion -> held at WATCH pending manual inspection.")

    # Floors: things that forbid calling a pass NOMINAL.
    if l1["soft_warnings"] and sev == "NOMINAL":
        sev = "WATCH"
        rules.append("Soft limit exceeded -> at least WATCH.")
    if l1["missing_fields"] and sev == "NOMINAL":
        sev = "WATCH"
        rules.append("Telemetry incomplete -> cannot confirm NOMINAL, at least WATCH.")
    if A >= AMBIGUITY_WATCH_FLOOR and sev == "NOMINAL":
        sev = "WATCH"
        rules.append("Operator note is ambiguous -> at least WATCH.")

    # ---------------------------------------------------------------- Confidence
    def penalize(factor: str, pts: float, detail: str, reason: Optional[str] = None) -> None:
        if pts <= 0.05:
            return
        penalties.append({"factor": factor, "penalty": round(pts, 1), "detail": detail})
        if reason:
            reasons.append(reason)

    d = abs(T_eff - N)
    pen = PEN_DISAGREEMENT_MAX * _clip01((d - DISAGREEMENT_FREE) / (DISAGREEMENT_FULL - DISAGREEMENT_FREE))
    if T_eff < N:
        conflict = (f"Modality conflict: operator note signals concern (note risk {N:.2f}) but "
                    f"telemetry looks largely nominal (telemetry risk {T_eff:.2f}).")
    else:
        conflict = (f"Modality conflict: telemetry shows deviation (telemetry risk {T_eff:.2f}) but "
                    f"the operator note does not report it (note risk {N:.2f}).")
    penalize("Cross-modal disagreement", pen, f"|T - N| = {d:.2f}", conflict if pen >= 8 else None)

    dist = min(abs(R - t) for t in SEVERITY_THRESHOLDS)
    pen = PEN_BOUNDARY_MAX * _clip01(1.0 - dist / BOUNDARY_WINDOW)
    nearest = min(SEVERITY_THRESHOLDS, key=lambda t: abs(R - t))
    penalize("Decision-boundary proximity", pen, f"fused risk {R:.2f} is {dist:.2f} from threshold {nearest:.2f}",
             f"Borderline: fused risk {R:.2f} sits close to a severity threshold ({nearest:.2f})." if pen >= 8 else None)

    if l1["missing_fields"]:
        pen = min(PEN_MISSING_FIELD * len(l1["missing_fields"]), PEN_MISSING_MAX)
        penalize("Missing telemetry", pen, _names(l1["missing_fields"]),
                 f"Telemetry not received: {_names(l1['missing_fields'])}.")
    if el is not None and el < LOW_ELEVATION_DEG:
        penalize("Low elevation pass", PEN_LOW_ELEVATION, f"max elevation {el:.1f} deg",
                 f"Low elevation pass ({el:.1f} deg < {LOW_ELEVATION_DEG:.0f} deg): degraded link geometry.")
    if dur is not None and dur < SHORT_PASS_SEC:
        penalize("Short pass", PEN_SHORT_PASS, f"{dur:.0f} s",
                 f"Short pass ({dur:.0f} s): too few frames to confirm trends.")
    near = _near_limit_params(p)
    if near:
        penalize("Borderline parameters", PEN_NEAR_LIMIT * len(near), _names(near),
                 f"Borderline values close to soft limits: {_names(near)}.")
    if l3["note_present"]:
        pen = PEN_AMBIGUITY_MAX * A
        hedges = [m["text"] for m in l3["matched_phrases"] if m["category"] == "HEDGE" and m["tag"] != "NEGATED"]
        penalize("Note ambiguity", pen, f"ambiguity {A:.2f}",
                 (f"Operator note is hedged/ambiguous ({', '.join(repr(h) for h in hedges[:4])})."
                  if hedges and pen >= 6 else None))
    else:
        penalize("No operator note", PEN_NO_NOTE, "no human context available",
                 "No operator note: assessment relies on telemetry only.")

    confidence = CONFIDENCE_BASE - sum(x["penalty"] for x in penalties)
    confidence = float(min(max(confidence, CONFIDENCE_MIN), CONFIDENCE_MAX))
    uncertainty_flag = confidence < LOW_CONFIDENCE_THRESHOLD

    # ---------------------------------------------------------------- Recommended action
    action = _recommend(sev, p, l1, l2, l3, uncertainty_flag, T_eff, N)
    summary = (f"T={T:.2f}{f' (eff {T_eff:.2f})' if T_eff != T else ''}, N={N:.2f} -> "
               f"R = 1-(1-{FUSION_W_TELEMETRY}*T)(1-{FUSION_W_NOTE}*N) = {R:.2f} -> {SEVERITY_DISPLAY[base]}"
               + (f", adjusted to {SEVERITY_DISPLAY[sev]} by rules" if sev != base else ""))
    return {
        "severity": sev,
        "base_severity": base,
        "fused_risk_score": _r(R),
        "telemetry_risk_effective": _r(T_eff),
        "confidence": round(confidence, 1),
        "confidence_breakdown": penalties,
        "uncertainty_flag": uncertainty_flag,
        "uncertainty_reasons": reasons,
        "recommended_action": action,
        "rules_applied": rules,
        "summary": summary,
    }


def _recommend(sev: str, p: dict, l1: dict, l2: dict, l3: dict, low_conf: bool, T: float, N: float) -> str:
    subs = sorted(set(l2["elevated_subsystems"]) | {w["subsystem"] for w in l1["soft_warnings"]})
    if sev == "CRITICAL":
        return (f"IMMEDIATE ground intervention: severe multi-subsystem degradation ({', '.join(subs)}). "
                f"Notify the flight director and prepare the safe-mode command sequence.")
    if sev == "ACTION_REQUIRED":
        names = _names(l2["elevated_parameters"]) or "affected parameters"
        return (f"Schedule a health check of {'/'.join(subs) or 'the affected subsystem'} and notify the flight engineer "
                f"before the next contact. Trend {names} over the last passes.")
    if sev == "WATCH":
        review = " Low confidence: operator review required before closing." if low_conf else ""
        if l1["missing_fields"]:
            return (f"Manual inspection required: telemetry incomplete. Re-acquire "
                    f"{_names(l1['missing_fields'])} on the next pass and do not close this pass "
                    f"as nominal until reviewed.")
        if l1["soft_warnings"]:
            w = l1["soft_warnings"][0]
            return f"Monitor {w['label']} on the next pass: soft limit exceeded ({w['message']})." + review
        if N > T:
            subs_note = "/".join(l3["detected_subsystems"]) or "reported subsystem"
            return (f"Monitor {subs_note} on the next pass and cross-check the operator report against "
                    f"ground-station logs and the raw telemetry waterfall." + review)
        if low_conf:
            return "Manual inspection required: evidence is borderline and confidence is low."
        return "Minor deviation: monitor on the next pass."
    return "Routine pass: log and continue nominal operations."


# ===========================================================================
# The engine
# ===========================================================================
class HealthEngine:
    def __init__(self) -> None:
        self.scorer = TelemetryScorer()
        self.notes = NoteAnalyzer()
        self.fitted = False

    def fit(self, train_passes: list[dict]) -> "HealthEngine":
        """
        Fit on the TRAIN split only.
          Layer 2 baselines + IsolationForest : NOMINAL training passes
          Layer 3 TF-IDF + LogReg             : every training note with its intent label
        """
        train = [_normalize_pass(p) | {"ground_truth_severity": p.get("ground_truth_severity"),
                                       "note_intent": p.get("note_intent")} for p in train_passes]
        nominal = [p for p in train if p["ground_truth_severity"] == "NOMINAL"]
        self.scorer.fit(nominal)
        labelled = [p for p in train if p["operator_note"] and p["note_intent"] in NOTE_INTENTS]
        self.notes.fit([p["operator_note"] for p in labelled], [p["note_intent"] for p in labelled])
        self.fitted = True
        return self

    def assess(self, record: dict) -> dict:
        if not self.fitted:
            raise RuntimeError("engine is not fitted")
        p = _normalize_pass(record)
        l1 = check_limits(p)
        l2 = self.scorer.score(p, l1)
        l3 = self.notes.analyze(p["operator_note"])
        l4 = fuse(p, l1, l2, l3)
        sev = l4["severity"]
        return {
            "pass_id": p["pass_id"],
            "engine_version": ENGINE_VERSION,
            "orbit_phase": p["orbit_phase"],
            "severity": sev,
            "severity_label": SEVERITY_DISPLAY[sev],
            "recommended_action": l4["recommended_action"],
            "confidence": l4["confidence"],
            "low_confidence": l4["confidence"] < LOW_CONFIDENCE_THRESHOLD,
            "uncertainty_flag": l4["uncertainty_flag"],
            "uncertainty_reasons": l4["uncertainty_reasons"],
            "hard_limit_override": l1["override"],
            "hard_limit_status": {
                "status": l1["status"], "breaches": l1["breaches"],
                "soft_warnings": l1["soft_warnings"], "missing_fields": l1["missing_fields"],
            },
            "telemetry_risk_score": l2["telemetry_risk_score"],
            "note_risk_score": l3["note_risk_score"],
            "note_ambiguity_score": l3["note_ambiguity_score"],
            "fused_risk_score": l4["fused_risk_score"],
            "top_contributors": l2["top_contributors"],
            "parameters": l2["parameters"],
            "note_analysis": {
                "text": p["operator_note"],
                "matched_phrases": l3["matched_phrases"],
                "detected_subsystems": l3["detected_subsystems"],
            },
            "human_confirmation_status": "PENDING",
            "reasoning_trace": {
                "layer1": {"name": "Hard Operational Limits (OOL)", **{k: l1[k] for k in ("status", "override", "summary", "breaches", "soft_warnings", "missing_fields")}},
                "layer2": {"name": "Context-Aware Statistical + ML Scorer",
                           **{k: v for k, v in l2.items() if k != "parameters"}},
                "layer3": {"name": "Operator Note Analyzer (NLP)",
                           **{k: v for k, v in l3.items() if k != "matched_phrases"}},
                "layer4": {"name": "Fusion, Severity & Uncertainty", **l4,
                           "thresholds": {"WATCH": THRESHOLD_WATCH, "ACTION_REQUIRED": THRESHOLD_ACTION,
                                          "CRITICAL": THRESHOLD_CRITICAL},
                           "weights": {"telemetry": FUSION_W_TELEMETRY, "note": FUSION_W_NOTE}},
            },
        }

    def describe(self) -> dict:
        return {
            "engine_version": ENGINE_VERSION,
            "layer2": self.scorer.describe(),
            "layer3": {"trained_on_notes": self.notes.n_train, "classes": self.notes.classes,
                       "intent_risk_values": INTENT_RISK_VALUE, "lexicon_blend": LEXICON_BLEND,
                       "lexicon_sizes": {k: len(v) for k, v in LEXICON.items()}},
            "layer4": {"thresholds": {"WATCH": THRESHOLD_WATCH, "ACTION_REQUIRED": THRESHOLD_ACTION,
                                      "CRITICAL": THRESHOLD_CRITICAL},
                       "fusion_weights": {"telemetry": FUSION_W_TELEMETRY, "note": FUSION_W_NOTE},
                       "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD},
        }


def build_engine(all_passes: list[dict]) -> HealthEngine:
    """
    Fit an engine on the train split of a full dataset.
    Passes are sorted by pass_id first, so the fitted model is identical no
    matter where the passes came from (generator order vs database order).
    """
    train = sorted((p for p in all_passes if p.get("split") == "train"), key=lambda p: p["pass_id"])
    return HealthEngine().fit(train)
