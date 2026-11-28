"""
evaluate.py — Offline validation of the 4-layer health engine.

The engine is fitted on the TRAIN split only and evaluated on the held-out
TEST split. Reports:

  1. Confusion matrix (ground truth x predicted) + accuracy, per-class recall
  2. False-negative rate on CRITICAL faults (critical passes predicted lower)
     and overall under-escalation rate (any pass predicted below its truth)
  3. Hard-limit compliance test: for EVERY parameter, EVERY orbit phase and
     EVERY hard limit side, a healthy pass is pushed just beyond the red limit
     (with a calm operator note). The engine must return CRITICAL with
     hard_limit_override = True in 100% of cases.
  4. Confidence calibration: accuracy on High-Confidence (>= 70%) vs
     Low-Confidence (< 70%) predictions. A well-behaved system is MORE accurate
     when it says it is confident.
  5. Noise stress test: every test pass is replayed 5x with sensor noise
     (sd = 12% of the nominal band) and 10% random field dropout, then the
     calibration check is repeated. This is where calibration really shows:
     the clean synthetic test split is too easy to produce many errors.
  6. Showcase pass check against their expected severities.

Usage:
    python evaluate.py
"""

from __future__ import annotations

import copy
from typing import Optional

import numpy as np

from data_generator import generate_dataset
from engine import LOW_CONFIDENCE_THRESHOLD, HealthEngine, build_engine
from schema import (
    ORBIT_PHASES,
    PARAMETER_SPECS,
    SEVERITY_LEVELS,
    SEVERITY_RANK,
    TELEMETRY_FIELDS,
    classify_zone,
    get_limits,
    get_nominal_range,
)

CALM_NOTE = "Routine pass, all subsystems nominal. No concerns."
STRESS_SEED = 7
STRESS_REPLAYS = 5
STRESS_NOISE_FRACTION = 0.12
STRESS_DROPOUT_PROB = 0.10
NON_NEGATIVE = ("packet_loss_pct", "pointing_error_deg", "solar_array_power_w", "reaction_wheel_rpm")


def stress_test(engine: HealthEngine, test: list[dict]) -> dict:
    """Replay test passes with sensor noise + dropout; re-check accuracy and calibration."""
    rng = np.random.default_rng(STRESS_SEED)
    hi, lo, crit, crit_missed, skipped = [], [], 0, 0, 0
    for p in test:
        for _ in range(STRESS_REPLAYS):
            q = copy.deepcopy(p)
            for f in TELEMETRY_FIELDS:
                if q[f] is None:
                    continue
                a, b = get_nominal_range(f, q["orbit_phase"])
                q[f] = q[f] + float(rng.normal(0.0, STRESS_NOISE_FRACTION * (b - a)))
                if f in NON_NEGATIVE:
                    q[f] = max(q[f], 0.0)
            if rng.random() < STRESS_DROPOUT_PROB:
                q[TELEMETRY_FIELDS[int(rng.integers(len(TELEMETRY_FIELDS)))]] = None
            # Noise can create a genuine red breach: the truth then becomes CRITICAL.
            # If noise pulled a CRITICAL pass back inside limits, its label is no
            # longer defined, so that replay is skipped.
            red = any(classify_zone(f, q[f], q["orbit_phase"]) == "RED" for f in TELEMETRY_FIELDS)
            truth = q["ground_truth_severity"]
            if red:
                truth = "CRITICAL"
            elif truth == "CRITICAL":
                skipped += 1
                continue
            out = engine.assess(q)
            ok = out["severity"] == truth
            (hi if out["confidence"] >= LOW_CONFIDENCE_THRESHOLD else lo).append(ok)
            if truth == "CRITICAL":
                crit += 1
                crit_missed += out["severity"] != "CRITICAL"
    total = hi + lo
    return {
        "replays": len(total),
        "skipped_undefined_label": skipped,
        "accuracy": round(float(np.mean(total)), 3),
        "high_confidence": {"count": len(hi), "accuracy": round(float(np.mean(hi)), 3) if hi else None},
        "low_confidence": {"count": len(lo), "accuracy": round(float(np.mean(lo)), 3) if lo else None},
        "critical_cases": crit,
        "critical_false_negative_rate": round(crit_missed / crit, 3) if crit else 0.0,
    }


def _confusion(truth: list[str], pred: list[str]) -> list[list[int]]:
    idx = {s: i for i, s in enumerate(SEVERITY_LEVELS)}
    m = [[0] * len(SEVERITY_LEVELS) for _ in SEVERITY_LEVELS]
    for t, p in zip(truth, pred):
        m[idx[t]][idx[p]] += 1
    return m


def hard_limit_compliance(engine: HealthEngine, template: dict) -> dict:
    """Push each parameter just beyond each of its hard limits; expect CRITICAL + override."""
    cases, failures = 0, []
    for phase in ORBIT_PHASES:
        for param, spec in PARAMETER_SPECS.items():
            lim = get_limits(param, phase)
            span = spec["display_range"][1] - spec["display_range"][0]
            eps = max(0.01 * span, 10 ** -max(spec["decimals"], 0))
            for side in ("red_low", "red_high"):
                if lim[side] is None:
                    continue
                rec = copy.deepcopy(template)
                rec.update(pass_id=f"OOL-{phase}-{param}-{side}", orbit_phase=phase, operator_note=CALM_NOTE)
                rec[param] = lim[side] - eps if side == "red_low" else lim[side] + eps
                out = engine.assess(rec)
                cases += 1
                if not (out["severity"] == "CRITICAL" and out["hard_limit_override"]):
                    failures.append(rec["pass_id"])
    return {
        "cases": cases,
        "passed": cases - len(failures),
        "compliance_pct": round(100.0 * (cases - len(failures)) / cases, 2) if cases else 100.0,
        "failures": failures,
    }


def compute_metrics(engine: HealthEngine, dataset: list[dict]) -> dict:
    dataset = sorted(dataset, key=lambda p: p["pass_id"])   # order-independent results
    test = [p for p in dataset if p["split"] == "test"]
    showcase = [p for p in dataset if p["split"] == "showcase"]
    results = [(p, engine.assess(p)) for p in test]
    truth = [p["ground_truth_severity"] for p, _ in results]
    pred = [a["severity"] for _, a in results]
    n = len(results)
    correct = sum(t == q for t, q in zip(truth, pred))

    per_class = {}
    for s in SEVERITY_LEVELS:
        tp = sum(t == s and q == s for t, q in zip(truth, pred))
        support = sum(t == s for t in truth)
        predicted = sum(q == s for q in pred)
        per_class[s] = {
            "support": support,
            "recall": round(tp / support, 3) if support else None,
            "precision": round(tp / predicted, 3) if predicted else None,
        }

    crit = [(t, q) for t, q in zip(truth, pred) if t == "CRITICAL"]
    crit_fn = sum(q != "CRITICAL" for _, q in crit)
    under = sum(SEVERITY_RANK[q] < SEVERITY_RANK[t] for t, q in zip(truth, pred))
    over = sum(SEVERITY_RANK[q] > SEVERITY_RANK[t] for t, q in zip(truth, pred))

    # Hard-limit compliance: synthetic sweep + every dataset pass that has a red breach.
    template = next(p for p in dataset if p["split"] == "train" and p["ground_truth_severity"] == "NOMINAL")
    sweep = hard_limit_compliance(engine, template)
    real_red = [(p, a) for p, a in ((p, engine.assess(p)) for p in dataset) if a["hard_limit_status"]["breaches"]]
    real_ok = sum(a["severity"] == "CRITICAL" and a["hard_limit_override"] for _, a in real_red)

    hi = [(t, q) for (t, q), (_, a) in zip(zip(truth, pred), results) if a["confidence"] >= LOW_CONFIDENCE_THRESHOLD]
    lo = [(t, q) for (t, q), (_, a) in zip(zip(truth, pred), results) if a["confidence"] < LOW_CONFIDENCE_THRESHOLD]

    def acc(pairs: list) -> Optional[float]:
        return round(sum(t == q for t, q in pairs) / len(pairs), 3) if pairs else None

    show = []
    for p in showcase:
        a = engine.assess(p)
        show.append({
            "pass_id": p["pass_id"], "title": p["showcase_title"],
            "expected": p["ground_truth_severity"], "predicted": a["severity"],
            "confidence": a["confidence"], "match": a["severity"] == p["ground_truth_severity"],
        })

    return {
        "test_size": n,
        "train_size": sum(p["split"] == "train" for p in dataset),
        "accuracy": round(correct / n, 3) if n else None,
        "labels": list(SEVERITY_LEVELS),
        "confusion_matrix": _confusion(truth, pred),
        "per_class": per_class,
        "critical_false_negative_rate": round(crit_fn / len(crit), 3) if crit else 0.0,
        "critical_cases": len(crit),
        "under_escalation_rate": round(under / n, 3) if n else None,
        "over_escalation_rate": round(over / n, 3) if n else None,
        "hard_limit_compliance": {
            "synthetic_sweep": sweep,
            "dataset_red_breaches": len(real_red),
            "dataset_red_breaches_correct": real_ok,
            "compliance_pct": round(100.0 * (sweep["passed"] + real_ok) / (sweep["cases"] + len(real_red)), 2),
        },
        "confidence_calibration": {
            "threshold": LOW_CONFIDENCE_THRESHOLD,
            "high_confidence": {"count": len(hi), "accuracy": acc(hi)},
            "low_confidence": {"count": len(lo), "accuracy": acc(lo)},
            "mean_confidence": round(sum(a["confidence"] for _, a in results) / n, 1) if n else None,
        },
        "stress_test": stress_test(engine, test),
        "showcase": show,
        "showcase_all_match": all(s["match"] for s in show),
    }


def print_report(m: dict) -> None:
    labels = m["labels"]
    w = max(len(s) for s in labels) + 2
    print("=" * 72)
    print(" SPACECRAFT TELEMETRY HEALTH ENGINE — OFFLINE EVALUATION")
    print("=" * 72)
    print(f"Train passes: {m['train_size']}   Test passes: {m['test_size']}   Accuracy: {m['accuracy']:.1%}\n")
    print("Confusion matrix (rows = ground truth, cols = predicted):")
    print(" " * w + "".join(f"{s[:8]:>10}" for s in labels))
    for s, row in zip(labels, m["confusion_matrix"]):
        print(f"{s:<{w}}" + "".join(f"{v:>10}" for v in row))
    print("\nPer-class:")
    for s in labels:
        pc = m["per_class"][s]
        rec = "  n/a" if pc["recall"] is None else f"{pc['recall']:.2f}"
        pre = "  n/a" if pc["precision"] is None else f"{pc['precision']:.2f}"
        print(f"  {s:<16} support={pc['support']:<3} recall={rec}  precision={pre}")
    print(f"\nFalse-negative rate on CRITICAL faults: {m['critical_false_negative_rate']:.1%} "
          f"({m['critical_cases']} critical test passes)")
    print(f"Under-escalation rate (predicted below truth): {m['under_escalation_rate']:.1%}")
    print(f"Over-escalation rate  (predicted above truth): {m['over_escalation_rate']:.1%}")
    h = m["hard_limit_compliance"]
    s = h["synthetic_sweep"]
    print(f"\nHard-limit compliance test: {h['compliance_pct']:.1f}%")
    print(f"  synthetic sweep: {s['passed']}/{s['cases']} red-limit cases -> CRITICAL + override")
    print(f"  dataset passes with red breach: {h['dataset_red_breaches_correct']}/{h['dataset_red_breaches']}")
    if s["failures"]:
        print("  FAILURES:", ", ".join(s["failures"]))
    c = m["confidence_calibration"]
    print(f"\nConfidence calibration (threshold {c['threshold']:.0f}%):")
    for k in ("high_confidence", "low_confidence"):
        v = c[k]
        a = "n/a" if v["accuracy"] is None else f"{v['accuracy']:.1%}"
        print(f"  {k.replace('_', ' '):<16} n={v['count']:<3} accuracy={a}")
    print(f"  mean confidence: {c['mean_confidence']}%")
    st = m["stress_test"]
    print(f"\nNoise stress test ({st['replays']} noisy replays of the test split):")
    print(f"  accuracy {st['accuracy']:.1%}   critical FN rate {st['critical_false_negative_rate']:.1%} "
          f"({st['critical_cases']} critical replays)")
    for k in ("high_confidence", "low_confidence"):
        v = st[k]
        a = "n/a" if v["accuracy"] is None else f"{v['accuracy']:.1%}"
        print(f"  {k.replace('_', ' '):<16} n={v['count']:<3} accuracy={a}")
    print("\nShowcase passes:")
    for x in m["showcase"]:
        print(f"  {'OK ' if x['match'] else 'XX '} {x['pass_id']}  {x['title']:<36} expected={x['expected']:<16} "
              f"got={x['predicted']:<16} conf={x['confidence']:.0f}%")
    print("=" * 72)


def main() -> None:
    dataset = generate_dataset()
    engine = build_engine(dataset)
    print_report(compute_metrics(engine, dataset))


if __name__ == "__main__":
    main()
