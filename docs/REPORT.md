# Spacecraft Telemetry Health Assessment — Technical Report

<p>Ground Segment / Operations internship technical assessment · 28 November 2026</p>

## 1. Summary

I built a decision-support console that turns each LEO satellite pass (nine telemetry channels plus a free-text operator note) into a severity, a recommended action and an explicit confidence figure. A human must confirm or override every result.

The engine has four transparent layers: deterministic Out-of-Limits (OOL) guardrails, context-aware statistics with an IsolationForest, a rule-plus-ML note analyzer, and a fusion layer that quantifies uncertainty. On a held-out test set of 61 synthetic passes it reached **98.4% accuracy** with **0% missed CRITICAL faults** and **100% hard-limit compliance**. Under injected sensor noise, its high-confidence calls were right more often than its low-confidence ones (82.9% vs 72.4%). The data is synthetic, so these numbers show the design behaves as intended; they say nothing yet about real-mission performance.

## 2. Approach

```mermaid
flowchart TD
  T["Telemetry pass<br/>9 channels + orbit phase, elevation, pass length"] --> L1["L1 · Hard limits (OOL)"]
  T --> L2["L2 · Context stats + IsolationForest"]
  N["Operator note"] --> L3["L3 · Note analyzer<br/>lexicon, negation, TF-IDF + LogReg"]
  L1 -- "soft warnings" --> L4["L4 · Fusion + uncertainty<br/>noisy-OR, rule gates, confidence = 97 − penalties"]
  L2 -- "telemetry risk T" --> L4
  L3 -- "note risk N, ambiguity A" --> L4
  L1 -- "red breach: forced CRITICAL" --> A["Assessment<br/>severity · action · confidence"]
  L4 --> A
  A --> O["Operator decision<br/>confirm, or override + reason"]
  O --> AL[("Audit log (SQLite, append-only)")]
```

*Figure 1. Two evidence streams are fused; a red-limit breach bypasses fusion, and every result ends in a logged human decision.*

**Layer 1: hard limits [1].** Every parameter has soft (yellow) and hard (red) limits per orbit phase. A red breach forces CRITICAL at a fixed 97% confidence. The other layers still run for the trace, and the system flags a note that fails to mention the breach.

**Layer 2: context-aware anomaly scoring.** z-scores are computed against nominal training passes, separately for sunlight and eclipse, so a normal eclipse dip scores z ≈ 0. SNR is also conditioned on elevation, and only the harmful direction of a deviation counts. An IsolationForest [4] on the z-vector adds multi-variable correlation. The layer outputs a telemetry risk T and the top three contributing parameters.

**Layer 3: note analyzer.** A six-category aerospace lexicon covers fault, caution, hedge, benign, planned-context and resolution terms. NegEx-style negation [5] stops at commas and "but", and risk words in sentences that say "resolved" or "as planned" are dampened. A TF-IDF + logistic-regression intent classifier (scikit-learn [6]) is blended in at 40%. The layer outputs a note risk N, an ambiguity score A, and character spans for highlighting in the UI.

**Layer 4: fusion and uncertainty.** Fused risk R = 1 − (1 − 0.9·T)(1 − 0.6·N) maps to four severities at 0.30 / 0.55 / 0.85. Explicit gates then apply: ACTION REQUIRED needs multi-signal evidence, degraded data is held at WATCH, and a soft breach, missing data or an ambiguous note can never be NOMINAL. Confidence starts at 97 and loses named penalties for telemetry–note disagreement, closeness to a severity threshold, missing or borderline data, poor pass geometry and note ambiguity. Below 70% the console demands manual review. Every number traces back to a named constant in `engine.py`; the React console shows the full trace, and its audit log is append-only (enforced by SQLite triggers).

## 3. Trade-offs

The guiding trade-off was explainability and safety over raw model capacity: an operator under console pressure must be able to see why the system said what it said.

| Decision | What I chose | What it costs |
| --- | --- | --- |
| Safety vs. learning | Red limits override all ML and NLP output | A sensor glitch past a red limit can't be downgraded automatically; the operator must override it |
| Model family | z-scores + IsolationForest, not a sequence model (e.g. LSTM [3]) | No time history, so slow cross-pass drifts are invisible |
| Note understanding | Lexicon + negation rules + TF-IDF/logistic regression, no external LLM | Offline, deterministic and explainable, but brittle to unseen phrasing |
| Fusion | Noisy-OR with hand-set weights and explicit gates | Easy to audit, but the weights and thresholds are expert choices, not fitted |
| Error asymmetry | Thresholds and floors bias toward escalation | 0% under-escalation on test, paid for with some over-escalation |
| Confidence | 97 minus named penalties | A reason for every point lost, but not a calibrated probability (Platt / isotonic [7, 8]) |
| Operator context | A planned/resolved note can discount telemetry risk by up to 65% | Fewer false alarms (PASS-106), but a wrong note can talk the system down |

## 4. Data and its limitations

All data is synthetic: 200 historical passes plus 6 hand-built showcase passes from a deterministic generator (seed 42). Public benchmarks such as ESA-ADB [2] and OPS-SAT [9] label real telemetry anomalies but carry no free-text operator notes or four-level severities, so I generated a dataset where every relationship could be controlled and explained.

**Physics links tie the channels together.** Battery voltage rises with solar power and falls with load, dipping to 26.2–27.5 V in eclipse. SNR follows 8.8 + 8.5·sin(elevation) and drives packet loss. Pass length grows with elevation, transceiver temperature with transmit time, and pointing jitter with wheel speed.

| Scenario | Passes | Ground truth |
| --- | --- | --- |
| Nominal (sunlight / eclipse) | 60 / 40 | NOMINAL |
| Nominal with resolved or negated note | 15 | NOMINAL |
| One soft-limit excursion | 25 | WATCH |
| Numbers nominal, operator suspects a fault | 10 | WATCH |
| Missing or noisy telemetry on a short, low pass | 10 | WATCH |
| Correlated multi-parameter degradation inside hard limits | 25 | ACTION REQUIRED |
| Hard red-limit breach (30% with a calm note) | 15 | CRITICAL |

The split is 70/30 train/test, stratified by severity: 139 training and 61 test passes. The generator asserts that every label is consistent with the limit zones; for example, a CRITICAL pass always breaches a red limit and no other pass does. Notes come from 78 template sentences across four subsystems and five intents (nominal, resolved, caution, fault, uncertain), with openers and closers added for variety.

**Limitations.**

- **Circular evaluation.** The labels follow the generator's rules, which I also wrote, so part of the test is the engine checking its own assumptions. This is the main reason accuracy is high.
- **Templated notes.** Real logs contain jargon, typos and multi-topic entries that the lexicon and classifier have never seen.
- **No time series.** Each pass is one snapshot per channel, with no history within or across passes.
- **Small test set.** 61 passes, only 5 of them CRITICAL, so per-class metrics carry wide uncertainty.
- **Plausible, not real, limits.** The limits are reasonable for a small LEO satellite but are not taken from a mission database.

## 5. Results

On the 61 held-out test passes the engine reached 98.4% accuracy and missed no CRITICAL fault. The single error was a WATCH pass escalated to ACTION REQUIRED, an error on the safe side. All figures come from `python evaluate.py` and are identical on Python 3.10 and 3.13.

| Metric | Result |
| --- | --- |
| Test accuracy | 98.4% (60 / 61) |
| CRITICAL false-negative rate | 0% (5 / 5 caught) |
| Under-escalation / over-escalation | 0% / 1.6% |
| Hard-limit compliance | 100%: every parameter pushed past every red limit in both phases (27 / 27), plus 16 / 16 dataset breaches |
| Calibration, clean test (≥ 70% vs < 70% confidence) | 97.9% (n = 47) vs 100% (n = 14) |
| Calibration, noise stress test (303 replays) | 82.9% (n = 216) vs 72.4% (n = 87) |
| Stress-test accuracy / CRITICAL FN rate | 79.9% / 0% |

**Calibration only shows under stress.** With one error in 61, the clean split can't separate high- from low-confidence calls. Replaying each test pass 5 times with sensor noise (12% of the nominal band) and 10% field dropout shows high-confidence calls 10.5 points more accurate.

| Showcase pass | Behaviour shown | Result |
| --- | --- | --- |
| PASS-101 Nominal eclipse | 26.38 V is normal in eclipse: no false alarm | NOMINAL, 97% |
| PASS-102 Hard-limit critical | 23.80 V < 24.50 V red limit; calm note flagged | CRITICAL, 97% |
| PASS-103 Subtle degradation | Battery temp z +2.9, bus current z +3.8, all in limits | ACTION REQUIRED, 80% |
| PASS-104 Modality conflict | Clean telemetry vs. "intermittent jitter, unsure" note | WATCH, 35% (manual review) |
| PASS-105 Borderline & noisy | SNR missing, 11.5° / 185 s pass, borderline values | WATCH, 15% (manual inspection) |
| PASS-106 Negation | Warm during planned heater test, "no thermal runaway" | NOMINAL, 80% (with advisory) |

## 6. What is still weak

The biggest weakness is that the high scores have not been earned on real data. Specific gaps, in order of importance:

1. **Tuned with the showcase in view.** After the first run I adjusted three things to fix PASS-103, -105 and -106: the negation scope, the degraded-data gate and the planned-activity discount. The showcase results are therefore partly fitted, not purely predicted.
2. **Fragile margins.** PASS-106 sits 0.02 below the WATCH threshold. With 150 IsolationForest trees instead of 300, test accuracy fell to 95.1% and PASS-106 flipped to WATCH. The results are reproducible, but not robust to these settings.
3. **Hand-set fusion and confidence.** Weights, thresholds and penalties are expert guesses, and "80% confidence" does not mean "right 80% of the time".
4. **The operator can talk the system down.** A wrong "planned test" note can hide a real fault that stays below the soft limits.
5. **No trends.** A battery warming 1 °C per orbit stays NOMINAL until it leaves its band.
6. **Brittle language and double-counted signals.** Unseen phrasing, typos and double negatives defeat the lexicon. Physically linked readings count twice: a solar-power drop also pulled battery voltage down, which caused the single test error.

**What I would do next:** validate on real labelled telemetry such as the ESA Anomaly Detection Benchmark [2] or NASA SMAP/MSL [3]; add a cross-pass trend layer; fit the fusion weights with a stacked logistic model and calibrate confidence with isotonic regression; and feed operator overrides back as labelled training data.

## 7. References

<ol class="refs">
<li>ECSS Secretariat (2008). <i>ECSS-E-ST-70-31C: Space engineering — Ground systems and operations — Monitoring and control data definition.</i> ESA-ESTEC, Noordwijk.</li>
<li>Kotowski, K., Haskamp, C., Andrzejewski, J., Ruszczak, B., Nalepa, J., et al. (2024). <i>European Space Agency Benchmark for Anomaly Detection in Satellite Telemetry.</i> arXiv:2406.17826.</li>
<li>Hundman, K., Constantinou, V., Laporte, C., Colwell, I., Soderstrom, T. (2018). <i>Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding.</i> Proc. 24th ACM SIGKDD, London. arXiv:1802.04431.</li>
<li>Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). <i>Isolation Forest.</i> Proc. 8th IEEE ICDM, pp. 413–422. doi:10.1109/ICDM.2008.17.</li>
<li>Chapman, W. W., Bridewell, W., Hanbury, P., Cooper, G. F., Buchanan, B. G. (2001). <i>A Simple Algorithm for Identifying Negated Findings and Diseases in Discharge Summaries.</i> Journal of Biomedical Informatics 34(5), 301–310.</li>
<li>Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). <i>Scikit-learn: Machine Learning in Python.</i> JMLR 12, 2825–2830.</li>
<li>Niculescu-Mizil, A., Caruana, R. (2005). <i>Predicting Good Probabilities with Supervised Learning.</i> Proc. ICML 2005. doi:10.1145/1102351.1102430.</li>
<li>Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). <i>On Calibration of Modern Neural Networks.</i> Proc. ICML 2017. arXiv:1706.04599.</li>
<li>Ruszczak, B., Kotowski, K., Evans, D., Nalepa, J. (2024). <i>The OPS-SAT benchmark for detecting anomalies in satellite telemetry.</i> arXiv:2407.04730.</li>
</ol>
