# Spacecraft Telemetry Health Assessment

A decision-support console for LEO ground-segment operations. Each satellite pass
(telemetry + the operator's free-text note) goes through a transparent 4-layer
hybrid engine. The engine returns a severity, a recommended action, a confidence
figure with explicit uncertainty reasons, and a full reasoning trace. An operator
must then confirm or override the result, and every decision goes into an
append-only audit log.

📄 **Technical report:** [`docs/REPORT.md`](docs/REPORT.md)

> **Decision support only.** The system never acts on its own; every assessment is
> `PENDING` until a human confirms or overrides it.

---

## 1. Quick start (VS Code, no Docker)

**Requirements:** Python 3.10+ and Node.js 18+ (with npm).

Open the project folder in VS Code and use **two terminals**.

### Terminal 1: backend (FastAPI on port 8000)

**Windows (PowerShell)**
```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
> If PowerShell blocks `Activate.ps1`, run once:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use `cmd` and
> `.venv\Scripts\activate.bat`.

**macOS / Linux**
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

The **first** start takes about 15 seconds. In that time the backend creates
`backend/data/mission.db`, seeds 206 passes, trains the engine, assesses every
pass and runs the offline evaluation. Later starts take under 1 second because
the results are cached per engine version. Wait for:

```
Health engine v1.0.0 ready: 206 passes, test accuracy 98.4%, hard-limit compliance 100.0%
```

API docs: <http://localhost:8000/docs>

### Terminal 2: frontend (Vite on port 5173)

```bash
cd frontend
npm install
npm run dev
```

Open **<http://localhost:5173>**. The Vite dev server proxies `/api` to the
backend, so no CORS setup is needed.

> **VS Code shortcut:** after creating the venv and running `npm install` once,
> use *Terminal → Run Task → "Run Mission Control (both)"* (`.vscode/tasks.json`).

### Useful commands (run from `backend/` with the venv active)

| Command | What it does |
|---|---|
| `python evaluate.py` | Prints the full offline validation report |
| `python data_generator.py` | Regenerates `data/passes.csv` and prints a dataset summary |
| `python database.py --reset` | Drops everything, **including the audit log**, and re-seeds |

---

## 2. Project structure

```
spacecraft-telemetry-health/
├── README.md
├── .vscode/tasks.json            one-click run tasks
├── backend/
│   ├── requirements.txt
│   ├── schema.py                 single source of truth: fields, nominal / soft / hard limits
│   ├── data_generator.py         deterministic (seed=42) physics-informed pass generator
│   ├── database.py               SQLite: passes, assessments, append-only audit log, metrics
│   ├── engine.py                 the 4-layer hybrid health engine
│   ├── evaluate.py               offline validation (confusion matrix, FN rate, compliance, calibration)
│   ├── main.py                   FastAPI app
│   └── data/                     created at runtime (mission.db, passes.csv)
└── frontend/
    ├── package.json, vite.config.js, index.html
    └── src/
        ├── App.jsx, api.js, constants.js, styles.css, main.jsx
        └── components/
            ├── PassQueue.jsx           left sidebar, showcase passes pinned
            ├── AssessmentWorkspace.jsx banner + confidence + note + telemetry + trace
            ├── DecisionBanner.jsx      severity, recommended action, hard-limit alert bar
            ├── ConfidencePanel.jsx     0–100% meter, LOW CONFIDENCE callout
            ├── TelemetryGrid.jsx       EPS / THERMAL / COMMS / ADCS cards
            ├── RangeBar.jsx            red | yellow | green | yellow | red bar + marker
            ├── NoteIntelligence.jsx    colour-coded inline note highlights
            ├── ReasoningTrace.jsx      collapsible Layer 1–4 breakdown
            ├── ActionBar.jsx           sticky confirm / override bar
            ├── LiveSimulator.jsx       sliders, phase toggle, dropout, custom note
            ├── AuditLog.jsx            operator decision history
            └── MetricsView.jsx         validation dashboard
```

---

## 3. Dataset (`data_generator.py`)

There are 200 historical passes and 6 showcase passes, all generated
deterministically from `numpy.random.default_rng(42)`.

**Physics links built into the generator:**
- **Battery voltage** reads 27.0–28.6 V in sunlight, rising with array power and
  falling with load current (`V = V0 + k·P − R·I`). In eclipse it dips to
  26.2–27.5 V and solar power is about 0 W.
- **Downlink SNR** follows `SNR ≈ 8.8 + 8.5·sin(elevation)`.
- **Packet loss** falls exponentially as SNR rises.
- **Pass duration** grows with elevation.
- **Transceiver temperature** rises with transmit time.
- **Pointing jitter** rises with wheel speed.

| Scenario | Count | Ground truth |
|---|---|---|
| Nominal sunlight / eclipse | 60 / 40 | NOMINAL |
| Nominal + resolved / negated note | 15 | NOMINAL |
| One soft-limit excursion | 25 | WATCH |
| Numbers nominal, operator suspects a fault | 10 | WATCH |
| Missing / noisy telemetry on a short, low pass | 10 | WATCH |
| Correlated multi-parameter degradation inside hard limits | 25 | ACTION_REQUIRED |
| Hard red-limit breach (30% carry a calm note) | 15 | CRITICAL |

The passes are split 70/30 into train and test sets, stratified by severity. The
generator asserts that every label is consistent with the limit zones: for
example, a CRITICAL pass must breach a red limit and a non-critical pass never does.

**Showcase passes:**

| Pass | Demonstrates | Engine result |
|---|---|---|
| PASS-101 | Eclipse voltage dip with a calm note → no false alarm | NOMINAL · 97% |
| PASS-102 | 23.8 V < 24.5 V red limit, calm note → guardrail override | CRITICAL · 97% |
| PASS-103 | Battery temp + bus current creeping, inside all limits | ACTION REQUIRED · 80% |
| PASS-104 | Nominal numbers vs "intermittent jitter… unsure" | WATCH · 35% (low) |
| PASS-105 | Missing SNR, noisy loss, 11.5° 185 s pass | WATCH · 15% (manual inspection) |
| PASS-106 | Elevated temps during a *planned* heater test | NOMINAL · 80% |

---

## 4. The 4-layer engine (`engine.py`)

Every constant is named at the top of `engine.py`.

### Layer 1: hard operational limits (OOL guardrails)
Each parameter has **soft (yellow)** and **hard (red)** limits per orbit phase,
defined in `schema.py` (ECSS-E-ST-70-31C style monitoring). Any red breach sets
`hard_limit_override = True` and forces `CRITICAL` at a fixed confidence of 97%.
Layers 2 and 3 are still computed, but only for the trace. If the note is calm,
the system adds: *"Note did not report Red Limit breach"*.

### Layer 2: context-aware statistical and ML scorer
- **Context-conditioned z-scores.** Means and standard deviations are learned from
  NOMINAL training passes, separately for SUNLIGHT and ECLIPSE. SNR is also
  conditioned on elevation through a fitted `a + b·sin(el)` model.
- **Std floor = nominal band width / 4.** This stops a tight training
  distribution from producing false 5-sigma alarms.
- **Harmful-direction z only.** For example, a low pointing error never adds risk.
- **Per-parameter risk** ramps linearly from 0 at z=2 to 1 at z=5. Parameters are
  then combined by noisy-OR: `z_risk = 1 − Π(1 − 0.55·r_i)`.
- **IsolationForest** (300 trees, seed 42) runs on the z-vector and catches
  correlated, multi-variable anomalies. Its score is scaled against the
  training-score percentiles.
- **Telemetry risk:** `T = 1 − (1 − z_risk)(1 − 0.5·IF_risk)`, with a floor of
  0.40 when a soft limit is exceeded.
- **Output:** the Top-3 contributing parameters, each with z-score, expected
  value and nominal range.

### Layer 3: transparent operator-note analyzer
- **Aerospace lexicon** with six categories: FAULT, CAUTION, HEDGE, BENIGN,
  CONTEXT and RESOLUTION. Longest match wins, so "thermal runaway" beats "runaway".
- **Windowed negation.** A negation cue ("no", "not", "nothing"…) within 4 tokens
  before a risk term zeroes that term. The window stops at commas and at "but",
  "yet" or "however", so in "Nothing alarming yet **but worth a closer look**"
  only "alarming" is negated.
- **Sentence context.** A risk term in a sentence that also says "cleared",
  "resolved"… is scaled ×0.25. One in a sentence that says "as planned", "heater
  test"… is scaled ×0.35.
- **Lexicon risk:** `1 − e^(−Σ weights)`, with FAULT = 1.6, CAUTION = 0.55 and
  HEDGE = 0.25.
- **TF-IDF (1–2-grams) + Logistic Regression** over 5 note intents. ML risk is
  `Σ P(intent)·value(intent)`, and the top contributing n-grams are reported.
- **Note risk** = `0.6·lexicon + 0.4·ML`.
- **Ambiguity** comes from the hedge count, contradictory cues and `P(UNCERTAIN)`.
- **Output:** `matched_phrases` with character spans and tags, which the UI uses
  for inline highlighting.

### Layer 4: fusion, severity and uncertainty
- **Noisy-OR fusion:** `R = 1 − (1 − 0.9·T)(1 − 0.6·N)`. This reads as "the
  probability that at least one evidence source is right".
- **Thresholds:** WATCH ≥ 0.30, ACTION ≥ 0.55, CRITICAL ≥ 0.85.
- **Gates (explicit rules, listed in the trace):**
  - ACTION or above needs multi-signal evidence.
  - A CRITICAL without a hard breach needs at least 3 elevated parameters across
    at least 2 subsystems.
  - Degraded data (fields missing on a low or short pass) is held at WATCH.
  - A soft breach, missing data or an ambiguous note can never be NOMINAL.
  - If the note explains elevated telemetry as planned or resolved activity, the
    telemetry risk is discounted (at most 65%) and an advisory says to verify it.
- **Confidence = 97 − penalties:**

  | Factor | Penalty |
  |---|---|
  | Cross-modal disagreement `\|T − N\|` | up to 40 |
  | Distance to a severity threshold | up to 22 |
  | Each missing field | 12 |
  | Low elevation | 8 |
  | Short pass | 6 |
  | Each value near a soft limit | 6 |
  | Note ambiguity | up to 25 |

  Below **70%** the UI shows *LOW CONFIDENCE — MANUAL REVIEW REQUIRED*.

---

## 5. API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/passes` | Queue summaries (filters: `severity`, `status`, `phase`, `q`) |
| GET | `/api/passes/{pass_id}` | Telemetry, note, 4-layer assessment, decision history |
| POST | `/api/assess` | Live evaluation of custom telemetry + note (not stored) |
| POST | `/api/passes/{pass_id}/decision` | `CONFIRMED` or `OVERRIDDEN` (+ severity + ≥10-char reason) |
| GET | `/api/audit-log` | Operator decision history |
| GET | `/api/metrics` | Offline evaluation results |
| GET | `/api/config` | Limits, severity scheme, engine description |

The **audit log is enforced in SQLite itself**:
- `BEFORE UPDATE` and `BEFORE DELETE` triggers abort any edit, so the log is append-only.
- A `CHECK` constraint rejects an override that keeps the same severity or has no
  justification.
- The AI severity is read from the stored assessment, never taken from the client.

---

## 6. Validation (`python evaluate.py`)

The engine is trained on 139 passes and tested on 61 held-out passes.

| Metric | Result |
|---|---|
| Test accuracy | 98.4% (1 WATCH over-escalated to ACTION) |
| CRITICAL false-negative rate | 0.0% |
| Under-escalation rate | 0.0% |
| Hard-limit compliance | 100% (27/27 synthetic red-limit sweep + 16/16 dataset breaches) |
| Calibration, noise stress test (303 replays) | high-confidence 82.9% vs low-confidence 72.4% accuracy |
| Showcase passes | 6/6 as expected |

**Why the stress test exists:** the clean synthetic test split is easy, so almost
nothing is misclassified and calibration can't show. The stress test replays every
test pass 5 times with sensor noise (12% of the nominal band) and 10% field
dropout. There, high-confidence calls are clearly more accurate than low-confidence
ones, which shows the confidence figure carries real information.

**Honest limitations:**
- The data is synthetic and the labels follow the generator's rules, so real
  telemetry would need recalibrated baselines and thresholds.
- The NLP model is trained on a templated corpus.
- IsolationForest results depend on the seed and tree count. Both are fixed, so
  results are reproducible.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| UI shows "NO LINK" | The backend isn't running on port 8000. Start Terminal 1 first. |
| `uvicorn: command not found` | Activate the venv, or run `python -m uvicorn main:app --reload --port 8000`. |
| Port 5173 already in use | Stop the other Vite process (`strictPort` is on, so the proxy always matches). |
| Want a clean slate | Stop the backend, delete `backend/data/`, and start it again. |
