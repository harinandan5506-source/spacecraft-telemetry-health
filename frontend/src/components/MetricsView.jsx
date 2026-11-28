import { useEffect, useState } from 'react';
import { BarChart3, CheckCircle2, XCircle } from 'lucide-react';
import SeverityPill from './SeverityPill.jsx';
import { api } from '../api.js';
import { SEVERITY, pct } from '../constants.js';

function Stat({ label, value, sub, tone }) {
  return (
    <div className={`panel stat stat-${tone || 'neutral'}`}>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

function CalBar({ label, d }) {
  return (
    <div className="calbar">
      <span className="calbar-label">{label}</span>
      <span className="calbar-track">
        <span className="calbar-fill" style={{ width: `${(d.accuracy || 0) * 100}%` }} />
      </span>
      <span className="calbar-val">{d.accuracy == null ? 'n/a' : pct(d.accuracy, 1)}</span>
      <span className="muted">n={d.count}</span>
    </div>
  );
}

export default function MetricsView() {
  const [m, setM] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    api.metrics().then(setM).catch((e) => setError(e.message));
  }, []);
  if (error) return <div className="page"><div className="actionbar-error">{error}</div></div>;
  if (!m) return <div className="page"><div className="empty-state">Loading metrics…</div></div>;

  const max = Math.max(...m.confusion_matrix.flat(), 1);
  const h = m.hard_limit_compliance;
  const c = m.confidence_calibration;
  const st = m.stress_test;

  return (
    <div className="page">
      <div className="page-head">
        <BarChart3 size={18} />
        <h2>System Validation</h2>
        <span className="muted">
          Engine trained on {m.train_size} passes, evaluated on {m.test_size} held-out test passes · updated {m.updated_at}
        </span>
      </div>
      <div className="stat-row">
        <Stat label="Test accuracy" value={pct(m.accuracy, 1)} tone="blue" />
        <Stat label="Critical false-negative rate" value={pct(m.critical_false_negative_rate, 1)} sub={`${m.critical_cases} critical test passes`} tone={m.critical_false_negative_rate === 0 ? 'green' : 'red'} />
        <Stat label="Hard-limit compliance" value={`${h.compliance_pct}%`} sub={`${h.synthetic_sweep.passed}/${h.synthetic_sweep.cases} sweep + ${h.dataset_red_breaches_correct}/${h.dataset_red_breaches} dataset`} tone={h.compliance_pct === 100 ? 'green' : 'red'} />
        <Stat label="Under-escalation" value={pct(m.under_escalation_rate, 1)} sub={`over-escalation ${pct(m.over_escalation_rate, 1)}`} tone={m.under_escalation_rate === 0 ? 'green' : 'amber'} />
      </div>
      <div className="metrics-grid">
        <div className="panel">
          <div className="panel-title">Confusion matrix (rows = truth, cols = predicted)</div>
          <table className="confusion">
            <thead>
              <tr>
                <th />
                {m.labels.map((l) => (
                  <th key={l}>{SEVERITY[l].short}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {m.confusion_matrix.map((row, i) => (
                <tr key={i}>
                  <th><SeverityPill severity={m.labels[i]} /></th>
                  {row.map((v, j) => (
                    <td key={j} className={i === j ? 'diag' : v ? 'offdiag' : ''} style={{ '--a': v / max }}>
                      {v}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="panel">
          <div className="panel-title">Confidence calibration (threshold {c.threshold}%)</div>
          <div className="cal-sub">Clean test split</div>
          <CalBar label="High confidence" d={c.high_confidence} />
          <CalBar label="Low confidence" d={c.low_confidence} />
          <div className="cal-sub">Noise stress test · {st.replays} noisy replays · accuracy {pct(st.accuracy, 1)} · critical FN {pct(st.critical_false_negative_rate, 1)}</div>
          <CalBar label="High confidence" d={st.high_confidence} />
          <CalBar label="Low confidence" d={st.low_confidence} />
          <p className="muted small">
            A calibrated system is more accurate when it reports high confidence. The clean synthetic split is easy;
            the stress test (sensor noise + 10% field dropout) is where calibration becomes visible.
          </p>
        </div>
        <div className="panel">
          <div className="panel-title">Showcase passes</div>
          <table className="data-table compact">
            <thead>
              <tr>
                <th>Pass</th>
                <th>Scenario</th>
                <th>Expected</th>
                <th>Engine</th>
                <th>Conf.</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {m.showcase.map((s) => (
                <tr key={s.pass_id}>
                  <td className="mono">{s.pass_id}</td>
                  <td>{s.title}</td>
                  <td><SeverityPill severity={s.expected} short /></td>
                  <td><SeverityPill severity={s.predicted} short /></td>
                  <td className="mono">{Math.round(s.confidence)}%</td>
                  <td>{s.match ? <CheckCircle2 size={16} className="txt-green" /> : <XCircle size={16} className="txt-red" />}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="panel">
          <div className="panel-title">Per-class recall / precision</div>
          <table className="data-table compact">
            <thead>
              <tr>
                <th>Class</th>
                <th>Support</th>
                <th>Recall</th>
                <th>Precision</th>
              </tr>
            </thead>
            <tbody>
              {m.labels.map((l) => (
                <tr key={l}>
                  <td><SeverityPill severity={l} /></td>
                  <td className="mono">{m.per_class[l].support}</td>
                  <td className="mono">{m.per_class[l].recall == null ? 'n/a' : pct(m.per_class[l].recall, 0)}</td>
                  <td className="mono">{m.per_class[l].precision == null ? 'n/a' : pct(m.per_class[l].precision, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
