import { useState } from 'react';
import { CheckCircle2, Pencil, Lock, User, XCircle } from 'lucide-react';
import SeverityPill from './SeverityPill.jsx';
import { SEVERITY, SEVERITY_ORDER } from '../constants.js';

export default function ActionBar({ assessment, confirmation, minChars = 10, onDecide }) {
  const [mode, setMode] = useState('idle'); // idle | override
  const [target, setTarget] = useState(null);
  const [reason, setReason] = useState('');
  const [operator, setOperator] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const ai = assessment.severity;
  const status = confirmation?.status || 'PENDING';
  const reasonOk = reason.trim().length >= minChars;

  async function submit(payload) {
    setBusy(true);
    setError(null);
    try {
      await onDecide(payload);
      setMode('idle');
      setTarget(null);
      setReason('');
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="actionbar">
      {mode === 'override' && (
        <div className="override-panel">
          <div className="override-row">
            <span className="override-label">Override AI severity</span>
            <SeverityPill severity={ai} />
            <span className="muted">→</span>
            <div className="sev-select">
              {SEVERITY_ORDER.filter((s) => s !== ai).map((s) => (
                <button
                  key={s}
                  className={`sev-option sev-opt-${SEVERITY[s].cls} ${target === s ? 'selected' : ''}`}
                  onClick={() => setTarget(s)}
                >
                  {SEVERITY[s].label}
                </button>
              ))}
            </div>
          </div>
          <textarea
            className="override-reason"
            placeholder={`Mandatory justification (min ${minChars} characters) — recorded in the immutable audit log`}
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            rows={2}
          />
          <div className="override-row">
            <span className={`char-count ${reasonOk ? 'ok' : ''}`}>
              {reason.trim().length}/{minChars}
            </span>
            <button className="btn btn-ghost" onClick={() => { setMode('idle'); setError(null); }} disabled={busy}>
              <XCircle size={16} /> Cancel
            </button>
            <button
              className="btn btn-override"
              disabled={!target || !reasonOk || busy}
              onClick={() =>
                submit({
                  operator_action: 'OVERRIDDEN',
                  final_severity: target,
                  operator_reason: reason.trim(),
                  operator_id: operator.trim() || undefined,
                })
              }
            >
              <Lock size={16} /> Commit Override
            </button>
          </div>
        </div>
      )}
      <div className="actionbar-main">
        <div className="actionbar-disclaimer">
          <Lock size={15} />
          <div>
            <b>Decision Support Only — Operator Confirmation Required</b>
            <span>
              Status: <span className={`status-chip status-${status.toLowerCase()}`}>{status}</span>
              {confirmation?.latest?.timestamp && <span className="muted"> · last decision {confirmation.latest.timestamp}</span>}
            </span>
          </div>
        </div>
        {error && <div className="actionbar-error">{error}</div>}
        <div className="actionbar-buttons">
          <label className="operator-input">
            <User size={14} />
            <input placeholder="operator id" value={operator} onChange={(e) => setOperator(e.target.value)} maxLength={60} />
          </label>
          <button
            className="btn btn-confirm"
            disabled={busy}
            onClick={() => submit({ operator_action: 'CONFIRMED', operator_id: operator.trim() || undefined })}
          >
            <CheckCircle2 size={16} /> Confirm Assessment
          </button>
          <button className="btn btn-outline" disabled={busy} onClick={() => setMode(mode === 'override' ? 'idle' : 'override')}>
            <Pencil size={16} /> Override Severity
          </button>
        </div>
      </div>
    </div>
  );
}
