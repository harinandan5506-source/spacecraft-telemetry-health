import { ShieldAlert, Sun, Moon, Clock, Radio, Pin } from 'lucide-react';
import SeverityPill from './SeverityPill.jsx';
import { SEVERITY, fmt, fmtTime } from '../constants.js';

export default function DecisionBanner({ assessment, pass, confirmation }) {
  const sev = SEVERITY[assessment.severity];
  const breaches = assessment.hard_limit_status?.breaches || [];
  const phase = assessment.orbit_phase;
  const final = confirmation?.final_severity;
  const status = confirmation?.status;

  return (
    <section className={`banner banner-${sev.cls}`}>
      {assessment.hard_limit_override && (
        <div className="hardlimit-bar" role="alert">
          <ShieldAlert size={20} />
          <div>
            <strong>HARD-LIMIT OVERRIDE — LAYER 1 GUARDRAIL ACTIVE</strong>
            {breaches.map((b) => (
              <div key={b.parameter} className="hardlimit-line">
                {b.label}: <b>{fmt(b.value, 2)} {b.unit}</b> {b.side === 'LOW' ? '<' : '>'} red limit{' '}
                {fmt(b.limit, 2)} {b.unit}
              </div>
            ))}
          </div>
        </div>
      )}
      <div className="banner-main">
        <div className={`sev-block sev-${sev.cls}`}>
          <div className="sev-caption">AI SEVERITY</div>
          <div className="sev-value">{sev.label}</div>
          {status && status !== 'PENDING' && final && (
            <div className="sev-final">
              {status === 'OVERRIDDEN' ? 'Operator override →' : 'Operator confirmed'}{' '}
              <SeverityPill severity={final} />
            </div>
          )}
        </div>
        <div className="banner-body">
          <div className="banner-meta">
            <span className="meta-id">{assessment.pass_id}</span>
            {pass?.is_showcase && (
              <span className="chip chip-showcase">
                <Pin size={12} /> SHOWCASE · {pass.showcase_title}
              </span>
            )}
            <span className="chip">
              {phase === 'ECLIPSE' ? <Moon size={13} /> : <Sun size={13} />} {phase}
            </span>
            {pass?.elevation_deg != null && (
              <span className="chip">
                <Radio size={13} /> {fmt(pass.elevation_deg, 1)}° el · {fmt(pass.pass_duration_sec, 0)} s
              </span>
            )}
            {pass?.timestamp && (
              <span className="chip">
                <Clock size={13} /> {fmtTime(pass.timestamp)}
              </span>
            )}
          </div>
          <div className="banner-action-label">RECOMMENDED ACTION</div>
          <div className="banner-action">{assessment.recommended_action}</div>
          {pass?.is_showcase && pass.expected_behavior && (
            <div className="banner-expected">Demonstrates: {pass.expected_behavior}</div>
          )}
        </div>
      </div>
    </section>
  );
}
