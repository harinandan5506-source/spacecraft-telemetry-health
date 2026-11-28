import { AlertTriangle, CheckCircle2, Info } from 'lucide-react';
import { fmt } from '../constants.js';

function ScoreChip({ label, value, hint }) {
  const v = value ?? 0;
  const level = v >= 0.55 ? 'hi' : v >= 0.3 ? 'mid' : 'lo';
  return (
    <div className={`score-chip score-${level}`} title={hint}>
      <div className="score-label">{label}</div>
      <div className="score-value">{fmt(value, 2)}</div>
      <div className="score-track">
        <div className="score-fill" style={{ width: `${Math.min(v, 1) * 100}%` }} />
      </div>
    </div>
  );
}

export default function ConfidencePanel({ assessment, threshold = 70 }) {
  const c = assessment.confidence;
  const low = c < threshold;
  const reasons = assessment.uncertainty_reasons || [];
  const level = c >= 85 ? 'hi' : c >= threshold ? 'mid' : 'lo';

  return (
    <section className="panel confidence-panel">
      <div className="panel-title">Confidence &amp; Uncertainty</div>
      <div className="conf-row">
        <div className={`conf-number conf-${level}`}>
          {Math.round(c)}
          <span>%</span>
        </div>
        <div className="conf-meter-wrap">
          <div className="conf-meter">
            <div className={`conf-fill conf-fill-${level}`} style={{ width: `${c}%` }} />
            <div className="conf-threshold" style={{ left: `${threshold}%` }}>
              <span>{threshold}%</span>
            </div>
          </div>
          <div className="conf-scale">
            <span>0</span>
            <span>50</span>
            <span>100</span>
          </div>
        </div>
      </div>

      <div className="score-row">
        <ScoreChip label="Telemetry risk" value={assessment.telemetry_risk_score} hint="Layer 2: z-scores + IsolationForest" />
        <ScoreChip label="Note risk" value={assessment.note_risk_score} hint="Layer 3: lexicon + TF-IDF/LogReg" />
        <ScoreChip label="Note ambiguity" value={assessment.note_ambiguity_score} hint="Layer 3: hedging words + P(UNCERTAIN)" />
        <ScoreChip label="Fused risk" value={assessment.fused_risk_score} hint="Layer 4: noisy-OR fusion" />
      </div>

      {low ? (
        <div className="callout callout-amber">
          <div className="callout-head">
            <AlertTriangle size={18} /> LOW CONFIDENCE — MANUAL REVIEW REQUIRED
          </div>
          <ul>
            {reasons.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
        </div>
      ) : reasons.length > 0 ? (
        <div className="callout callout-info">
          <div className="callout-head">
            <Info size={16} /> Advisories
          </div>
          <ul>
            {reasons.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
        </div>
      ) : (
        <div className="callout callout-ok">
          <CheckCircle2 size={16} /> Telemetry, note and data quality agree — no uncertainty drivers.
        </div>
      )}
    </section>
  );
}
