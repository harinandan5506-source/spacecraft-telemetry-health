import { useState } from 'react';
import { ChevronDown, ChevronRight, ShieldAlert, Sigma, Brain, Layers } from 'lucide-react';
import { fmt } from '../constants.js';

function Section({ n, icon: Icon, title, status, statusCls, children, defaultOpen }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className={`trace-section ${open ? 'open' : ''}`}>
      <button className="trace-head" onClick={() => setOpen(!open)}>
        {open ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
        <span className="trace-n">L{n}</span>
        <Icon size={15} />
        <span className="trace-title">{title}</span>
        <span className={`trace-status ${statusCls || ''}`}>{status}</span>
      </button>
      {open && <div className="trace-body">{children}</div>}
    </div>
  );
}

function KV({ k, v }) {
  return (
    <div className="kv">
      <span>{k}</span>
      <b>{v}</b>
    </div>
  );
}

export default function ReasoningTrace({ trace }) {
  const { layer1: l1, layer2: l2, layer3: l3, layer4: l4 } = trace;
  return (
    <section className="panel trace-panel">
      <div className="panel-title">4-Layer Reasoning Trace</div>

      <Section
        n={1}
        icon={ShieldAlert}
        title={l1.name}
        status={l1.status}
        statusCls={l1.status === 'BREACH' ? 'st-red' : l1.status === 'SOFT_WARNING' ? 'st-amber' : 'st-green'}
        defaultOpen={l1.override}
      >
        <p>{l1.summary}</p>
        {l1.override && <p className="trace-note">Layer 1 overrides Layers 2 &amp; 3: severity forced to CRITICAL.</p>}
        {l1.missing_fields?.length > 0 && <p className="trace-note">Missing fields: {l1.missing_fields.join(', ')}</p>}
      </Section>

      <Section
        n={2}
        icon={Sigma}
        title={l2.name}
        status={`T = ${fmt(l2.telemetry_risk_score, 2)}`}
        statusCls={l2.telemetry_risk_score >= 0.55 ? 'st-red' : l2.telemetry_risk_score >= 0.3 ? 'st-amber' : 'st-green'}
      >
        <p>{l2.summary}</p>
        <div className="kv-grid">
          <KV k={`Context baseline`} v={l2.context} />
          <KV k="z-score component (noisy-OR)" v={fmt(l2.z_component, 3)} />
          <KV k="IsolationForest component" v={fmt(l2.isolation_forest_component, 3)} />
          <KV k="IF raw score / p95 ref" v={`${fmt(l2.isolation_forest_raw_score, 3)} / ${fmt(l2.isolation_forest_reference?.p95, 3)}`} />
          <KV k="Soft-limit floor applied" v={l2.soft_limit_floor_applied ? 'yes' : 'no'} />
        </div>
        {l2.top_contributors?.length > 0 && (
          <table className="mini-table">
            <thead>
              <tr>
                <th>Top contributor</th>
                <th>Value</th>
                <th>Expected</th>
                <th>Nominal</th>
                <th>z</th>
              </tr>
            </thead>
            <tbody>
              {l2.top_contributors.map((c) => (
                <tr key={c.parameter}>
                  <td>{c.label}</td>
                  <td>{c.value === null ? '—' : `${fmt(c.value, 2)} ${c.unit}`}</td>
                  <td>{fmt(c.expected, 2)}</td>
                  <td>
                    {c.nominal_range[0]}–{c.nominal_range[1]}
                  </td>
                  <td className={c.directional_z >= 2.5 ? 'txt-amber' : ''}>{fmt(c.z_score, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Section>

      <Section
        n={3}
        icon={Brain}
        title={l3.name}
        status={`N = ${fmt(l3.note_risk_score, 2)} · A = ${fmt(l3.note_ambiguity_score, 2)}`}
        statusCls={l3.note_risk_score >= 0.55 ? 'st-red' : l3.note_risk_score >= 0.3 ? 'st-amber' : 'st-green'}
      >
        <p>{l3.summary}</p>
        <div className="kv-grid">
          <KV k="Lexicon risk  1 − e^(−Σw)" v={fmt(l3.lexicon_risk, 3)} />
          <KV k="TF-IDF + LogReg risk  Σ P·v" v={fmt(l3.ml_risk, 3)} />
          <KV k="Blend  0.6·lex + 0.4·ML" v={fmt(l3.note_risk_score, 3)} />
          <KV k="Negated / dampened terms" v={`${l3.negated_terms ?? 0} / ${l3.dampened_terms ?? 0}`} />
          <KV k="Benign explanation strength" v={fmt(l3.benign_explanation, 2)} />
        </div>
        {l3.ml?.top_ngrams?.length > 0 && (
          <p className="trace-note">
            Top n-grams → {l3.ml.predicted_intent}:{' '}
            {l3.ml.top_ngrams.map((g) => `"${g.ngram}" (${fmt(g.contribution, 2)})`).join(', ')}
          </p>
        )}
      </Section>

      <Section
        n={4}
        icon={Layers}
        title={l4.name}
        status={`R = ${fmt(l4.fused_risk_score, 2)} · ${Math.round(l4.confidence)}%`}
        statusCls={l4.confidence < 70 ? 'st-amber' : 'st-green'}
        defaultOpen
      >
        <p className="mono">{l4.summary}</p>
        <div className="kv-grid">
          <KV k="Thresholds W / A / C" v={`${l4.thresholds.WATCH} / ${l4.thresholds.ACTION_REQUIRED} / ${l4.thresholds.CRITICAL}`} />
          <KV k="Fusion weights T / N" v={`${l4.weights.telemetry} / ${l4.weights.note}`} />
          <KV k="Base severity → final" v={`${l4.base_severity} → ${l4.severity}`} />
        </div>
        {l4.rules_applied?.length > 0 && (
          <>
            <div className="trace-sub">Rules applied</div>
            <ul className="trace-list">
              {l4.rules_applied.map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>
          </>
        )}
        <div className="trace-sub">Confidence = 97 − penalties</div>
        <table className="mini-table">
          <tbody>
            {l4.confidence_breakdown.map((c, i) => (
              <tr key={i}>
                <td>{c.factor}</td>
                <td className="muted">{c.detail}</td>
                <td className="txt-right">{c.penalty > 0 ? `−${fmt(c.penalty, 1)}` : '0'}</td>
              </tr>
            ))}
            <tr className="row-total">
              <td>Confidence</td>
              <td />
              <td className="txt-right">{fmt(l4.confidence, 1)}%</td>
            </tr>
          </tbody>
        </table>
      </Section>
    </section>
  );
}
