import { FileText, Tag } from 'lucide-react';
import { TAG_META, SUBSYSTEM_META, fmt } from '../constants.js';

function buildSegments(text, phrases) {
  const segs = [];
  let cursor = 0;
  [...phrases]
    .sort((a, b) => a.start - b.start)
    .forEach((m) => {
      if (m.start < cursor) return;
      if (m.start > cursor) segs.push({ text: text.slice(cursor, m.start) });
      segs.push({ text: text.slice(m.start, m.end), match: m });
      cursor = m.end;
    });
  if (cursor < text.length) segs.push({ text: text.slice(cursor) });
  return segs;
}

export default function NoteIntelligence({ analysis, layer3 }) {
  const text = analysis?.text || '';
  const phrases = analysis?.matched_phrases || [];
  const segs = buildSegments(text, phrases);
  const subs = analysis?.detected_subsystems || [];
  const probs = layer3?.ml?.intent_probabilities || {};
  const predicted = layer3?.ml?.predicted_intent;

  return (
    <section className="panel note-panel">
      <div className="panel-title">
        <FileText size={15} /> Operator Note Intelligence
      </div>
      {text ? (
        <blockquote className="note-text">
          {segs.map((s, i) =>
            s.match ? (
              <mark
                key={i}
                className={`hl ${TAG_META[s.match.tag]?.cls || ''}`}
                title={`${TAG_META[s.match.tag]?.label || s.match.tag}${s.match.reason ? ` — ${s.match.reason}` : ''}${
                  s.match.weight ? ` (risk weight ${s.match.weight})` : ''
                }`}
              >
                {s.text}
              </mark>
            ) : (
              <span key={i}>{s.text}</span>
            ),
          )}
        </blockquote>
      ) : (
        <div className="note-empty">No operator note for this pass.</div>
      )}

      <div className="note-legend">
        <span><mark className="hl hl-fault">fault</mark></span>
        <span><mark className="hl hl-caution">caution</mark></span>
        <span><mark className="hl hl-hedge">uncertain</mark></span>
        <span><mark className="hl hl-negated">negated</mark></span>
        <span><mark className="hl hl-dampened">dampened</mark></span>
        <span><mark className="hl hl-benign">benign / planned</mark></span>
      </div>

      <div className="note-meta">
        <div className="note-subs">
          <Tag size={13} />
          {subs.length ? (
            subs.map((s) => (
              <span key={s} className="chip chip-sub">
                {SUBSYSTEM_META[s]?.label || s}
              </span>
            ))
          ) : (
            <span className="muted">no subsystem mentioned</span>
          )}
        </div>
        {predicted && (
          <div className="intent-bars">
            {Object.entries(probs)
              .sort((a, b) => b[1] - a[1])
              .map(([k, v]) => (
                <div key={k} className={`intent-bar ${k === predicted ? 'intent-top' : ''}`}>
                  <span className="intent-name">{k}</span>
                  <span className="intent-track">
                    <span className="intent-fill" style={{ width: `${v * 100}%` }} />
                  </span>
                  <span className="intent-val">{fmt(v, 2)}</span>
                </div>
              ))}
          </div>
        )}
      </div>
    </section>
  );
}
