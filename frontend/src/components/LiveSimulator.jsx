import { useEffect, useState } from 'react';
import { Play, Sun, Moon, RotateCcw, SlidersHorizontal } from 'lucide-react';
import AssessmentWorkspace from './AssessmentWorkspace.jsx';
import { api } from '../api.js';
import { LIVE_DEFAULTS, SUBSYSTEMS, SUBSYSTEM_META } from '../constants.js';

function step(decimals) {
  return decimals <= 0 ? 10 : 1 / 10 ** decimals;
}

export default function LiveSimulator({ config, showcase, threshold }) {
  const [form, setForm] = useState(LIVE_DEFAULTS);
  const [dropped, setDropped] = useState({});
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const params = config?.parameters || {};
  const fields = config?.telemetry_fields || [];

  const set = (k, v) => setForm((f) => ({ ...f, [k]: v }));

  async function run(current = form, drops = dropped) {
    setBusy(true);
    setError(null);
    try {
      const payload = { ...current };
      fields.forEach((f) => {
        payload[f] = drops[f] ? null : Number(current[f]);
      });
      payload.elevation_deg = Number(current.elevation_deg);
      payload.pass_duration_sec = Number(current.pass_duration_sec);
      setResult(await api.assess(payload));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function loadPreset(id) {
    if (!id) return;
    try {
      const { pass } = await api.pass(id);
      const next = { ...LIVE_DEFAULTS, pass_id: `SIM-${id}` };
      const drops = {};
      ['orbit_phase', 'elevation_deg', 'pass_duration_sec', 'operator_note', ...fields].forEach((k) => {
        if (pass[k] === null || pass[k] === undefined) {
          if (fields.includes(k)) drops[k] = true;
        } else next[k] = pass[k];
      });
      setForm(next);
      setDropped(drops);
      run(next, drops);
    } catch (e) {
      setError(e.message);
    }
  }

  useEffect(() => {
    if (fields.length) run();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fields.length]);

  return (
    <div className="sim">
      <aside className="sim-controls">
        <div className="sim-head">
          <SlidersHorizontal size={16} /> Live Simulator
        </div>
        <div className="sim-row">
          <select defaultValue="" onChange={(e) => loadPreset(e.target.value)}>
            <option value="">Load showcase preset…</option>
            {showcase.map((p) => (
              <option key={p.pass_id} value={p.pass_id}>
                {p.pass_id} — {p.showcase_title}
              </option>
            ))}
          </select>
          <button className="btn btn-ghost" onClick={() => { setForm(LIVE_DEFAULTS); setDropped({}); }} title="Reset to nominal">
            <RotateCcw size={15} />
          </button>
        </div>

        <div className="phase-toggle">
          {['SUNLIGHT', 'ECLIPSE'].map((ph) => (
            <button key={ph} className={form.orbit_phase === ph ? 'active' : ''} onClick={() => set('orbit_phase', ph)}>
              {ph === 'SUNLIGHT' ? <Sun size={15} /> : <Moon size={15} />} {ph}
            </button>
          ))}
        </div>

        <div className="sim-group">
          <div className="sim-group-title">Pass context</div>
          <Slider label="Max elevation" unit="°" min={0} max={90} step={0.5} value={form.elevation_deg} onChange={(v) => set('elevation_deg', v)} />
          <Slider label="Pass duration" unit="s" min={60} max={900} step={5} value={form.pass_duration_sec} onChange={(v) => set('pass_duration_sec', v)} />
        </div>

        {SUBSYSTEMS.map((s) => (
          <div key={s} className="sim-group">
            <div className="sim-group-title">{SUBSYSTEM_META[s].label} · {SUBSYSTEM_META[s].full}</div>
            {fields
              .filter((f) => params[f]?.subsystem === s)
              .map((f) => {
                const spec = params[f];
                const nom = spec.nominal[form.orbit_phase];
                return (
                  <Slider
                    key={f}
                    label={spec.label}
                    unit={spec.unit}
                    min={spec.display_range[0]}
                    max={spec.display_range[1]}
                    step={step(spec.decimals)}
                    value={form[f]}
                    hint={`nominal ${nom[0]}–${nom[1]}`}
                    dropped={!!dropped[f]}
                    onDrop={() => setDropped((d) => ({ ...d, [f]: !d[f] }))}
                    onChange={(v) => set(f, v)}
                  />
                );
              })}
          </div>
        ))}

        <div className="sim-group">
          <div className="sim-group-title">Operator note</div>
          <textarea rows={4} value={form.operator_note} onChange={(e) => set('operator_note', e.target.value)} maxLength={2000} />
        </div>
        <button className="btn btn-run" onClick={() => run()} disabled={busy}>
          <Play size={16} /> {busy ? 'Assessing…' : 'Run Assessment'}
        </button>
        {error && <div className="actionbar-error">{error}</div>}
      </aside>
      <div className="sim-result">
        {result ? (
          <AssessmentWorkspace
            key={JSON.stringify(result.fused_risk_score) + result.confidence + result.pass_id}
            assessment={result}
            pass={{ elevation_deg: Number(form.elevation_deg), pass_duration_sec: Number(form.pass_duration_sec) }}
            threshold={threshold}
          />
        ) : (
          <div className="empty-state">Adjust telemetry and press Run Assessment.</div>
        )}
        <div className="sim-footnote">Live simulation results are not stored and need no operator confirmation.</div>
      </div>
    </div>
  );
}

function Slider({ label, unit, min, max, step, value, onChange, hint, dropped, onDrop }) {
  return (
    <div className={`slider ${dropped ? 'slider-dropped' : ''}`}>
      <div className="slider-head">
        <span className="slider-label">{label}</span>
        <input
          type="number"
          className="slider-num"
          value={value}
          step={step}
          disabled={dropped}
          onChange={(e) => onChange(e.target.value === '' ? '' : Number(e.target.value))}
        />
        <span className="slider-unit">{unit}</span>
        {onDrop && (
          <button className={`drop-btn ${dropped ? 'active' : ''}`} onClick={onDrop} title="Simulate telemetry dropout (field not received)">
            {dropped ? 'NO DATA' : 'drop'}
          </button>
        )}
      </div>
      <input type="range" min={min} max={max} step={step} value={value === '' ? min : value} disabled={dropped} onChange={(e) => onChange(Number(e.target.value))} />
      {hint && <div className="slider-hint">{hint} {unit}</div>}
    </div>
  );
}
