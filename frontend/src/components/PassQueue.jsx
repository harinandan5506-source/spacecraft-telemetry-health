import { useMemo, useState } from 'react';
import { Search, Sun, Moon, Pin, ShieldAlert, History } from 'lucide-react';
import SeverityPill from './SeverityPill.jsx';
import { SEVERITY, SEVERITY_ORDER } from '../constants.js';

function QueueItem({ p, selected, onSelect }) {
  const lowConf = p.confidence != null && p.confidence < 70;
  return (
    <button className={`queue-item ${selected ? 'selected' : ''} qi-${SEVERITY[p.ai_severity]?.cls || 'none'}`} onClick={() => onSelect(p.pass_id)}>
      <div className="qi-top">
        <span className="qi-phase" title={p.orbit_phase}>
          {p.orbit_phase === 'ECLIPSE' ? <Moon size={14} /> : <Sun size={14} />}
        </span>
        <span className="qi-id">{p.pass_id}</span>
        {p.hard_limit_override && <ShieldAlert size={14} className="txt-red" title="Hard-limit override" />}
        <span className="qi-spacer" />
        <SeverityPill severity={p.ai_severity} short />
      </div>
      {p.is_showcase && <div className="qi-title">{p.showcase_title}</div>}
      <div className="qi-bottom">
        <span className={`qi-conf ${lowConf ? 'txt-amber' : ''}`}>{p.confidence != null ? `${Math.round(p.confidence)}% conf` : '—'}</span>
        <span className={`status-chip status-${p.confirmation_status.toLowerCase()}`}>
          {p.confirmation_status}
          {p.confirmation_status === 'OVERRIDDEN' && p.final_severity ? ` → ${SEVERITY[p.final_severity].short}` : ''}
        </span>
      </div>
    </button>
  );
}

export default function PassQueue({ passes, selectedId, onSelect }) {
  const [query, setQuery] = useState('');
  const [sev, setSev] = useState('ALL');
  const [status, setStatus] = useState('ALL');
  const [phase, setPhase] = useState('ALL');

  const filtered = useMemo(
    () =>
      passes.filter(
        (p) =>
          (!query || p.pass_id.toLowerCase().includes(query.toLowerCase()) ||
            (p.showcase_title || '').toLowerCase().includes(query.toLowerCase())) &&
          (sev === 'ALL' || p.ai_severity === sev) &&
          (status === 'ALL' || p.confirmation_status === status) &&
          (phase === 'ALL' || p.orbit_phase === phase),
      ),
    [passes, query, sev, status, phase],
  );
  const showcase = filtered.filter((p) => p.is_showcase);
  const history = filtered.filter((p) => !p.is_showcase);
  const pending = passes.filter((p) => p.confirmation_status === 'PENDING').length;

  return (
    <aside className="queue">
      <div className="queue-header">
        <div className="queue-title">
          Pass Queue <span className="muted">{passes.length} · {pending} pending</span>
        </div>
        <label className="search">
          <Search size={14} />
          <input placeholder="Search pass id / title" value={query} onChange={(e) => setQuery(e.target.value)} />
        </label>
        <div className="filter-row">
          {['ALL', ...SEVERITY_ORDER].map((s) => (
            <button key={s} className={`fchip ${sev === s ? 'active' : ''} ${s !== 'ALL' ? `fchip-${SEVERITY[s].cls}` : ''}`} onClick={() => setSev(s)}>
              {s === 'ALL' ? 'All' : SEVERITY[s].short}
            </button>
          ))}
        </div>
        <div className="filter-row">
          <select value={status} onChange={(e) => setStatus(e.target.value)}>
            <option value="ALL">Any status</option>
            <option value="PENDING">Pending</option>
            <option value="CONFIRMED">Confirmed</option>
            <option value="OVERRIDDEN">Overridden</option>
          </select>
          <select value={phase} onChange={(e) => setPhase(e.target.value)}>
            <option value="ALL">Any phase</option>
            <option value="SUNLIGHT">Sunlight</option>
            <option value="ECLIPSE">Eclipse</option>
          </select>
        </div>
      </div>
      <div className="queue-list">
        {showcase.length > 0 && (
          <div className="queue-section">
            <Pin size={12} /> SHOWCASE PASSES
          </div>
        )}
        {showcase.map((p) => (
          <QueueItem key={p.pass_id} p={p} selected={p.pass_id === selectedId} onSelect={onSelect} />
        ))}
        <div className="queue-section">
          <History size={12} /> HISTORICAL ({history.length})
        </div>
        {history.map((p) => (
          <QueueItem key={p.pass_id} p={p} selected={p.pass_id === selectedId} onSelect={onSelect} />
        ))}
        {filtered.length === 0 && <div className="queue-empty">No passes match the filters.</div>}
      </div>
    </aside>
  );
}
