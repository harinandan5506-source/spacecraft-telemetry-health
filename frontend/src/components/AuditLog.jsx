import { useEffect, useState } from 'react';
import { RefreshCw, Lock, ScrollText } from 'lucide-react';
import SeverityPill from './SeverityPill.jsx';
import { api } from '../api.js';
import { fmtTime } from '../constants.js';

export default function AuditLog({ refreshKey, onOpenPass }) {
  const [rows, setRows] = useState([]);
  const [filter, setFilter] = useState('');
  const [error, setError] = useState(null);

  async function load() {
    try {
      setError(null);
      const d = await api.auditLog();
      setRows(d.entries);
    } catch (e) {
      setError(e.message);
    }
  }
  useEffect(() => {
    load();
  }, [refreshKey]);

  const shown = rows.filter((r) => !filter || r.pass_id.toLowerCase().includes(filter.toLowerCase()));
  const overrides = rows.filter((r) => r.operator_action === 'OVERRIDDEN').length;

  return (
    <div className="page">
      <div className="page-head">
        <ScrollText size={18} />
        <h2>Operator Audit Log</h2>
        <span className="chip">
          <Lock size={12} /> append-only · UPDATE/DELETE blocked by SQLite triggers
        </span>
        <span className="page-spacer" />
        <span className="muted">
          {rows.length} decision{rows.length === 1 ? '' : 's'} · {overrides} override{overrides === 1 ? '' : 's'}
        </span>
        <input className="page-filter" placeholder="Filter by pass id" value={filter} onChange={(e) => setFilter(e.target.value)} />
        <button className="btn btn-ghost" onClick={load}>
          <RefreshCw size={15} /> Refresh
        </button>
      </div>
      {error && <div className="actionbar-error">{error}</div>}
      <div className="panel table-panel">
        <table className="data-table">
          <thead>
            <tr>
              <th>#</th>
              <th>Timestamp (UTC)</th>
              <th>Pass</th>
              <th>AI severity</th>
              <th>AI conf.</th>
              <th>Operator action</th>
              <th>Final severity</th>
              <th>Justification</th>
              <th>Operator</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((r) => (
              <tr key={r.id}>
                <td className="muted">{r.id}</td>
                <td className="mono">{fmtTime(r.timestamp)}</td>
                <td>
                  <button className="link" onClick={() => onOpenPass(r.pass_id)}>
                    {r.pass_id}
                  </button>
                </td>
                <td><SeverityPill severity={r.ai_severity} /></td>
                <td className="mono">{r.ai_confidence != null ? `${Math.round(r.ai_confidence)}%` : '—'}</td>
                <td>
                  <span className={`status-chip status-${r.operator_action.toLowerCase()}`}>{r.operator_action}</span>
                </td>
                <td><SeverityPill severity={r.final_severity} /></td>
                <td className="reason-cell">{r.operator_reason || <span className="muted">—</span>}</td>
                <td className="muted">{r.operator_id}</td>
              </tr>
            ))}
            {shown.length === 0 && (
              <tr>
                <td colSpan={9} className="empty-row">
                  No operator decisions recorded yet. Confirm or override a pass in the Pass Console.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
