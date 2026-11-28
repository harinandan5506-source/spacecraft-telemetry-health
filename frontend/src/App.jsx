import { useCallback, useEffect, useState } from 'react';
import { Satellite, Gauge, SlidersHorizontal, ScrollText, BarChart3, Wifi, WifiOff } from 'lucide-react';
import PassQueue from './components/PassQueue.jsx';
import AssessmentWorkspace from './components/AssessmentWorkspace.jsx';
import ActionBar from './components/ActionBar.jsx';
import LiveSimulator from './components/LiveSimulator.jsx';
import AuditLog from './components/AuditLog.jsx';
import MetricsView from './components/MetricsView.jsx';
import { api } from './api.js';

const TABS = [
  { id: 'console', label: 'Pass Console', icon: Gauge },
  { id: 'simulator', label: 'Live Simulator', icon: SlidersHorizontal },
  { id: 'audit', label: 'Audit Log', icon: ScrollText },
  { id: 'metrics', label: 'Validation', icon: BarChart3 },
];

function UtcClock() {
  const [now, setNow] = useState(new Date());
  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(t);
  }, []);
  return <span className="utc">{now.toISOString().slice(11, 19)} UTC</span>;
}

export default function App() {
  const [tab, setTab] = useState('console');
  const [config, setConfig] = useState(null);
  const [passes, setPasses] = useState([]);
  const [selectedId, setSelectedId] = useState('PASS-101');
  const [detail, setDetail] = useState(null);
  const [online, setOnline] = useState(null);
  const [error, setError] = useState(null);
  const [auditKey, setAuditKey] = useState(0);

  const loadPasses = useCallback(async () => {
    const d = await api.passes();
    setPasses(d.passes);
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const [cfg] = await Promise.all([api.config(), loadPasses()]);
        setConfig(cfg);
        setOnline(true);
      } catch (e) {
        setOnline(false);
        setError(`Cannot reach the backend (${e.message}). Start it with: uvicorn main:app --reload --port 8000`);
      }
    })();
  }, [loadPasses]);

  useEffect(() => {
    if (!selectedId || online === false) return;
    let cancelled = false;
    api
      .pass(selectedId)
      .then((d) => !cancelled && setDetail(d))
      .catch((e) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, [selectedId, online]);

  async function decide(payload) {
    const res = await api.decide(selectedId, payload);
    setDetail(res);
    await loadPasses();
    setAuditKey((k) => k + 1);
  }

  function openPass(id) {
    setSelectedId(id);
    setTab('console');
  }

  const threshold = config?.low_confidence_threshold ?? 70;
  const showcase = passes.filter((p) => p.is_showcase);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <Satellite size={20} />
          <div>
            <div className="brand-title">TELEMETRY HEALTH ASSESSMENT</div>
            <div className="brand-sub">LEO Ground Segment · Decision Support Console</div>
          </div>
        </div>
        <nav className="tabs">
          {TABS.map((t) => {
            const Icon = t.icon;
            return (
              <button key={t.id} className={`tab ${tab === t.id ? 'active' : ''}`} onClick={() => setTab(t.id)}>
                <Icon size={15} /> {t.label}
              </button>
            );
          })}
        </nav>
        <div className="topbar-right">
          <span className={`link-status ${online ? 'on' : online === false ? 'off' : ''}`}>
            {online === false ? <WifiOff size={14} /> : <Wifi size={14} />}
            {online === null ? 'CONNECTING' : online ? 'BACKEND LINK' : 'NO LINK'}
          </span>
          <UtcClock />
        </div>
      </header>

      {error && (
        <div className="global-error" onClick={() => setError(null)}>
          {error}
        </div>
      )}

      {tab === 'console' && (
        <div className="console">
          <PassQueue passes={passes} selectedId={selectedId} onSelect={setSelectedId} />
          <main className="console-main">
            <div className="console-scroll">
              {detail?.assessment ? (
                <AssessmentWorkspace
                  key={detail.pass.pass_id}
                  assessment={detail.assessment}
                  pass={detail.pass}
                  confirmation={detail.confirmation}
                  threshold={threshold}
                />
              ) : (
                <div className="empty-state">{online === false ? 'Backend offline.' : 'Loading assessment…'}</div>
              )}
            </div>
            {detail?.assessment && (
              <ActionBar
                key={detail.pass.pass_id}
                assessment={detail.assessment}
                confirmation={detail.confirmation}
                minChars={config?.min_override_reason_chars ?? 10}
                onDecide={decide}
              />
            )}
          </main>
        </div>
      )}
      {tab === 'simulator' && <LiveSimulator config={config} showcase={showcase} threshold={threshold} />}
      {tab === 'audit' && <AuditLog refreshKey={auditKey} onOpenPass={openPass} />}
      {tab === 'metrics' && <MetricsView />}
    </div>
  );
}
