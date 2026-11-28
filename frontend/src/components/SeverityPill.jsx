import { SEVERITY } from '../constants.js';

export default function SeverityPill({ severity, size = 'sm', short = false }) {
  const meta = SEVERITY[severity];
  if (!meta) return <span className="pill pill-none">—</span>;
  return (
    <span className={`pill pill-${meta.cls} pill-${size}`}>
      <span className="pill-dot" />
      {short ? meta.short : meta.label}
    </span>
  );
}
