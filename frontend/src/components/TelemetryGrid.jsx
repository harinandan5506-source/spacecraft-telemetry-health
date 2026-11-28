import RangeBar from './RangeBar.jsx';
import { SUBSYSTEMS, SUBSYSTEM_META, fmt } from '../constants.js';

const ZONE_RANK = { GREEN: 0, MISSING: 1, YELLOW: 2, RED: 3 };

function worstZone(items) {
  return items.reduce((w, i) => (ZONE_RANK[i.zone] > ZONE_RANK[w] ? i.zone : w), 'GREEN');
}

function ParamRow({ item }) {
  const dz = item.directional_z ?? 0;
  const zCls = dz >= 2.5 ? 'z-hi' : dz >= 1.5 ? 'z-mid' : 'z-lo';
  return (
    <div className="param-row">
      <div className="param-head">
        <span className="param-label">{item.label}</span>
        <span className={`param-value zone-${item.zone.toLowerCase()}`}>
          {item.value === null ? 'NO DATA' : fmt(item.value, item.decimals)}
          {item.value !== null && <small>{item.unit}</small>}
        </span>
      </div>
      <RangeBar item={item} />
      <div className="param-foot">
        <span>
          nominal {fmt(item.nominal_range[0], item.decimals)}–{fmt(item.nominal_range[1], item.decimals)}
          {' · '}exp {fmt(item.expected, item.decimals)}
        </span>
        <span className={`zchip ${zCls}`} title={`Context z-score (harmful direction: ${item.risk_direction})`}>
          z {item.z_score === null ? '—' : (item.z_score >= 0 ? '+' : '') + fmt(item.z_score, 1)}
        </span>
      </div>
    </div>
  );
}

export default function TelemetryGrid({ parameters, phase }) {
  return (
    <section className="telemetry-grid">
      {SUBSYSTEMS.map((s) => {
        const items = parameters.filter((p) => p.subsystem === s);
        const meta = SUBSYSTEM_META[s];
        const Icon = meta.icon;
        const wz = worstZone(items);
        return (
          <div key={s} className={`panel subsystem-card sub-${wz.toLowerCase()}`}>
            <div className="sub-head">
              <Icon size={16} />
              <span className="sub-name">{meta.label}</span>
              <span className="sub-full">{meta.full}</span>
              <span className={`sub-status zone-${wz.toLowerCase()}`}>{wz === 'GREEN' ? 'IN LIMITS' : wz}</span>
            </div>
            {items.map((i) => (
              <ParamRow key={i.parameter} item={i} />
            ))}
          </div>
        );
      })}
      <div className="grid-legend">
        <span><i className="lg lg-green" /> inside soft limits</span>
        <span><i className="lg lg-nominal" /> {phase === 'ECLIPSE' ? 'eclipse' : 'sunlight'} nominal band</span>
        <span><i className="lg lg-yellow" /> soft (yellow) excursion</span>
        <span><i className="lg lg-red" /> hard (red) OOL</span>
      </div>
    </section>
  );
}
