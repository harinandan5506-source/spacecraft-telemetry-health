// Horizontal limit bar:  RED | YELLOW | GREEN (soft-limit band) | YELLOW | RED
// The brighter inner band is the context-specific nominal range; the marker
// shows where this pass landed.

function zoneSegments(displayRange, limits) {
  const [lo, hi] = displayRange;
  const clamp = (v) => Math.min(Math.max(v, lo), hi);
  const redLowEnd = limits.red_low ?? lo;
  const yellowLowEnd = limits.yellow_low ?? redLowEnd;
  const yellowHighStart = limits.yellow_high ?? hi;
  const redHighStart = limits.red_high ?? hi;
  return [
    ['red', lo, redLowEnd],
    ['yellow', redLowEnd, yellowLowEnd],
    ['green', yellowLowEnd, yellowHighStart],
    ['yellow', yellowHighStart, redHighStart],
    ['red', redHighStart, hi],
  ]
    .map(([zone, a, b]) => [zone, clamp(a), clamp(b)])
    .filter(([, a, b]) => b > a);
}

const scaleLabel = (v) => (Number.isInteger(v) ? String(v) : v.toFixed(1));

export default function RangeBar({ item }) {
  const { value, display_range: dr, limits, nominal_range: nom, zone, unit } = item;
  const [lo, hi] = dr;
  const toPct = (v) => ((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * 100;
  const segments = zoneSegments(dr, limits);
  const missing = value === null || value === undefined;
  const outOfView = !missing && (value < lo || value > hi);
  const title = [
    `Nominal ${nom[0]}–${nom[1]} ${unit}`,
    limits.yellow_low != null || limits.yellow_high != null
      ? `Soft ${limits.yellow_low ?? '—'} / ${limits.yellow_high ?? '—'}`
      : null,
    limits.red_low != null || limits.red_high != null
      ? `Hard ${limits.red_low ?? '—'} / ${limits.red_high ?? '—'}`
      : null,
  ]
    .filter(Boolean)
    .join(' · ');

  return (
    <div className={`rangebar ${missing ? 'rangebar-missing' : ''}`} title={title}>
      <div className="rangebar-track">
        {segments.map(([z, a, b], i) => (
          <div
            key={i}
            className={`rb-zone rb-${z}`}
            style={{ left: `${toPct(a)}%`, width: `${toPct(b) - toPct(a)}%` }}
          />
        ))}
        <div
          className="rb-nominal"
          style={{ left: `${toPct(nom[0])}%`, width: `${Math.max(toPct(nom[1]) - toPct(nom[0]), 0.8)}%` }}
        />
        {!missing && (
          <div className={`rb-marker rb-marker-${zone.toLowerCase()}`} style={{ left: `${toPct(value)}%` }}>
            {outOfView && <span className="rb-overflow">{value < lo ? '◀' : '▶'}</span>}
          </div>
        )}
        {missing && <div className="rb-nodata">NO DATA</div>}
      </div>
      <div className="rangebar-scale">
        <span>{scaleLabel(lo)}</span>
        <span>{scaleLabel(hi)}</span>
      </div>
    </div>
  );
}
