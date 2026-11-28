import { Zap, Thermometer, Radio, Crosshair } from 'lucide-react';

export const SEVERITY_ORDER = ['NOMINAL', 'WATCH', 'ACTION_REQUIRED', 'CRITICAL'];

export const SEVERITY = {
  NOMINAL: { label: 'NOMINAL', short: 'NOM', cls: 'nominal', directive: 'Routine pass — log and continue.' },
  WATCH: { label: 'WATCH', short: 'WCH', cls: 'watch', directive: 'Minor deviation or ambiguity — monitor next pass.' },
  ACTION_REQUIRED: { label: 'ACTION REQUIRED', short: 'ACT', cls: 'action', directive: 'Confirmed degradation — schedule check, notify FE.' },
  CRITICAL: { label: 'CRITICAL', short: 'CRT', cls: 'critical', directive: 'Immediate ground intervention / safe-mode prep.' },
};

export const SUBSYSTEMS = ['EPS', 'THERMAL', 'COMMS', 'ADCS'];

export const SUBSYSTEM_META = {
  EPS: { label: 'EPS', full: 'Electrical Power', icon: Zap },
  THERMAL: { label: 'THERMAL', full: 'Thermal Control', icon: Thermometer },
  COMMS: { label: 'COMMS', full: 'Communications', icon: Radio },
  ADCS: { label: 'ADCS', full: 'Attitude Control', icon: Crosshair },
};

// How each NLP tag is highlighted in the operator note.
export const TAG_META = {
  FAULT: { cls: 'hl-fault', label: 'Fault cue' },
  CAUTION: { cls: 'hl-caution', label: 'Caution cue' },
  HEDGE: { cls: 'hl-hedge', label: 'Uncertainty / hedge' },
  NEGATED: { cls: 'hl-negated', label: 'Negated risk term' },
  DAMPENED: { cls: 'hl-dampened', label: 'Risk dampened by context' },
  BENIGN: { cls: 'hl-benign', label: 'Benign / routine' },
  CONTEXT: { cls: 'hl-benign', label: 'Planned / expected activity' },
  RESOLUTION: { cls: 'hl-benign', label: 'Resolution / explanation' },
};

export function fmt(v, decimals = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return Number(v).toFixed(decimals);
}

export function pct(v, decimals = 0) {
  if (v === null || v === undefined) return '—';
  return `${(Number(v) * 100).toFixed(decimals)}%`;
}

export function fmtTime(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toISOString().replace('T', ' ').slice(0, 16) + 'Z';
}

export const LIVE_DEFAULTS = {
  pass_id: 'LIVE-SIM',
  orbit_phase: 'SUNLIGHT',
  elevation_deg: 45,
  pass_duration_sec: 480,
  battery_voltage_v: 27.9,
  bus_current_a: 1.55,
  solar_array_power_w: 56,
  battery_temp_c: 20,
  transceiver_temp_c: 30,
  downlink_snr_db: 14.5,
  packet_loss_pct: 0.5,
  pointing_error_deg: 0.5,
  reaction_wheel_rpm: 1900,
  operator_note: 'Routine pass. Telemetry within expected bands, no anomalies observed.',
};
