// Thin fetch wrapper. All paths are relative: Vite proxies /api to FastAPI.

async function request(path, options = {}) {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  let body = null;
  try {
    body = await res.json();
  } catch {
    body = null;
  }
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    if (body?.detail) {
      msg = Array.isArray(body.detail)
        ? body.detail.map((d) => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('; ')
        : String(body.detail);
    }
    throw new Error(msg);
  }
  return body;
}

export const api = {
  health: () => request('/api/health'),
  config: () => request('/api/config'),
  passes: () => request('/api/passes'),
  pass: (id) => request(`/api/passes/${encodeURIComponent(id)}`),
  assess: (payload) => request('/api/assess', { method: 'POST', body: JSON.stringify(payload) }),
  decide: (id, payload) =>
    request(`/api/passes/${encodeURIComponent(id)}/decision`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  auditLog: (passId) =>
    request(`/api/audit-log${passId ? `?pass_id=${encodeURIComponent(passId)}` : ''}`),
  metrics: () => request('/api/metrics'),
};
