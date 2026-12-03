// All calls go through /api (proxied by Vite in dev and nginx in production).
// No API key lives in the browser: nginx injects it server-side.
const BASE = import.meta.env.VITE_API_BASE ?? "/api";

async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(`${BASE}${path}`, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
  } catch {
    throw new Error("Cannot reach the server. Check your connection and try again.");
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d) => d.msg).join("; ");
    } catch { /* non-JSON error body */ }
    throw new Error(detail);
  }
  return res.json();
}

export const getModelInfo = () => request("/model-info");
export const getSamples = () => request("/samples");
export const predict = (features) =>
  request("/predict", { method: "POST", body: JSON.stringify({ features }) });
