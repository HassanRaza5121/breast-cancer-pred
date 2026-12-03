import { useEffect, useMemo, useState } from "react";
import { getModelInfo, getSamples, predict } from "./api";
import { GROUPS, groupOf, labelOf, parseForm } from "./features";

const BAND_TEXT = {
  high: { title: "High risk: flagged as malignant", cls: "high" },
  review: { title: "Borderline: recommend human review", cls: "review" },
  low: { title: "Low risk: predicted benign", cls: "low" },
};

const pct = (x) => `${(x * 100).toFixed(1)}%`;

function Result({ r }) {
  const band = BAND_TEXT[r.risk_band];
  return (
    <section className={`card result ${band.cls}`} aria-live="polite">
      <h2>{band.title}</h2>
      <div className="meter" role="img" aria-label={`Probability of malignancy ${pct(r.probability_malignant)}`}>
        <div className="meter-fill" style={{ width: pct(r.probability_malignant) }} />
        <div className="meter-threshold" style={{ left: pct(r.threshold) }} title={`Decision threshold ${pct(r.threshold)}`} />
      </div>
      <p className="big">{pct(r.probability_malignant)} <span>probability of malignancy</span></p>
      <p className="muted">
        Flag threshold: {pct(r.threshold)} · Model v{r.model_version}
      </p>
      {r.warnings.length > 0 && (
        <ul className="warnings">
          {r.warnings.map((w) => <li key={w}>{w}</li>)}
        </ul>
      )}
      <p className="disclaimer">{r.disclaimer}</p>
    </section>
  );
}

function ModelInfo({ info }) {
  if (!info) return null;
  const t = info.test_metrics, ci = info.test_metrics_ci95;
  const range = (k) => (ci[k] ? ` (95% CI ${pct(ci[k][0])} to ${pct(ci[k][1])})` : "");
  return (
    <aside className="card info">
      <h2>About this model</h2>
      <p className="muted">{info.model_name} · v{info.model_version} · trained on {info.n_train_rows} samples</p>
      <dl>
        <dt>Recall (cancers caught)</dt><dd>{pct(t.recall)}{range("recall")}</dd>
        <dt>Precision</dt><dd>{pct(t.precision)}{range("precision")}</dd>
        <dt>ROC-AUC</dt><dd>{t.roc_auc.toFixed(3)}{range("roc_auc")}</dd>
      </dl>
      <p className="muted small">
        Measured on a held-out test set of only 114 cases, so treat these figures as approximate.
        Performance on other hospitals or equipment is unknown.
      </p>
    </aside>
  );
}

export default function App() {
  const [info, setInfo] = useState(null);
  const [samples, setSamples] = useState({});
  const [form, setForm] = useState({});
  const [errors, setErrors] = useState({});
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("loading"); // loading | ready | scoring | down
  const [apiError, setApiError] = useState("");

  useEffect(() => {
    Promise.all([getModelInfo(), getSamples()])
      .then(([i, s]) => { setInfo(i); setSamples(s); setStatus("ready"); })
      .catch((e) => { setApiError(e.message); setStatus("down"); });
  }, []);

  const names = info?.feature_names ?? [];
  const grouped = useMemo(
    () => GROUPS.map((g) => ({ ...g, fields: names.filter((n) => groupOf(n) === g.key) })),
    [names]
  );

  const loadSample = (kind) => {
    const s = samples[kind];
    if (!s) return;
    setForm(Object.fromEntries(Object.entries(s).map(([k, v]) => [k, String(v)])));
    setErrors({}); setResult(null); setApiError("");
  };

  const onSubmit = async (e) => {
    e.preventDefault();
    const { values, errors: errs } = parseForm(form, names);
    setErrors(errs);
    if (Object.keys(errs).length) { setApiError("Please fix the highlighted fields."); return; }
    setStatus("scoring"); setApiError("");
    try {
      setResult(await predict(values));
    } catch (err) {
      setResult(null); setApiError(err.message);
    } finally {
      setStatus("ready");
    }
  };

  return (
    <main className="container">
      <header>
        <h1>Breast Cancer Diagnosis Assistant</h1>
        <p className="muted">Enter the 30 cell-nucleus measurements from a fine-needle aspirate to estimate malignancy risk.</p>
        <p className="banner" role="note">Demonstration only. Not a medical device. Never use for real diagnosis.</p>
      </header>

      {status === "loading" && <p>Connecting to the model service…</p>}
      {status === "down" && <p className="error" role="alert">Service unavailable: {apiError}</p>}

      {info && (
        <div className="layout">
          <form className="card" onSubmit={onSubmit} noValidate>
            <div className="toolbar">
              <span>Quick fill:</span>
              <button type="button" className="secondary" onClick={() => loadSample("benign")}>Typical benign</button>
              <button type="button" className="secondary" onClick={() => loadSample("malignant")}>Typical malignant</button>
              <button type="button" className="secondary" onClick={() => { setForm({}); setErrors({}); setResult(null); }}>Clear</button>
            </div>

            {grouped.map((g) => (
              <fieldset key={g.key}>
                <legend>{g.title} <small>{g.hint}</small></legend>
                <div className="grid">
                  {g.fields.map((f) => (
                    <label key={f} className={errors[f] ? "invalid" : ""}>
                      <span>{labelOf(f)}</span>
                      <input
                        inputMode="decimal"
                        value={form[f] ?? ""}
                        onChange={(e) => setForm({ ...form, [f]: e.target.value })}
                        aria-invalid={!!errors[f]}
                        aria-describedby={errors[f] ? `${f}-err` : undefined}
                      />
                      {errors[f] && <em id={`${f}-err`}>{errors[f]}</em>}
                    </label>
                  ))}
                </div>
              </fieldset>
            ))}

            {apiError && status !== "down" && <p className="error" role="alert">{apiError}</p>}
            <button type="submit" disabled={status === "scoring"}>
              {status === "scoring" ? "Analyzing…" : "Analyze"}
            </button>
          </form>

          <div className="side">
            {result ? <Result r={result} /> : <section className="card muted">Results will appear here.</section>}
            <ModelInfo info={info} />
          </div>
        </div>
      )}
    </main>
  );
}
