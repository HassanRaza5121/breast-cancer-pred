# Deployment, Testing and Production Guide

## 1. Architecture

```
Browser (React SPA)
   │  HTTPS
   ▼
Reverse proxy (nginx in the frontend container, or your cloud load balancer)
   │  • serves static React build        • rate limits /api
   │  • injects X-API-Key server-side    • security headers
   ▼  /api/*  →  /
FastAPI (uvicorn)  ──►  Predictor  ──►  models/model.joblib  (sklearn Pipeline: scaler + classifier)
   │                                    models/metadata.json  (threshold, features, metrics, versions)
   └─ /health /ready /model-info /samples /predict /predict/batch
```

Design decisions worth knowing:

| Decision | Why |
|---|---|
| Scaler and classifier saved as **one Pipeline** | Serving cannot apply different preprocessing than training (the #1 cause of silent ML bugs). |
| Model loaded **once at startup** | A bad artifact fails the deploy, not the first user. |
| Feature list lives in `metadata.json`, not in code | Retraining with new features needs no API change. |
| API key added by **nginx**, not by the browser | Anything in a JS bundle is public. |
| Threshold stored in metadata | Clinical team can change sensitivity without retraining. |
| Feature values are **never logged** | They are medical data. |
| Out-of-range inputs produce **warnings**, not silent scores | The model extrapolates badly outside its training data. |

## 2. Run it locally

```bash
# 1. Train: open notebooks/breast_cancer_pipeline.ipynb and Run All.
#    (Optional) put your Kaggle file at data/data.csv; otherwise the bundled copy is used.
#    This writes backend/models/{model.joblib, metadata.json, reference_stats.json, samples.json}

# 2. Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
uvicorn app.main:app --reload            # http://localhost:8000/docs  (interactive API docs)

# 3. Frontend (second terminal)
cd frontend
npm install                              # commit the generated package-lock.json
npm run dev                              # http://localhost:5173 (proxies /api to :8000)
npm test

# 4. Whole stack in containers, as it will run in production
cp .env.example .env                     # set a real API_KEY
docker compose up --build                # http://localhost:8080
```

**Important:** `scikit-learn`, `numpy`, `pandas`, `joblib` in `backend/requirements.txt` are pinned to the exact versions recorded in `metadata.json`. A pickled model is only guaranteed to load on the version that saved it, and a unit test enforces this. If you retrain on a different environment, update the pins.

## 3. Testing strategy

| Layer | What it proves | Where | When |
|---|---|---|---|
| **Unit**: predictor | validation, risk bands, feature-order independence, determinism, monotonic sanity | `backend/tests/test_predictor.py` | every commit |
| **Contract**: schemas and API | request/response shapes, 422 on bad input, 401 without key, ops endpoints | `test_schemas.py`, `test_api.py` | every commit |
| **Model quality gate** | shipped artifact still meets minimum AUC/recall; catches a broken or wrong model file | `test_model_quality_gate` | every commit and every retrain |
| **Frontend component** | form validation, success path, server error, API-down message | `frontend/src/App.test.jsx` | every commit |
| **End-to-end smoke** | real containers, real nginx → API path, benign and malignant samples classify correctly | CI job `integration` | every PR |
| **Load** | latency under concurrency | k6, below | before each release |
| **Manual / UAT** | wording, accessibility, clinician review | staging | before go-live |

Load test (the model scores in about 1 ms, so the network and JSON handling dominate):

```js
// loadtest.js — run: k6 run -e BASE=https://staging.example.com loadtest.js
import http from "k6/http"; import { check } from "k6";
export const options = { vus: 50, duration: "60s", thresholds: { http_req_duration: ["p(95)<200"], http_req_failed: ["rate<0.01"] } };
const sample = JSON.parse(open("./backend/models/samples.json")).malignant;
export default () => {
  const r = http.post(`${__ENV.BASE}/api/predict`, JSON.stringify({ features: sample }), { headers: { "Content-Type": "application/json" } });
  check(r, { ok: (x) => x.status === 200 });
};
```

Note nginx rate-limits to 30 req/min per IP; raise it (or run the test from an allow-listed IP) for load testing.

## 4. Environments and release flow

```
feature branch ─PR─► CI (lint, unit, contract, quality gate, build, e2e) ─merge─► main
                                                                               │
                              image tagged with git SHA pushed to registry ◄───┘
                                       │
                          auto-deploy ► STAGING ── smoke + load + UAT ── manual approval ──► PRODUCTION
```

- **Immutable images** tagged with the commit SHA. Never deploy `latest`.
- **Promote the same image** from staging to production; do not rebuild.
- **Rollback** = redeploy the previous SHA (one command). Keep the last 5 images.
- Protect `main` (required reviews and passing CI). Require approval on the `production` environment in GitHub.

## 5. Production deployment options

Pick by team size and need. All three use the same containers.

| Option | Good for | Outline |
|---|---|---|
| **A. Single VM + docker compose** | MVP, demo, low traffic. Cheapest and simplest. | VM → install Docker → clone repo → `.env` → `docker compose up -d`. Put **Caddy** or a cloud LB in front for automatic HTTPS. |
| **B. Managed containers** (Cloud Run, Azure Container Apps, AWS ECS/Fargate) **Recommended for a real launch** | Autoscaling, managed TLS, zero server patching | Push the two images; backend is a private service, frontend public; set `API_KEY` and `BACKEND_URL` as secrets/env; health check = `/ready`; min 2 instances for availability. |
| **C. Kubernetes** | Many services, platform team exists | 2 Deployments + Services + Ingress (TLS via cert-manager), HPA on CPU, readiness probe `/ready`, liveness `/health`, secret for `API_KEY`. Do not start here. |

Minimum production checklist (all options):
1. **HTTPS only**, HSTS enabled at the load balancer.
2. `API_KEY` is a long random secret stored in the platform's secret manager, rotated periodically.
3. `ALLOWED_ORIGINS` set to your real domain only (not `*`).
4. Backend not exposed publicly; only the proxy reaches it.
5. Container runs **non-root** (already done) with a read-only filesystem.
6. At least **2 replicas** and rolling deploys; health checks wired to `/ready`.
7. Backups are unnecessary (stateless), but the model artifacts are versioned in the registry or storage.

## 6. Monitoring and operations

**Service health** (alert on these):
- p95 latency, 5xx rate, 422 rate (a spike usually means the frontend and model feature lists diverged), container restarts.
- Add `prometheus-fastapi-instrumentator` for `/metrics` and use Grafana, or use your cloud's built-in metrics.
- Logs already carry a request ID, method, path, status, latency (and no medical data). Ship them to a central store.

**Model health** (what plain monitoring misses):
- **Prediction drift:** track the share of "high" predictions and the mean probability per day. The training set was about 37% malignant; a sustained large departure means the incoming population differs.
- **Input drift:** compare incoming feature distributions to `reference_stats.json` (the API already emits out-of-range warnings; count them).
- **Ground truth feedback:** the only real accuracy measure. Where possible, store the eventual pathology result against each prediction ID and compute recall and precision monthly. Without this loop you are flying blind.

**Retraining:** re-run the notebook (parameterise it with papermill or turn it into a script) → new artifacts → CI quality gate → staging → compare against the current production model on the same held-out data → promote. Version artifacts with a model registry (MLflow or cloud-native) once you have more than one model version.

## 7. Security and compliance (do not skip: this is medical software)

- **This model is a demo**: 569 rows, one data source, no external validation. Test recall is about 95% with a 95% confidence interval reaching down to about 88%. It must not drive real clinical decisions.
- Using it with real patient data triggers **health-privacy law** (HIPAA, GDPR, or your local equivalent): data processing agreements, encryption at rest and in transit, access control, audit trail, retention policy. Clinical use of predictive software can also require **regulatory clearance** (for example as Software as a Medical Device).
- Add real **user authentication** (OAuth/OIDC, for example Auth0, Azure AD or Keycloak) before any non-demo use; the shared API key only protects the demo from random internet traffic.
- Keep the disclaimer visible in the UI and API responses (already implemented).
- Dependency hygiene: enable Dependabot and `pip-audit` / `npm audit` in CI; rebuild images regularly.

## 8. Go-live checklist

- [ ] CI green; `package-lock.json` committed
- [ ] Staging soak test passed (k6 p95 under 200 ms, errors under 1%)
- [ ] Secrets in secret manager; `.env` not in git
- [ ] HTTPS, CORS and rate limits verified from the internet
- [ ] Alerts configured and a test alert received
- [ ] Rollback rehearsed once
- [ ] Clinical/domain reviewer has signed off the wording, threshold and disclaimer
- [ ] Runbook written: who is on call and how to roll back or disable `/predict`
