# Breast Cancer Diagnosis: Full-Stack ML Application

End-to-end project: notebook (EDA → 5 models → evaluation → export), FastAPI service, React UI, Docker, CI.

```
notebooks/breast_cancer_pipeline.ipynb   EDA, model comparison, tuning, evaluation, artifact export
backend/                                 FastAPI app, tests, Dockerfile, pinned requirements
  app/predictor.py                       framework-free model wrapper (validation, risk bands)
  models/                                model.joblib + metadata.json + reference_stats.json + samples.json
frontend/                                React (Vite) UI, tests, nginx Dockerfile
docker-compose.yml  .github/workflows/ci.yml  DEPLOYMENT.md
```

Quick start: see section 2 of [DEPLOYMENT.md](DEPLOYMENT.md). It also covers testing, environments, production options, monitoring and a go-live checklist.

> Demonstration only. Not a medical device.
