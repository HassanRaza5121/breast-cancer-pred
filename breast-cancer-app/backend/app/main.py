"""FastAPI service. Run: uvicorn app.main:app --host 0.0.0.0 --port 8000"""
from __future__ import annotations

import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from .predictor import InputError, Predictor
from .schemas import BatchRequest, BatchResponse, PredictionRequest, PredictionResponse

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
API_KEY = os.getenv("API_KEY", "")  # empty = auth disabled (local dev only)
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",") if o.strip()]

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, so a bad artifact fails the deploy, not the first user.
    app.state.predictor = Predictor(MODEL_DIR)
    log.info("model loaded: %s v%s", app.state.predictor.meta["model_name"], app.state.predictor.version)
    yield

class StripPrefixMiddleware:
    """Vercel forwards the ORIGINAL path (/api/predict); our routes are /predict."""

    def __init__(self, app, prefix: str = ""):
        self.app = app
        self.prefix = prefix.rstrip("/")

    async def __call__(self, scope, receive, send):
        if self.prefix and scope["type"] in ("http", "websocket"):
            path = scope["path"]
            if path == self.prefix or path.startswith(self.prefix + "/"):
                scope = dict(scope)
                scope["path"] = path[len(self.prefix):] or "/"
                if scope.get("raw_path"):
                    scope["raw_path"] = scope["path"].encode()
        await self.app(scope, receive, send)
app = FastAPI(
    title="Breast Cancer Diagnosis API",
    version="1.0.0",
    description="Decision-support demo. Not a medical device.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

app.add_middleware(StripPrefixMiddleware, prefix=os.getenv("STRIP_PREFIX", ""))
@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = rid
    # Never log feature values: they are medical data.
    log.info("rid=%s %s %s -> %s %.1fms", rid, request.method, request.url.path, response.status_code, ms)
    return response


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    if API_KEY and not (x_api_key and secrets.compare_digest(x_api_key, API_KEY)):
        raise HTTPException(status_code=401, detail="invalid or missing API key")


def get_predictor(request: Request) -> Predictor:
    return request.app.state.predictor


# ----------------------------------------------------------------------------- ops
@app.get("/health", tags=["ops"])
def health():
    """Liveness: process is up."""
    return {"status": "ok"}


@app.get("/ready", tags=["ops"])
def ready(request: Request):
    """Readiness: model is loaded and can score. Use this for load-balancer checks."""
    p: Predictor | None = getattr(request.app.state, "predictor", None)
    if p is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ready", "model_version": p.version}


# ----------------------------------------------------------------------------- API
@app.get("/model-info", tags=["model"])
def model_info(p: Predictor = Depends(get_predictor)):
    return p.info()


@app.get("/samples", tags=["model"])
def samples(p: Predictor = Depends(get_predictor)):
    """Typical benign/malignant example inputs, for demos and smoke tests."""
    return p.samples


@app.post("/predict", response_model=PredictionResponse, tags=["model"], dependencies=[Depends(require_key)])
def predict(body: PredictionRequest, p: Predictor = Depends(get_predictor)):
    try:
        return p.predict(body.features)
    except InputError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.post("/predict/batch", response_model=BatchResponse, tags=["model"], dependencies=[Depends(require_key)])
def predict_batch(body: BatchRequest, p: Predictor = Depends(get_predictor)):
    try:
        return {"results": p.predict_batch(body.rows)}
    except InputError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
