"""Framework-free model wrapper. Kept separate from FastAPI so it can be unit-tested
and reused (batch jobs, CLI, other servers) without importing a web framework."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

DISCLAIMER = (
    "Decision-support demo trained on a small public dataset. "
    "Not a medical device; do not use for real diagnosis."
)


class InputError(ValueError):
    """Raised when a request cannot be scored (missing/unknown/invalid features)."""


class Predictor:
    def __init__(self, model_dir: str | Path):
        d = Path(model_dir)
        self.model = joblib.load(d / "model.joblib")
        self.meta: dict[str, Any] = json.loads((d / "metadata.json").read_text())
        self.ref: dict[str, dict[str, float]] = json.loads((d / "reference_stats.json").read_text())
        samples = d / "samples.json"
        self.samples: dict[str, dict[str, float]] = json.loads(samples.read_text()) if samples.exists() else {}

        self.feature_names: list[str] = self.meta["feature_names"]
        self.threshold: float = float(self.meta["threshold"])
        self.version: str = self.meta["model_version"]
        bands = self.meta["risk_bands"]
        self._review_lo = float(bands["review"][0])

    # ------------------------------------------------------------------ validation
    def _validate(self, features: dict[str, float]) -> list[str]:
        missing = [f for f in self.feature_names if f not in features]
        unknown = [f for f in features if f not in self.feature_names]
        if missing or unknown:
            parts = []
            if missing:
                parts.append(f"missing features: {missing}")
            if unknown:
                parts.append(f"unknown features: {unknown}")
            raise InputError("; ".join(parts))

        warnings: list[str] = []
        for name in self.feature_names:
            v = features[name]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise InputError(f"'{name}' must be a finite number, got {v!r}")
            if v < 0:
                raise InputError(f"'{name}' cannot be negative (got {v})")
            r = self.ref[name]
            span = (r["max"] - r["min"]) or 1.0
            # Far outside anything seen in training -> prediction is an extrapolation.
            if v < r["min"] - 0.5 * span or v > r["max"] + 0.5 * span:
                warnings.append(
                    f"'{name}'={v:g} is far outside the training range "
                    f"[{r['min']:g}, {r['max']:g}]; treat this prediction with caution."
                )
        return warnings

    # ------------------------------------------------------------------ prediction
    def risk_band(self, p: float) -> str:
        if p >= self.threshold:
            return "high"
        if p >= self._review_lo:
            return "review"
        return "low"

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        return self.predict_batch([features])[0]

    def predict_batch(self, rows: list[dict[str, float]]) -> list[dict[str, Any]]:
        warnings = [self._validate(r) for r in rows]
        frame = pd.DataFrame(rows)[self.feature_names]  # enforce training column order
        probs = self.model.predict_proba(frame)[:, 1]
        out = []
        for p, w in zip(probs, warnings, strict=True):
            p = float(p)
            out.append(
                {
                    "probability_malignant": round(p, 4),
                    "prediction": "malignant" if p >= self.threshold else "benign",
                    "risk_band": self.risk_band(p),
                    "threshold": self.threshold,
                    "model_version": self.version,
                    "warnings": w,
                    "disclaimer": DISCLAIMER,
                }
            )
        return out

    # ------------------------------------------------------------------ info
    def info(self) -> dict[str, Any]:
        m = self.meta
        return {
            "model_name": m["model_name"],
            "model_version": self.version,
            "trained_at_utc": m["trained_at_utc"],
            "threshold": self.threshold,
            "feature_names": self.feature_names,
            "cv_metrics": m["cv_metrics"],
            "test_metrics": m["test_metrics"],
            "test_metrics_ci95": m["test_metrics_ci95"],
            "n_train_rows": m["n_train_rows"],
            "data_fingerprint": m["data_fingerprint"],
            "disclaimer": DISCLAIMER,
        }
