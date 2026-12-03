from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Feature names/order are owned by the model artifact (metadata.json), not hard-coded here,
    # so retraining with a different feature set needs no code change.
    features: dict[str, float] = Field(
        ..., description="Mapping of feature name to numeric value, e.g. {'radius_mean': 17.99, ...}"
    )


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[dict[str, float]] = Field(..., min_length=1, max_length=500)


class PredictionResponse(BaseModel):
    probability_malignant: float = Field(..., ge=0, le=1)
    prediction: Literal["benign", "malignant"]
    risk_band: Literal["low", "review", "high"]
    threshold: float
    model_version: str
    warnings: list[str]
    disclaimer: str


class BatchResponse(BaseModel):
    results: list[PredictionResponse]
