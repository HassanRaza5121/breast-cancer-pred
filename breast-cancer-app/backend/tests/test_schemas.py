import pytest
from pydantic import ValidationError

from app.schemas import BatchRequest, PredictionRequest, PredictionResponse


def test_request_accepts_numeric_features():
    assert PredictionRequest(features={"radius_mean": 14.1}).features["radius_mean"] == 14.1


def test_request_rejects_extra_top_level_keys():
    with pytest.raises(ValidationError):
        PredictionRequest(features={"a": 1.0}, hacker="x")


def test_request_rejects_non_numeric():
    with pytest.raises(ValidationError):
        PredictionRequest(features={"radius_mean": "abc"})


def test_batch_limits():
    with pytest.raises(ValidationError):
        BatchRequest(rows=[])
    with pytest.raises(ValidationError):
        BatchRequest(rows=[{"a": 1.0}] * 501)


def test_response_probability_bounds():
    base = dict(prediction="benign", risk_band="low", threshold=0.28, model_version="v", warnings=[], disclaimer="d")
    PredictionResponse(probability_malignant=0.5, **base)
    with pytest.raises(ValidationError):
        PredictionResponse(probability_malignant=1.5, **base)
