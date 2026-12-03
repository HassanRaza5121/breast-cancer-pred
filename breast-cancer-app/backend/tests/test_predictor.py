import copy
from pathlib import Path

import numpy as np
import pytest

from app.predictor import InputError, Predictor

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


@pytest.fixture(scope="module")
def predictor():
    return Predictor(MODEL_DIR)


@pytest.fixture()
def benign(predictor):
    return copy.deepcopy(predictor.samples["benign"])


@pytest.fixture()
def malignant(predictor):
    return copy.deepcopy(predictor.samples["malignant"])


# ---------------------------------------------------------------- artifact integrity
def test_metadata_is_consistent(predictor):
    assert len(predictor.feature_names) == 30
    assert set(predictor.feature_names) == set(predictor.ref)
    assert 0.0 < predictor.threshold < 1.0
    assert predictor.meta["positive_class"] == "malignant"
    # the React UI reads these exact keys
    assert {"recall", "precision", "roc_auc"} <= set(predictor.meta["test_metrics"])
    assert {"recall", "precision", "roc_auc"} <= set(predictor.meta["test_metrics_ci95"])


def test_library_versions_match_training(predictor):
    """A pickled model must be loaded with the sklearn version that created it."""
    import sklearn

    assert sklearn.__version__ == predictor.meta["libraries"]["scikit-learn"], (
        "scikit-learn version differs from training: retrain or pin the version"
    )


# ---------------------------------------------------------------- golden predictions
def test_typical_malignant_is_flagged(predictor, malignant):
    r = predictor.predict(malignant)
    assert r["prediction"] == "malignant"
    assert r["risk_band"] == "high"
    assert r["probability_malignant"] > 0.9


def test_typical_benign_is_cleared(predictor, benign):
    r = predictor.predict(benign)
    assert r["prediction"] == "benign"
    assert r["risk_band"] == "low"
    assert r["probability_malignant"] < 0.1


def test_response_contract(predictor, benign):
    r = predictor.predict(benign)
    assert set(r) == {"probability_malignant", "prediction", "risk_band", "threshold",
                      "model_version", "warnings", "disclaimer"}
    assert 0.0 <= r["probability_malignant"] <= 1.0


def test_feature_order_does_not_matter(predictor, malignant):
    shuffled = dict(reversed(list(malignant.items())))
    assert predictor.predict(shuffled)["probability_malignant"] == predictor.predict(malignant)["probability_malignant"]


def test_deterministic(predictor, malignant):
    a = predictor.predict(malignant)["probability_malignant"]
    b = predictor.predict(malignant)["probability_malignant"]
    assert a == b


def test_batch_matches_single(predictor, benign, malignant):
    batch = predictor.predict_batch([benign, malignant])
    assert batch[0]["probability_malignant"] == predictor.predict(benign)["probability_malignant"]
    assert batch[1]["probability_malignant"] == predictor.predict(malignant)["probability_malignant"]


# ---------------------------------------------------------------- behavioural sanity
def test_larger_tumour_never_less_risky(predictor, benign):
    """Monotonic sanity check: scaling up size-related features should not reduce risk."""
    sizes = [c for c in predictor.feature_names if c.split("_")[0] in ("radius", "perimeter", "area")]
    probs = []
    for k in (1.0, 1.3, 1.6, 2.0):
        row = {f: (v * k if f in sizes else v) for f, v in benign.items()}
        probs.append(predictor.predict(row)["probability_malignant"])
    assert probs == sorted(probs)


# ---------------------------------------------------------------- input validation
def test_missing_feature_rejected(predictor, benign):
    benign.pop("radius_mean")
    with pytest.raises(InputError, match="missing"):
        predictor.predict(benign)


def test_unknown_feature_rejected(predictor, benign):
    benign["bogus"] = 1.0
    with pytest.raises(InputError, match="unknown"):
        predictor.predict(benign)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, "12", None, True])
def test_invalid_values_rejected(predictor, benign, bad):
    benign["area_mean"] = bad
    with pytest.raises(InputError):
        predictor.predict(benign)


def test_out_of_distribution_warns_but_scores(predictor, benign):
    benign["area_mean"] = predictor.ref["area_mean"]["max"] * 5
    r = predictor.predict(benign)
    assert any("area_mean" in w for w in r["warnings"])


def test_in_distribution_has_no_warnings(predictor, benign):
    assert predictor.predict(benign)["warnings"] == []


# ---------------------------------------------------------------- risk bands
def test_risk_band_boundaries(predictor):
    t = predictor.threshold
    assert predictor.risk_band(t) == "high"
    assert predictor.risk_band(min(t + 0.2, 1.0)) == "high"
    assert predictor.risk_band(0.0) == "low"
    assert predictor.risk_band(np.nextafter(t, 0)) in ("review", "low")


# ---------------------------------------------------------------- quality gate
def test_model_quality_gate(predictor):
    """Release gate: the shipped artifact must still meet minimum performance on the
    reference dataset (fails if someone swaps in a broken/untrained model).
    Note: model was refit on all data, so this is a regression guard, not an estimate of
    generalisation: the honest generalisation numbers are in metadata.json."""
    from sklearn.datasets import load_breast_cancer
    from sklearn.metrics import recall_score, roc_auc_score

    b = load_breast_cancer(as_frame=True)
    X = b.data.copy()
    # same renaming as the notebook
    def sc(c):
        c = c.lower()
        if c.startswith("mean "):
            c = c[5:] + "_mean"
        elif c.startswith("worst "):
            c = c[6:] + "_worst"
        elif c.endswith(" error"):
            c = c[:-6] + "_se"
        return c.replace(" ", "_")

    X.columns = [sc(c) for c in X.columns]
    y = (b.target == 0).astype(int)
    p = predictor.model.predict_proba(X[predictor.feature_names])[:, 1]
    assert roc_auc_score(y, p) > 0.98
    assert recall_score(y, p >= predictor.threshold) > 0.95
