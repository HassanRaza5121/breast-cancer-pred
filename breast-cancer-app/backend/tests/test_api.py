"""HTTP-level tests. Skipped automatically if fastapi/httpx are not installed;
they always run in CI (requirements-dev.txt)."""
import importlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def client():
    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as c:  # context manager triggers lifespan (model load)
        yield c


@pytest.fixture(scope="module")
def samples(client):
    return client.get("/samples").json()


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["status"] == "ready"


def test_model_info(client):
    j = client.get("/model-info").json()
    assert len(j["feature_names"]) == 30 and "test_metrics_ci95" in j


def test_predict_malignant(client, samples):
    r = client.post("/predict", json={"features": samples["malignant"]})
    assert r.status_code == 200
    assert r.json()["prediction"] == "malignant"
    assert "X-Request-ID" in r.headers


def test_predict_benign(client, samples):
    r = client.post("/predict", json={"features": samples["benign"]})
    assert r.status_code == 200 and r.json()["prediction"] == "benign"


def test_missing_feature_is_422(client, samples):
    f = dict(samples["benign"])
    f.pop("radius_mean")
    assert client.post("/predict", json={"features": f}).status_code == 422


def test_wrong_type_is_422(client, samples):
    f = dict(samples["benign"], radius_mean="abc")
    assert client.post("/predict", json={"features": f}).status_code == 422


def test_batch(client, samples):
    r = client.post("/predict/batch", json={"rows": [samples["benign"], samples["malignant"]]})
    assert [x["prediction"] for x in r.json()["results"]] == ["benign", "malignant"]


def test_api_key_enforced(monkeypatch, samples):
    import app.main as main

    monkeypatch.setattr(main, "API_KEY", "s3cret")
    with TestClient(main.app) as c:
        body = {"features": samples["benign"]}
        assert c.post("/predict", json=body).status_code == 401
        assert c.post("/predict", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.post("/predict", json=body, headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/health").status_code == 200  # ops endpoints stay open
