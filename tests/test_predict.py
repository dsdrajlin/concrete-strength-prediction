import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from features import FEATURE_COLUMNS
from predict import MODEL_PATH, app


SAMPLE_MIXTURE = {
    "cement": 350.0,
    "blast_furnace_slag": 50.0,
    "fly_ash": 0.0,
    "water": 180.0,
    "superplasticizer": 5.0,
    "coarse_aggregate": 1000.0,
    "fine_aggregate": 750.0,
    "age_days": 28,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def pipeline():
    return joblib.load(MODEL_PATH)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("changes", [
    {},
    {"age_days": 7},
    {"age_days": 56, "blast_furnace_slag": 0, "superplasticizer": 0, "fly_ash": 0},
    {"cement": 300, "water": 160, "fly_ash": 75, "age_days": 90},
])
def test_prediction_matches_serialized_pipeline(client, pipeline, changes):
    mixture = {**SAMPLE_MIXTURE, **changes}
    reordered_mixture = dict(reversed(list(mixture.items())))

    response = client.post("/predict", json=reordered_mixture)

    expected = pipeline.predict(pd.DataFrame([mixture], columns=FEATURE_COLUMNS))[0]
    assert response.status_code == 200
    assert response.json() == {"predicted_strength_mpa": pytest.approx(expected, rel=1e-12)}
    assert response.json()["predicted_strength_mpa"] > 0


@pytest.mark.parametrize("field,value", [
    ("cement", 0),
    ("cement", -1),
    ("water", 0),
    ("water", -1),
    ("blast_furnace_slag", -1),
    ("fly_ash", -1),
    ("superplasticizer", -1),
    ("coarse_aggregate", -1),
    ("fine_aggregate", -1),
    ("age_days", 0),
    ("age_days", -1),
    ("age_days", 28.5),
    ("age_days", "28"),
    ("age_days", True),
    ("cement", "350"),
    ("cement", True),
    ("water", None),
])
def test_rejects_invalid_fields(client, field, value):
    response = client.post("/predict", json={**SAMPLE_MIXTURE, field: value})

    assert response.status_code == 422
    assert any(error["loc"] == ["body", field] for error in response.json()["detail"])


def test_rejects_missing_field(client):
    mixture = SAMPLE_MIXTURE.copy()
    del mixture["cement"]

    response = client.post("/predict", json=mixture)

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "missing"


def test_rejects_extra_field(client):
    response = client.post("/predict", json={**SAMPLE_MIXTURE, "strength_mpa": 40})

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "extra_forbidden"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_rejects_non_finite_values(client, value):
    response = client.post(
        "/predict",
        content=json.dumps({**SAMPLE_MIXTURE, "cement": value}),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "finite_number"


def test_rejects_values_outside_model_numerical_range(client):
    response = client.post("/predict", json={**SAMPLE_MIXTURE, "cement": 1e100})

    assert response.status_code == 422
    assert response.json()["detail"] == "Input values exceed the numerical range supported by the model."


def test_rejects_malformed_json(client):
    response = client.post(
        "/predict", content="{", headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422


def test_startup_requires_trained_model(monkeypatch, tmp_path):
    monkeypatch.setattr("predict.MODEL_PATH", tmp_path / "missing.joblib")

    with pytest.raises(RuntimeError, match="Run python train.py first"):
        with TestClient(app):
            pass
