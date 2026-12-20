import pickle

import pandas as pd
import pytest
from fastapi.testclient import TestClient

PAYLOAD = {
    "latitude": 51.43411,
    "longitude": -0.16102,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 1.0,
    "neighbourhood_cleansed": "Wandsworth",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}


@pytest.fixture
def client(api_module, fitted_pipeline, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(fitted_pipeline, file)
    monkeypatch.setattr(api_module, "MODEL_PATH", model_path)
    with TestClient(api_module.app) as test_client:
        yield test_client


def test_health_reports_loaded_model(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_price_from_pipeline(client, fitted_pipeline):
    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    expected = fitted_pipeline.predict(pd.DataFrame([PAYLOAD]))[0]
    assert body["model_version"] == "price-hgb-1"
    assert body["price"] == pytest.approx(expected, abs=0.01)


def test_predict_accepts_null_numeric_values(client):
    payload = {**PAYLOAD, "bathrooms": None, "beds": None}

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["price"] > 0


@pytest.mark.parametrize("bad_payload", [
    {key: value for key, value in PAYLOAD.items() if key != "room_type"},
    {**PAYLOAD, "accommodates": 0},
    {**PAYLOAD, "unexpected": 1},
])
def test_predict_rejects_invalid_input(client, bad_payload):
    response = client.post("/predict", json=bad_payload)

    assert response.status_code == 422
