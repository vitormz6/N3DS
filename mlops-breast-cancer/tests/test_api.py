"""Testes dos endpoints FastAPI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.main import app
from app.api.routes import get_predictor


class DummyPredictor:
    """Predictor fake para testes de endpoint."""

    def health(self) -> dict[str, object]:
        return {
            "status": "ok",
            "model_loaded": True,
            "model_name": "Dummy",
            "version": "test",
        }

    def predict(self, features: list[float]) -> dict[str, object]:
        _ = features
        return {
            "predicted_class": "benigno",
            "probability": 0.91,
            "model_used": "Dummy",
            "model_version": "test",
        }


def test_root_endpoint() -> None:
    """Valida endpoint root."""
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "MLOps Breast Cancer API"


def test_health_and_predict_endpoints() -> None:
    """Valida endpoints health e predict com override de dependência."""
    app.dependency_overrides[get_predictor] = lambda: DummyPredictor()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    payload = {"features": [1.0] * 30}
    prediction = client.post("/predict", json=payload)
    assert prediction.status_code == 200
    assert prediction.json()["predicted_class"] == "benigno"

    app.dependency_overrides.clear()
