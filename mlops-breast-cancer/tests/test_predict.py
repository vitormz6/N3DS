"""Testes de inferência do preditor."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.api.predictor import ModelPredictor
from src.utils import save_json


def test_predictor_returns_expected_payload(tmp_path: Path) -> None:
    """Valida o payload de saída do preditor para modelo sklearn."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_breast_cancer(as_frame=True)
    X: pd.DataFrame = dataset.data
    y = dataset.target
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(n_estimators=50, random_state=42)),
        ]
    )
    model.fit(X, y)
    joblib.dump(model, models_dir / "best_model.pkl")

    save_json(
        {
            "model_name": "Random Forest",
            "model_type": "sklearn",
            "artifact_path": "best_model.pkl",
            "version": "1.0.0",
            "metrics": {"f1_score": 0.9, "accuracy": 0.9},
            "date": "2026-07-01T00:00:00+00:00",
        },
        models_dir / "metadata.json",
    )

    predictor = ModelPredictor(models_dir=models_dir)
    payload = predictor.predict(X.iloc[0].tolist())

    assert payload["predicted_class"] in {"benigno", "maligno"}
    assert 0.0 <= float(payload["probability"]) <= 1.0
    assert payload["model_used"] == "Random Forest"
