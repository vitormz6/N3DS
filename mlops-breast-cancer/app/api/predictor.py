"""Camada de predição desacoplada dos endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import tensorflow as tf

from src.utils import load_json, setup_logger


class ModelPredictor:
    """Carrega e executa inferência no melhor modelo salvo."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.logger = setup_logger("mlops_breast_cancer.api")
        self.metadata_path = self.models_dir / "metadata.json"
        self.metadata: dict[str, Any] = {}
        self.model: Any | None = None
        self.scaler: Any | None = None
        self.model_name = "N/A"
        self.model_type = "N/A"
        self.version = "N/A"
        self.is_loaded = False
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Carrega metadata e artefatos do modelo vencedor."""
        if not self.metadata_path.exists():
            self.logger.warning("Metadata não encontrada em %s", self.metadata_path)
            return

        self.metadata = load_json(self.metadata_path)
        self.model_name = str(self.metadata.get("model_name", "desconhecido"))
        self.model_type = str(self.metadata.get("model_type", "sklearn"))
        self.version = str(self.metadata.get("version", "N/A"))
        artifact_name = str(self.metadata.get("artifact_path", ""))
        artifact_path = self.models_dir / artifact_name

        if self.model_type == "keras":
            self.model = tf.keras.models.load_model(artifact_path)
            scaler_name = self.metadata.get("scaler_path")
            if scaler_name:
                self.scaler = joblib.load(self.models_dir / str(scaler_name))
        else:
            self.model = joblib.load(artifact_path)

        self.is_loaded = True
        self.logger.info("Modelo carregado: %s", self.model_name)

    def health(self) -> dict[str, Any]:
        """Retorna status de saúde do serviço de inferência."""
        return {
            "status": "ok" if self.is_loaded else "degraded",
            "model_loaded": self.is_loaded,
            "model_name": self.model_name,
            "version": self.version,
        }

    def predict(self, features: list[float]) -> dict[str, Any]:
        """Executa predição e retorna classe/probabilidade."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Modelo não carregado.")

        X = np.array(features, dtype=float).reshape(1, -1)

        if self.model_type == "keras":
            if self.scaler is None:
                raise RuntimeError("Scaler não encontrado para modelo Keras.")
            X_scaled = self.scaler.transform(X)
            positive_prob = float(self.model.predict(X_scaled, verbose=0).ravel()[0])
            predicted_label = int(positive_prob >= 0.5)
        else:
            positive_prob = float(self.model.predict_proba(X)[0][1])
            predicted_label = int(self.model.predict(X)[0])

        predicted_class = "benigno" if predicted_label == 1 else "maligno"
        probability = positive_prob if predicted_label == 1 else (1.0 - positive_prob)

        self.logger.info(
            "Predição realizada | classe=%s | probabilidade=%.4f", predicted_class, probability
        )
        return {
            "predicted_class": predicted_class,
            "probability": probability,
            "model_used": self.model_name,
            "model_version": self.version,
        }
