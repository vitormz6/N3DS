"""Persistência de modelo vencedor e metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import tensorflow as tf

from src.model_selector import SelectedModel
from src.utils import ensure_directory, get_utc_timestamp, load_json, save_json


class ModelSaver:
    """Salva modelo vencedor e metadados de versionamento."""

    def __init__(self, models_dir: Path, version: str = "1.0.0") -> None:
        self.models_dir = models_dir
        self.version = version
        ensure_directory(self.models_dir)

    @property
    def metadata_path(self) -> Path:
        return self.models_dir / "metadata.json"

    def save_best_model(self, selected: SelectedModel) -> dict[str, Any]:
        """Salva artefatos do modelo vencedor e retorna metadata."""
        metadata = {
            "model_name": selected.model_name,
            "model_type": selected.model_type,
            "date": get_utc_timestamp(),
            "version": self.version,
            "metrics": {
                "accuracy": selected.metrics.accuracy,
                "precision": selected.metrics.precision,
                "recall": selected.metrics.recall,
                "f1_score": selected.metrics.f1_score,
                "roc_auc": selected.metrics.roc_auc,
            },
        }

        if selected.model_type == "keras":
            model_path = self.models_dir / "best_model.keras"
            selected.model_object.save(model_path)
            metadata["artifact_path"] = model_path.name
            if selected.scaler_object is not None:
                scaler_path = self.models_dir / "best_scaler.pkl"
                joblib.dump(selected.scaler_object, scaler_path)
                metadata["scaler_path"] = scaler_path.name
        else:
            model_path = self.models_dir / "best_model.pkl"
            joblib.dump(selected.model_object, model_path)
            metadata["artifact_path"] = model_path.name

        save_json(metadata, self.metadata_path)
        return metadata

    def load_metadata(self) -> dict[str, Any] | None:
        """Carrega metadata atual, se existente."""
        if not self.metadata_path.exists():
            return None
        return load_json(self.metadata_path)

    def load_current_best_score(self) -> tuple[float, float]:
        """Retorna score atual (F1, Accuracy)."""
        metadata = self.load_metadata()
        if metadata is None:
            return 0.0, 0.0
        metrics = metadata.get("metrics", {})
        return float(metrics.get("f1_score", 0.0)), float(metrics.get("accuracy", 0.0))
