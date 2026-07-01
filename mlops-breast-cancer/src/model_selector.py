"""Módulo para seleção automática do melhor modelo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.evaluator import EvaluationResult


@dataclass
class SelectedModel:
    """Representa o modelo escolhido automaticamente."""

    model_name: str
    model_object: Any
    metrics: EvaluationResult
    model_type: str
    scaler_object: Any | None = None


class ModelSelector:
    """Seleciona o melhor modelo por F1, com desempate por Accuracy."""

    @staticmethod
    def select_best_model(candidates: list[SelectedModel]) -> SelectedModel:
        """Escolhe o melhor candidato."""
        if not candidates:
            raise ValueError("Nenhum candidato de modelo foi informado.")
        return sorted(
            candidates,
            key=lambda candidate: (
                candidate.metrics.f1_score,
                candidate.metrics.accuracy,
            ),
            reverse=True,
        )[0]
