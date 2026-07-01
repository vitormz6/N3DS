"""Cálculo de métricas e geração de artefatos de avaliação."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils import ensure_directory


@dataclass
class EvaluationResult:
    """Resultado estruturado da avaliação de um modelo."""

    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    confusion_matrix: list[list[int]]
    classification_report: dict[str, Any]


class Evaluator:
    """Calcula métricas e salva relatórios gráficos/tabulares."""

    def evaluate_model(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
    ) -> EvaluationResult:
        """Calcula todas as métricas exigidas."""
        cm = confusion_matrix(y_true, y_pred)
        return EvaluationResult(
            model_name=model_name,
            accuracy=float(accuracy_score(y_true, y_pred)),
            precision=float(precision_score(y_true, y_pred, zero_division=0)),
            recall=float(recall_score(y_true, y_pred, zero_division=0)),
            f1_score=float(f1_score(y_true, y_pred, zero_division=0)),
            roc_auc=float(roc_auc_score(y_true, y_prob)),
            confusion_matrix=cm.tolist(),
            classification_report=classification_report(
                y_true, y_pred, output_dict=True, zero_division=0
            ),
        )

    @staticmethod
    def to_dataframe(results: list[EvaluationResult]) -> pd.DataFrame:
        """Converte lista de resultados para tabela comparativa."""
        return pd.DataFrame(
            [
                {
                    "Modelo": r.model_name,
                    "Accuracy": r.accuracy,
                    "Precision": r.precision,
                    "Recall": r.recall,
                    "F1": r.f1_score,
                    "ROC": r.roc_auc,
                }
                for r in results
            ]
        ).sort_values(by=["F1", "Accuracy"], ascending=False)

    def save_metrics_table(self, metrics_df: pd.DataFrame, output_csv: Path) -> None:
        """Salva tabela de métricas em CSV."""
        ensure_directory(output_csv.parent)
        metrics_df.to_csv(output_csv, index=False)

    def save_confusion_matrix_plot(
        self, matrix: list[list[int]], model_name: str, output_path: Path
    ) -> None:
        """Salva heatmap da matriz de confusão do modelo vencedor."""
        ensure_directory(output_path.parent)
        plt.figure(figsize=(6, 5))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Matriz de Confusão - {model_name}")
        plt.xlabel("Predito")
        plt.ylabel("Real")
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
