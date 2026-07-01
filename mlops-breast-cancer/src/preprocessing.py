"""Módulo de pré-processamento do pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configurações de pré-processamento."""

    test_size: float = 0.2
    random_state: int = 42
    target_column: str = "label"


class Preprocessor:
    """Separa dados e prepara transformações."""

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config

    def split_data(
        self, data: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Separa dataset em treino e teste."""
        X = data.drop(columns=[self.config.target_column])
        y = data[self.config.target_column]
        return train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y,
        )

    @staticmethod
    def build_scaler_pipeline() -> Pipeline:
        """Retorna pipeline básico de escalonamento."""
        return Pipeline(steps=[("scaler", StandardScaler())])
