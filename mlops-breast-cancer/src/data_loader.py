"""Responsável por carregar e persistir o dataset Breast Cancer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer

from src.utils import ensure_directory


class DataLoader:
    """Carrega dados brutos e converte para DataFrame."""

    def __init__(self, raw_data_path: Path) -> None:
        self.raw_data_path = raw_data_path

    def load_dataset(self) -> pd.DataFrame:
        """Carrega dataset do scikit-learn e retorna DataFrame completo."""
        dataset = load_breast_cancer(as_frame=True)
        df = dataset.frame.copy()
        df.rename(columns={"target": "label"}, inplace=True)
        return df

    def persist_raw_dataset(self, data: pd.DataFrame) -> Path:
        """Salva dataset bruto em CSV na pasta data/raw."""
        ensure_directory(self.raw_data_path.parent)
        data.to_csv(self.raw_data_path, index=False)
        return self.raw_data_path
