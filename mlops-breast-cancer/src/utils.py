"""Funções utilitárias compartilhadas no projeto."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf


def ensure_directory(path: Path) -> None:
    """Cria diretório de forma idempotente."""
    path.mkdir(parents=True, exist_ok=True)


def get_utc_timestamp() -> str:
    """Retorna timestamp ISO em UTC."""
    return datetime.now(timezone.utc).isoformat()


def setup_logger(name: str = "mlops_breast_cancer") -> logging.Logger:
    """Configura e retorna logger padrão do projeto."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s"
    )
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def set_global_seed(seed: int = 42) -> None:
    """Define sementes globais para reprodutibilidade."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def save_json(data: dict[str, Any], output_path: Path) -> None:
    """Salva dicionário em JSON com identação."""
    ensure_directory(output_path.parent)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def load_json(input_path: Path) -> dict[str, Any]:
    """Carrega JSON em dicionário."""
    with input_path.open("r", encoding="utf-8") as file:
        return json.load(file)
