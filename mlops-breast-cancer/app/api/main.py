"""Ponto de entrada da API FastAPI."""

from __future__ import annotations

from fastapi import FastAPI

from app.api.routes import router
from src.utils import setup_logger

logger = setup_logger("mlops_breast_cancer.fastapi")

app = FastAPI(
    title="MLOps Breast Cancer API",
    version="1.0.0",
    description="API para inferência do melhor modelo de classificação Breast Cancer.",
)

app.include_router(router)


@app.on_event("startup")
def on_startup() -> None:
    """Registra inicialização da API."""
    logger.info("API iniciada.")
