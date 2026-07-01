"""Definição das rotas da API."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from app.api.predictor import ModelPredictor
from app.api.schemas import HealthResponse, PredictionRequest, PredictionResponse

router = APIRouter()


@lru_cache(maxsize=1)
def get_predictor() -> ModelPredictor:
    """Instancia singleton do preditor."""
    project_root = Path(__file__).resolve().parents[2]
    return ModelPredictor(models_dir=project_root / "models")


@router.get("/", tags=["root"])
def root() -> dict[str, str]:
    """Endpoint principal."""
    return {"message": "MLOps Breast Cancer API"}


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health(predictor: ModelPredictor = Depends(get_predictor)) -> HealthResponse:
    """Verifica disponibilidade da API e modelo."""
    return HealthResponse(**predictor.health())


@router.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(
    payload: PredictionRequest,
    predictor: ModelPredictor = Depends(get_predictor),
) -> PredictionResponse:
    """Executa predição com base nas 30 features."""
    try:
        result = predictor.predict(payload.features)
        return PredictionResponse(**result)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
