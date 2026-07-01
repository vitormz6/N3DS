"""Testes de treinamento do pipeline."""

from __future__ import annotations

from pathlib import Path

from src.trainer import Trainer, TrainerConfig


def test_training_pipeline_generates_artifacts(tmp_path: Path) -> None:
    """Valida se o treinamento cria artefatos essenciais."""
    project_root = tmp_path / "mlops-breast-cancer"
    (project_root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (project_root / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (project_root / "models").mkdir(parents=True, exist_ok=True)
    (project_root / "reports").mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        TrainerConfig(
            project_root=project_root,
            tf_epochs=2,
            tf_batch_size=32,
            random_state=42,
        )
    )
    result = trainer.run_training_pipeline()

    assert "selected_model" in result
    assert (project_root / "reports" / "metrics.csv").exists()
    assert (project_root / "reports" / "confusion_matrix.png").exists()
    assert (project_root / "models" / "metadata.json").exists()
