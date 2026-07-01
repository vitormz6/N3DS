"""Pipeline de re-treinamento com promoção condicional de modelo."""

from __future__ import annotations

import shutil
from pathlib import Path

from src.save_model import ModelSaver
from src.trainer import Trainer, TrainerConfig
from src.utils import ensure_directory, setup_logger


def _is_new_model_better(
    old_score: tuple[float, float], new_score: tuple[float, float]
) -> bool:
    """Compara modelos por F1 e desempata por Accuracy."""
    old_f1, old_acc = old_score
    new_f1, new_acc = new_score
    if new_f1 > old_f1:
        return True
    if new_f1 == old_f1 and new_acc > old_acc:
        return True
    return False


def run_retraining(project_root: Path) -> dict[str, str]:
    """Executa re-treino, compara com modelo atual e promove se melhor."""
    logger = setup_logger("mlops_breast_cancer.retrain")
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"
    ensure_directory(models_dir)
    ensure_directory(reports_dir)

    backup_dir = models_dir / "_backup_before_retrain"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)

    for file_path in models_dir.glob("*"):
        if file_path.name == backup_dir.name:
            continue
        if file_path.is_file():
            shutil.copy2(file_path, backup_dir / file_path.name)

    saver = ModelSaver(models_dir=models_dir)
    previous_score = saver.load_current_best_score()
    logger.info("Modelo atual antes do re-treino: F1=%.4f ACC=%.4f", *previous_score)

    trainer = Trainer(TrainerConfig(project_root=project_root))
    training_result = trainer.run_training_pipeline()

    metadata = training_result["metadata"]
    new_score = (
        float(metadata["metrics"]["f1_score"]),
        float(metadata["metrics"]["accuracy"]),
    )
    logger.info("Novo modelo treinado: F1=%.4f ACC=%.4f", *new_score)

    if previous_score == (0.0, 0.0) or _is_new_model_better(previous_score, new_score):
        logger.info("Novo modelo promovido para produção.")
        retrain_log = reports_dir / "retrain.log"
        with retrain_log.open("a", encoding="utf-8") as file:
            file.write(
                "PROMOVIDO | "
                f"old_f1={previous_score[0]:.4f} old_acc={previous_score[1]:.4f} | "
                f"new_f1={new_score[0]:.4f} new_acc={new_score[1]:.4f}\n"
            )
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        return {"status": "promovido", "model": metadata["model_name"]}

    logger.info("Novo modelo não superou o atual. Restaurando backup.")
    for file_path in models_dir.glob("*"):
        if file_path.name == backup_dir.name:
            continue
        if file_path.is_file():
            file_path.unlink()
    for backup_file in backup_dir.glob("*"):
        shutil.copy2(backup_file, models_dir / backup_file.name)
    shutil.rmtree(backup_dir)

    retrain_log = reports_dir / "retrain.log"
    with retrain_log.open("a", encoding="utf-8") as file:
        file.write(
            "MANTIDO_ATUAL | "
            f"old_f1={previous_score[0]:.4f} old_acc={previous_score[1]:.4f} | "
            f"new_f1={new_score[0]:.4f} new_acc={new_score[1]:.4f}\n"
        )

    return {"status": "mantido_atual", "model": "modelo_previo"}


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    output = run_retraining(project_root=root_dir)
    print(output)
