"""Treinamento de modelos e orquestração do pipeline de ML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.data_loader import DataLoader
from src.evaluator import EvaluationResult, Evaluator
from src.model_selector import ModelSelector, SelectedModel
from src.preprocessing import PreprocessingConfig, Preprocessor
from src.save_model import ModelSaver
from src.utils import ensure_directory, set_global_seed, setup_logger


@dataclass(frozen=True)
class TrainerConfig:
    """Configuração do pipeline de treino."""

    project_root: Path
    random_state: int = 42
    test_size: float = 0.2
    tf_epochs: int = 25
    tf_batch_size: int = 16
    version: str = "1.0.0"


class Trainer:
    """Classe responsável por treinar e avaliar os modelos."""

    def __init__(self, config: TrainerConfig) -> None:
        self.config = config
        self.logger = setup_logger()
        self.evaluator = Evaluator()
        self.model_selector = ModelSelector()
        self.model_saver = ModelSaver(
            models_dir=self.config.project_root / "models",
            version=self.config.version,
        )
        self.training_history: dict[str, Any] = {}

    def run_training_pipeline(self) -> dict[str, Any]:
        """Executa pipeline completo: EDA, treino, seleção e persistência."""
        set_global_seed(self.config.random_state)
        self.logger.info("Treinamento iniciado.")

        data_loader = DataLoader(
            raw_data_path=self.config.project_root / "data" / "raw" / "breast_cancer.csv"
        )
        data = data_loader.load_dataset()
        data_loader.persist_raw_dataset(data)

        self._run_eda(data)

        preprocessor = Preprocessor(
            PreprocessingConfig(
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                target_column="label",
            )
        )
        X_train, X_test, y_train, y_test = preprocessor.split_data(data)
        self._persist_processed_data(X_train, X_test, y_train, y_test)

        candidates: list[SelectedModel] = []
        model_results: list[EvaluationResult] = []

        sklearn_models: list[tuple[str, Pipeline]] = [
            (
                "Random Forest",
                Pipeline(
                    [
                        ("scaler", preprocessor.build_scaler_pipeline().named_steps["scaler"]),
                        (
                            "classifier",
                            RandomForestClassifier(
                                n_estimators=250,
                                random_state=self.config.random_state,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "SVM",
                Pipeline(
                    [
                        ("scaler", preprocessor.build_scaler_pipeline().named_steps["scaler"]),
                        (
                            "classifier",
                            SVC(
                                kernel="rbf",
                                probability=True,
                                random_state=self.config.random_state,
                            ),
                        ),
                    ]
                ),
            ),
        ]

        for model_name, model_pipeline in sklearn_models:
            self.logger.info("Treinando modelo %s.", model_name)
            model_pipeline.fit(X_train, y_train)
            y_pred = model_pipeline.predict(X_test)
            y_prob = model_pipeline.predict_proba(X_test)[:, 1]
            result = self.evaluator.evaluate_model(
                model_name=model_name,
                y_true=y_test.to_numpy(),
                y_pred=y_pred,
                y_prob=y_prob,
            )
            self.logger.info("Modelo treinado: %s | F1: %.4f", model_name, result.f1_score)
            candidates.append(
                SelectedModel(
                    model_name=model_name,
                    model_object=model_pipeline,
                    metrics=result,
                    model_type="sklearn",
                )
            )
            model_results.append(result)
            self.training_history[model_name] = {"metrics": result.__dict__}

        tf_candidate, tf_result = self._train_tensorflow_model(
            X_train=X_train.to_numpy(),
            X_test=X_test.to_numpy(),
            y_train=y_train.to_numpy(),
            y_test=y_test.to_numpy(),
        )
        candidates.append(tf_candidate)
        model_results.append(tf_result)
        self.training_history[tf_result.model_name] = {"metrics": tf_result.__dict__}

        metrics_df = self.evaluator.to_dataframe(model_results)
        self.evaluator.save_metrics_table(
            metrics_df=metrics_df,
            output_csv=self.config.project_root / "reports" / "metrics.csv",
        )

        selected = self.model_selector.select_best_model(candidates)
        self.logger.info("Modelo escolhido: %s", selected.model_name)

        self.evaluator.save_confusion_matrix_plot(
            matrix=selected.metrics.confusion_matrix,
            model_name=selected.model_name,
            output_path=self.config.project_root / "reports" / "confusion_matrix.png",
        )

        metadata = self.model_saver.save_best_model(selected)
        self.logger.info("Modelo salvo em %s", metadata.get("artifact_path", "desconhecido"))

        return {
            "selected_model": selected.model_name,
            "selected_model_type": selected.model_type,
            "metrics_table_path": str(self.config.project_root / "reports" / "metrics.csv"),
            "metadata": metadata,
            "history": self.training_history,
        }

    def _train_tensorflow_model(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
    ) -> tuple[SelectedModel, EvaluationResult]:
        """Treina e avalia a rede neural em TensorFlow/Keras."""
        preprocessor = Preprocessor(
            PreprocessingConfig(
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                target_column="label",
            )
        )
        scaler = preprocessor.build_scaler_pipeline().named_steps["scaler"]
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(X_train.shape[1],)),
                tf.keras.layers.Dense(64, activation="relu"),
                tf.keras.layers.Dropout(0.2),
                tf.keras.layers.Dense(32, activation="relu"),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )

        self.logger.info("Treinando modelo TensorFlow Neural Network.")
        history = model.fit(
            X_train_scaled,
            y_train,
            validation_split=0.2,
            epochs=self.config.tf_epochs,
            batch_size=self.config.tf_batch_size,
            verbose=0,
        )
        self.training_history["TensorFlow Neural Network"] = {
            "loss": [float(v) for v in history.history.get("loss", [])],
            "val_loss": [float(v) for v in history.history.get("val_loss", [])],
        }

        y_prob = model.predict(X_test_scaled, verbose=0).ravel()
        y_pred = (y_prob >= 0.5).astype(int)
        result = self.evaluator.evaluate_model(
            model_name="TensorFlow Neural Network",
            y_true=y_test,
            y_pred=y_pred,
            y_prob=y_prob,
        )
        self.logger.info(
            "Modelo treinado: TensorFlow Neural Network | F1: %.4f", result.f1_score
        )

        return (
            SelectedModel(
                model_name="TensorFlow Neural Network",
                model_object=model,
                metrics=result,
                model_type="keras",
                scaler_object=scaler,
            ),
            result,
        )

    def _persist_processed_data(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
    ) -> None:
        """Salva divisões de treino e teste para rastreabilidade."""
        processed_dir = self.config.project_root / "data" / "processed"
        ensure_directory(processed_dir)
        train_df = X_train.copy()
        train_df["label"] = y_train
        test_df = X_test.copy()
        test_df["label"] = y_test
        train_df.to_csv(processed_dir / "train.csv", index=False)
        test_df.to_csv(processed_dir / "test.csv", index=False)

    def _run_eda(self, data: pd.DataFrame) -> None:
        """Gera análises exploratórias e artefatos visuais."""
        reports_dir = self.config.project_root / "reports"
        ensure_directory(reports_dir)

        feature_columns = [column for column in data.columns if column != "label"]

        descriptive_stats = data.describe(include="all").transpose()
        descriptive_stats.to_csv(reports_dir / "descriptive_stats.csv")

        missing_values = data.isna().sum().to_frame(name="missing_values")
        missing_values.to_csv(reports_dir / "missing_values.csv")

        outlier_rows: list[dict[str, Any]] = []
        for feature in feature_columns:
            q1 = data[feature].quantile(0.25)
            q3 = data[feature].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers_count = int(((data[feature] < lower) | (data[feature] > upper)).sum())
            outlier_rows.append({"feature": feature, "outliers": outliers_count})
        pd.DataFrame(outlier_rows).to_csv(reports_dir / "outliers_summary.csv", index=False)

        plt.figure(figsize=(8, 5))
        sns.countplot(x="label", data=data)
        plt.title("Distribuição das Classes")
        plt.tight_layout()
        plt.savefig(reports_dir / "class_distribution.png")
        plt.close()

        plt.figure(figsize=(16, 12))
        sns.heatmap(data.corr(numeric_only=True), cmap="coolwarm", center=0)
        plt.title("Heatmap de Correlação")
        plt.tight_layout()
        plt.savefig(reports_dir / "correlation_heatmap.png")
        plt.close()

        pairplot_cols = feature_columns[:5] + ["label"]
        pairplot_data = data[pairplot_cols].copy()
        pairplot = sns.pairplot(pairplot_data, hue="label", corner=True, diag_kind="hist")
        pairplot.fig.suptitle("Pairplot (subset de features)", y=1.02)
        pairplot.savefig(reports_dir / "pairplot.png")
        plt.close("all")

        data[feature_columns].hist(figsize=(22, 16), bins=20)
        plt.suptitle("Histogramas das Features")
        plt.tight_layout()
        plt.savefig(reports_dir / "histograms.png")
        plt.close()

        plt.figure(figsize=(24, 10))
        sns.boxplot(data=data[feature_columns], orient="h")
        plt.title("Boxplots das Features")
        plt.tight_layout()
        plt.savefig(reports_dir / "boxplots.png")
        plt.close()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    trainer = Trainer(TrainerConfig(project_root=root))
    trainer.run_training_pipeline()
