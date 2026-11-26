"""
Automated Evaluation Pipeline.
Runs Experiment 1 (LR Baseline), Experiment 2 (LSTM Network), and Experiment 3 (Comparison),
generating evaluation summaries and publication figures.
"""

import pandas as pd
import numpy as np
import joblib
import json
import time
from pathlib import Path
from typing import Dict, Any
from sklearn.ensemble import RandomForestRegressor

from models.preprocess import DataPreprocessor
from models.trainer import ModelTrainer
from evaluation.metrics import compute_regression_metrics
from evaluation.comparison import ModelComparison
from evaluation.plots import plot_actual_vs_predicted, plot_residuals, plot_training_loss
from utils.logger import get_logger

logger = get_logger("Evaluator")


def prepare_temporal_splits(raw_df: pd.DataFrame, sequence_length: int):
    """Split by target date and construct windows within each plant-season."""
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if "timestamp" not in raw_df.columns:
        raise ValueError("A timestamp column is required for chronological evaluation")
    data = raw_df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="raise")
    if data["timestamp"].isna().any():
        raise ValueError("Missing timestamps are not supported")
    if "plant_id" not in data.columns:
        data["plant_id"] = "single_series"
    if data["plant_id"].isna().any():
        raise ValueError("Missing plant IDs are not supported")
    data["plant_id"] = data["plant_id"].astype(str)
    if data.duplicated(["plant_id", "timestamp"]).any():
        raise ValueError("Duplicate plant ID and timestamp observations are not supported")

    dates = pd.DatetimeIndex(sorted(data["timestamp"].unique()))
    if len(dates) < 3:
        raise ValueError("At least three distinct observation dates are required")
    years = sorted(dates.year.unique())
    if len(years) == 3:
        validation_start = pd.Timestamp(year=int(years[1]), month=1, day=1)
        test_start = pd.Timestamp(year=int(years[2]), month=1, day=1)
    else:
        validation_index = max(1, int(len(dates) * 0.70))
        test_index = max(validation_index + 1, int(len(dates) * 0.85))
        if test_index >= len(dates):
            raise ValueError("Not enough distinct dates for train, validation and test splits")
        validation_start, test_start = dates[validation_index], dates[test_index]

    training_rows = data.loc[data["timestamp"] < validation_start]
    preprocessor = DataPreprocessor(sequence_length=sequence_length)
    preprocessor.fit(training_rows)
    scaled = preprocessor.transform(data)
    subsets = {name: {"X": [], "y": [], "metadata": []} for name in ("train", "validation", "test")}
    for plant_id, plant in scaled.groupby("plant_id", sort=False):
        plant = plant.sort_values("timestamp", kind="stable").reset_index(drop=True)
        features = plant[preprocessor.feature_cols].to_numpy(dtype=float)
        targets = plant[f"{preprocessor.target_col}_scaled"].to_numpy(dtype=float)
        for index in range(sequence_length, len(plant)):
            target_date = plant.loc[index, "timestamp"]
            split = "train" if target_date < validation_start else "validation" if target_date < test_start else "test"
            subsets[split]["X"].append(features[index - sequence_length:index])
            subsets[split]["y"].append(targets[index])
            subsets[split]["metadata"].append({
                "plant_id": plant_id,
                "timestamp": target_date,
                "history_start": plant.loc[index - sequence_length, "timestamp"],
                "history_end": plant.loc[index - 1, "timestamp"],
            })

    for name, subset in subsets.items():
        if not subset["X"]:
            raise ValueError(
                f"No {name} sequences for length {sequence_length}; "
                "use a shorter window or more observations per plant-season"
            )
        subset["X"] = np.asarray(subset["X"])
        subset["y"] = np.asarray(subset["y"])
        subset["metadata"] = pd.DataFrame(subset["metadata"])
    split_info = {
        "validation_start": validation_start.isoformat(),
        "test_start": test_start.isoformat(),
        "sequence_length": sequence_length,
        "training_observation_count": len(training_rows),
        "samples": {name: len(subset["y"]) for name, subset in subsets.items()},
    }
    return preprocessor, subsets, split_info


class Evaluator:
    """Orchestrates comparative empirical experiments."""

    def __init__(self, results_dir: Path, models_dir: Path, figures_dir: Path, random_seed: int = 42):
        self.results_dir = results_dir
        self.models_dir = models_dir
        self.figures_dir = figures_dir
        self.trainer = ModelTrainer(models_dir)
        self.random_seed = random_seed

    def run_experiments(self, raw_df: pd.DataFrame, sequence_length: int = 24,
                        epochs: int = 35, batch_size: int = 32) -> Dict[str, Any]:
        """Runs Experiments 1, 2, and 3 on input sensor dataset."""
        logger.info("--- Starting Empirical Evaluation Pipeline ---")
        
        preprocessor, subsets, split_info = prepare_temporal_splits(raw_df, sequence_length)
        train, validation, test = subsets["train"], subsets["validation"], subsets["test"]
        X_train_seq, y_train_seq = train["X"], train["y"]
        X_test_seq, y_test_seq = test["X"], test["y"]
        X_train_tab = X_train_seq.reshape(len(X_train_seq), -1)
        X_test_tab = X_test_seq.reshape(len(X_test_seq), -1)
        y_train_tab = y_train_seq
        logger.info(f"Evaluation split: {split_info}")

        # -------------------------------------------------------------
        # Experiment 1: Linear Regression Baseline
        # -------------------------------------------------------------
        logger.info("Executing Experiment 1: Baseline Linear Regression...")
        lr_model = self.trainer.train_baseline_linear_regression(X_train_tab, y_train_tab)
        lr_preds_scaled = lr_model.predict(X_test_tab)
        
        # De-scale predictions and ground truth to cm scale
        y_test_cm = preprocessor.inverse_transform_target(y_test_seq)
        lr_preds_cm = preprocessor.inverse_transform_target(lr_preds_scaled)
        metrics_lr = compute_regression_metrics(y_test_cm, lr_preds_cm, lr_model.training_time, lr_model.inference_time)
        logger.info(f"Exp 1 Baseline LR Metrics: {metrics_lr}")

        logger.info("Training random forest baseline...")
        forest = RandomForestRegressor(n_estimators=200, random_state=self.random_seed, n_jobs=1)
        start = time.perf_counter()
        forest.fit(X_train_tab, y_train_tab)
        forest_training_time = time.perf_counter() - start
        start = time.perf_counter()
        forest_predictions_scaled = forest.predict(X_test_tab)
        forest_inference_time = time.perf_counter() - start
        forest_predictions = preprocessor.inverse_transform_target(forest_predictions_scaled)
        metrics_forest = compute_regression_metrics(
            y_test_cm, forest_predictions, forest_training_time, forest_inference_time
        )
        self.models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(forest, self.models_dir / "random_forest.joblib")
        logger.info(f"Random forest metrics: {metrics_forest}")

        # -------------------------------------------------------------
        # Experiment 2: Stacked LSTM Neural Network
        # -------------------------------------------------------------
        logger.info("Executing Experiment 2: Stacked LSTM Model...")
        lstm_model = self.trainer.train_lstm_model(
            X_train_seq, y_train_seq, val_data=(validation["X"], validation["y"]),
            epochs=epochs, batch_size=batch_size
        )
        lstm_preds_scaled = lstm_model.predict(X_test_seq)
        lstm_preds_cm = preprocessor.inverse_transform_target(lstm_preds_scaled)
        metrics_lstm = compute_regression_metrics(y_test_cm, lstm_preds_cm, lstm_model.training_time, lstm_model.inference_time)
        logger.info(f"Exp 2 LSTM Metrics: {metrics_lstm}")

        # -------------------------------------------------------------
        # Experiment 3: Model Comparison & Results Artifact Export
        # -------------------------------------------------------------
        logger.info("Executing Experiment 3: Comparative Analysis & Plot Generation...")
        df_comparison = ModelComparison.create_comparison_dataframe(metrics_lr, metrics_lstm)
        start = time.perf_counter()
        height_index = preprocessor.feature_cols.index(preprocessor.target_col)
        persistence_scaled = X_test_seq[:, -1, height_index]
        persistence_cm = preprocessor.inverse_transform_target(persistence_scaled)
        persistence_time = time.perf_counter() - start
        metrics_persistence = compute_regression_metrics(y_test_cm, persistence_cm, 0.0, persistence_time)
        df_comparison = pd.concat([
            pd.DataFrame([{"Model": "Last observed height (Baseline)", **metrics_persistence}]),
            df_comparison,
            pd.DataFrame([{"Model": "Random Forest (Baseline)", **metrics_forest}]),
        ], ignore_index=True)
        for metric, improvement in (("RMSE", "RMSE Improvement (%)"), ("MAE", "MAE Improvement (%)")):
            baseline_value = float(metrics_lr[metric])
            if baseline_value > 0:
                df_comparison[improvement] = (
                    (baseline_value - df_comparison[metric]) / baseline_value * 100.0
                ).round(2)
            else:
                df_comparison[improvement] = 0.0
        
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        csv_export_path = self.results_dir / "metrics_summary.csv"
        df_comparison.to_csv(csv_export_path, index=False)
        logger.info(f"Exported metrics summary table to {csv_export_path}")
        predictions = test["metadata"].copy()
        predictions["observed_height"] = y_test_cm
        predictions["last_height_prediction"] = persistence_cm
        predictions["linear_regression_prediction"] = lr_preds_cm
        predictions["lstm_prediction"] = lstm_preds_cm
        predictions["random_forest_prediction"] = forest_predictions
        predictions.to_csv(self.results_dir / "test_predictions.csv", index=False)
        (self.results_dir / "evaluation_split.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")

        # Generate plots
        plot_actual_vs_predicted(y_test_cm, lr_preds_cm, lstm_preds_cm, save_path=self.figures_dir / "actual_vs_predicted.png", y_pred_forest=forest_predictions)
        plot_residuals(y_test_cm, lr_preds_cm, lstm_preds_cm, save_path=self.figures_dir / "residuals_comparison.png", y_pred_forest=forest_predictions)
        if lstm_model.history:
            plot_training_loss(lstm_model.history, save_path=self.figures_dir / "lstm_training_loss.png")

        return {
            "preprocessor": preprocessor,
            "lr_model": lr_model,
            "lstm_model": lstm_model,
            "random_forest_model": forest,
            "comparison_table": df_comparison,
            "metrics_lr": metrics_lr,
            "metrics_lstm": metrics_lstm,
            "metrics_persistence": metrics_persistence,
            "metrics_random_forest": metrics_forest,
            "split_info": split_info,
            "y_test_cm": y_test_cm,
            "lr_preds_cm": lr_preds_cm,
            "lstm_preds_cm": lstm_preds_cm
        }
