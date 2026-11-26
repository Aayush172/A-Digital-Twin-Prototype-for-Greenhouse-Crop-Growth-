"""
Unit tests for Evaluation Metrics and Model Comparison.
"""

import pytest
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from evaluation.metrics import compute_regression_metrics
from evaluation.comparison import ModelComparison
from evaluation.evaluator import Evaluator, prepare_temporal_splits

def test_compute_regression_metrics():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([11.0, 19.0, 31.0, 39.0])

    metrics = compute_regression_metrics(y_true, y_pred, training_time=1.5, inference_time=0.1)

    assert metrics["MAE"] == 1.0
    assert metrics["RMSE"] == 1.0
    assert metrics["R2"] > 0.95
    assert metrics["Training Time (s)"] == 1.5

def test_model_comparison_dataframe():
    m_lr = {"MAE": 2.5, "RMSE": 3.0, "R2": 0.85, "Training Time (s)": 0.1, "Inference Time (s)": 0.01}
    m_lstm = {"MAE": 0.8, "RMSE": 1.0, "R2": 0.98, "Training Time (s)": 15.0, "Inference Time (s)": 0.2}

    df_comp = ModelComparison.create_comparison_dataframe(m_lr, m_lstm)
    assert len(df_comp) == 2
    assert "RMSE Improvement (%)" in df_comp.columns
    assert df_comp["RMSE Improvement (%)"].iloc[1] > 60.0


def test_temporal_splits_are_train_only_and_plant_specific():
    rows = []
    for year in (2023, 2024, 2025):
        for plant in ("A", "B"):
            for step in range(5):
                rows.append({
                    "plant_id": f"{year}:{plant}",
                    "timestamp": pd.Timestamp(year, 5, step + 1),
                    "temperature": (year - 2022) * 100 + step,
                    "humidity": 60.0,
                    "co2": 400.0,
                    "light_intensity": 10.0,
                    "plant_height": 10 + step + (0 if plant == "A" else 100),
                })
    data = pd.DataFrame(rows).sample(frac=1, random_state=5)
    preprocessor, subsets, info = prepare_temporal_splits(data, sequence_length=2)

    assert info["samples"] == {"train": 6, "validation": 6, "test": 6}
    assert preprocessor.feature_scaler.data_max_[0] == 104
    assert subsets["test"]["X"][:, :, 0].min() > 1
    for name, year in (("train", 2023), ("validation", 2024), ("test", 2025)):
        metadata = subsets[name]["metadata"]
        assert metadata["timestamp"].dt.year.eq(year).all()
        assert metadata["plant_id"].str.startswith(str(year)).all()
        assert (metadata["history_start"] < metadata["history_end"]).all()
        assert (metadata["history_end"] < metadata["timestamp"]).all()
        heights = preprocessor.inverse_transform_target(subsets[name]["X"][:, :, -1].reshape(-1)).reshape(-1, 2)
        for plant_id, history in zip(metadata["plant_id"], heights):
            assert (history < 50).all() if plant_id.endswith(":A") else (history > 50).all()


def test_temporal_split_rejects_duplicate_plant_dates():
    data = pd.DataFrame({"plant_id": ["A", "A"], "timestamp": ["2023-01-01", "2023-01-01"]})
    with pytest.raises(ValueError, match="Duplicate plant ID"):
        prepare_temporal_splits(data, sequence_length=1)


def test_random_forest_trains_on_training_windows_and_exports_predictions(tmp_path, monkeypatch):
    rows = []
    for year in (2023, 2024, 2025):
        for plant in ("A", "B"):
            for step in range(5):
                rows.append({
                    "plant_id": f"{year}:{plant}",
                    "timestamp": pd.Timestamp(year, 5, step + 1),
                    "temperature": year - 2000 + step,
                    "humidity": 60.0,
                    "co2": 400.0,
                    "light_intensity": 10.0,
                    "plant_height": 10 + step + (0 if plant == "A" else 10),
                })
    data = pd.DataFrame(rows)
    preprocessor, splits, _ = prepare_temporal_splits(data, sequence_length=2)
    fitted_inputs = []
    original_fit = RandomForestRegressor.fit

    def capture_fit(model, inputs, targets, *args, **kwargs):
        fitted_inputs.append(np.array(inputs, copy=True))
        return original_fit(model, inputs, targets, *args, **kwargs)

    class FakeLSTM:
        training_time = 0.0
        inference_time = 0.0
        history = {"loss": [1.0], "val_loss": [1.0]}

        def predict(self, inputs):
            return np.zeros(len(inputs))

    monkeypatch.setattr(RandomForestRegressor, "fit", capture_fit)
    evaluator = Evaluator(tmp_path, tmp_path / "models", tmp_path / "figures", random_seed=7)
    monkeypatch.setattr(evaluator.trainer, "train_lstm_model", lambda *args, **kwargs: FakeLSTM())
    result = evaluator.run_experiments(data, sequence_length=2, epochs=1)

    np.testing.assert_array_equal(fitted_inputs[0], splits["train"]["X"].reshape(6, -1))
    assert "Random Forest (Baseline)" in result["comparison_table"]["Model"].values
    assert result["comparison_table"]["MAE Improvement (%)"].notna().all()
    assert result["comparison_table"]["RMSE Improvement (%)"].notna().all()
    saved_forest = joblib.load(tmp_path / "models" / "random_forest.joblib")
    assert saved_forest.random_state == 7
    exported = pd.read_csv(tmp_path / "test_predictions.csv")
    expected = preprocessor.inverse_transform_target(
        saved_forest.predict(splits["test"]["X"].reshape(6, -1))
    )
    np.testing.assert_allclose(exported["random_forest_prediction"], expected)
