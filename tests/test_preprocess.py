"""
Unit tests for DataPreprocessor module.
"""

import pytest
import pandas as pd
import numpy as np
from models.preprocess import DataPreprocessor

@pytest.fixture
def sample_dataframe():
    dates = pd.date_range("2026-05-01", periods=100, freq="1h")
    df = pd.DataFrame({
        "timestamp": dates,
        "temperature": np.random.uniform(18, 28, 100),
        "humidity": np.random.uniform(50, 80, 100),
        "co2": np.random.uniform(500, 900, 100),
        "light_intensity": np.random.uniform(0, 800, 100),
        "plant_height": np.linspace(5, 25, 100)
    })
    return df

def test_preprocessor_fit_transform(sample_dataframe):
    prep = DataPreprocessor(sequence_length=12)
    df_scaled = prep.fit_transform(sample_dataframe)

    assert "plant_height_scaled" in df_scaled.columns
    assert df_scaled["temperature"].max() <= 1.0 + 1e-12
    assert df_scaled["temperature"].min() >= -1e-12

def test_create_sequences(sample_dataframe):
    prep = DataPreprocessor(sequence_length=12)
    df_scaled = prep.fit_transform(sample_dataframe)
    X, y = prep.create_sequences(df_scaled)

    assert X.shape == (100 - 12, 12, 5)
    assert y.shape == (100 - 12,)


def test_scaler_fit_excludes_held_out_values(sample_dataframe):
    training = sample_dataframe.iloc[:70].copy()
    held_out = sample_dataframe.iloc[70:].copy()
    held_out["temperature"] = 1000.0
    held_out["plant_height"] = 1000.0

    prep = DataPreprocessor(sequence_length=3)
    prep.fit(training)
    transformed = prep.transform(held_out)

    assert prep.feature_scaler.data_max_[0] == training["temperature"].max()
    assert prep.target_scaler.data_max_[0] == training["plant_height"].max()
    assert transformed["temperature"].min() > 1
    assert transformed["plant_height_scaled"].min() > 1
    np.testing.assert_allclose(prep.inverse_transform_target(transformed["plant_height_scaled"].to_numpy()), held_out["plant_height"])
    assert transformed["timestamp"].tolist() == held_out["timestamp"].tolist()


def test_preprocessor_rejects_missing_values(sample_dataframe):
    sample_dataframe.loc[0, "temperature"] = np.nan
    with pytest.raises(ValueError, match="Missing or non-finite"):
        DataPreprocessor().fit(sample_dataframe)


def test_prediction_reuses_training_scalers(sample_dataframe):
    from models.predictor import GrowthPredictor

    class FixedModel:
        def predict(self, inputs):
            return np.array([0.5])

    prep = DataPreprocessor(sequence_length=3)
    prep.fit(sample_dataframe.iloc[:50])
    original_max = prep.feature_scaler.data_max_.copy()
    original_target_max = prep.target_scaler.data_max_.copy()
    recent = sample_dataframe.iloc[50:53].copy()
    recent["temperature"] = 1000.0
    recent["plant_height"] = 1000.0
    predictor = GrowthPredictor(prep, FixedModel(), FixedModel())

    result = predictor.predict_next_height_cm(recent, model_type="lstm")

    np.testing.assert_array_equal(prep.feature_scaler.data_max_, original_max)
    np.testing.assert_array_equal(prep.target_scaler.data_max_, original_target_max)
    assert result == pytest.approx((prep.target_scaler.data_min_[0] + original_target_max[0]) / 2)

