"""
Unit tests for Linear Regression and Stacked LSTM Models.
"""

import pytest
import numpy as np
import torch
from models.linear_regression_model import BaselineLinearRegressionModel
from models.lstm_model import GreenhouseLSTMModel

def test_linear_regression_fit_predict():
    X_train = np.random.randn(50, 12 * 5)
    y_train = np.random.randn(50)

    model = BaselineLinearRegressionModel()
    model.fit(X_train, y_train)

    preds = model.predict(X_train)
    assert len(preds) == 50

def test_lstm_model_fit_predict():
    X_train = np.random.randn(40, 12, 5)
    y_train = np.random.randn(40)

    model = GreenhouseLSTMModel(sequence_length=12, n_features=5, lstm_units=[16, 8])
    res = model.fit(X_train, y_train, epochs=2, batch_size=16)

    assert "training_time_sec" in res
    preds = model.predict(X_train)
    assert len(preds) == 40


def test_lstm_recurrent_weights_train_and_checkpoint_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    inputs = rng.normal(size=(24, 6, 3)).astype(np.float32)
    targets = inputs[:, -1, 0] + inputs[:, -2, 1]
    model = GreenhouseLSTMModel(sequence_length=6, n_features=3, lstm_units=[8, 4], dropout_rate=0)
    initial_weights = [
        layer.weight_hh_l0.detach().clone()
        for layer in (model.network.lstm1, model.network.lstm2)
    ]
    checkpoint = tmp_path / "best.pt"

    result = model.fit(inputs[:20], targets[:20], val_data=(inputs[20:], targets[20:]),
                       epochs=2, batch_size=8, checkpoint_path=checkpoint)

    assert result["epochs_run"] == 2
    assert len(model.history["val_loss"]) == 2
    for initial, layer in zip(initial_weights, (model.network.lstm1, model.network.lstm2)):
        assert not torch.equal(initial, layer.weight_hh_l0)
    restored = GreenhouseLSTMModel()
    restored.load(checkpoint)
    np.testing.assert_allclose(model.predict(inputs), restored.predict(inputs), rtol=1e-6, atol=1e-7)
    assert restored.is_trained
