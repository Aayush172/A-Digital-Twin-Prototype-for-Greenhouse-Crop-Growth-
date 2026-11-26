"""Trainable stacked PyTorch LSTM for greenhouse crop growth prediction."""

import copy
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from utils.logger import get_logger

logger = get_logger("LSTMModel")


class _StackedLSTM(nn.Module):
    def __init__(self, n_features: int, lstm_units: list, dropout_rate: float):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, lstm_units[0], batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.lstm2 = nn.LSTM(lstm_units[0], lstm_units[1], batch_first=True)
        self.output = nn.Sequential(nn.Linear(lstm_units[1], 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.lstm1(inputs)
        sequence, _ = self.lstm2(self.dropout(sequence))
        return self.output(sequence[:, -1, :]).squeeze(-1)


class GreenhouseLSTMModel:
    """Stacked LSTM with trainable recurrent and dense weights."""

    def __init__(self, sequence_length: int = 24, n_features: int = 5,
                 lstm_units: list = None, dropout_rate: float = 0.2,
                 learning_rate: float = 0.001):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = list(lstm_units) if lstm_units is not None else [64, 32]
        if len(self.lstm_units) != 2 or any(units <= 0 for units in self.lstm_units):
            raise ValueError("lstm_units must contain two positive layer sizes")
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate

        with torch.random.fork_rng():
            torch.manual_seed(42)
            self.network = _StackedLSTM(n_features, self.lstm_units, dropout_rate)

        self.is_trained = False
        self.history = {"loss": [], "val_loss": []}
        self.training_time = 0.0
        self.inference_time = 0.0

    def _inputs(self, values: np.ndarray) -> torch.Tensor:
        inputs = np.asarray(values, dtype=np.float32)
        if inputs.ndim != 3 or inputs.shape[1:] != (self.sequence_length, self.n_features):
            raise ValueError(
                f"Expected inputs with shape (samples, {self.sequence_length}, {self.n_features})"
            )
        return torch.from_numpy(inputs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return one prediction per input sequence."""
        start_time = time.perf_counter()
        inputs = self._inputs(X)
        self.network.eval()
        with torch.no_grad():
            predictions = self.network(inputs).cpu().numpy() if len(inputs) else np.empty(0)
        self.inference_time = time.perf_counter() - start_time
        return predictions

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            epochs: int = 35, batch_size: int = 32,
            checkpoint_path: Optional[Path] = None) -> Dict[str, Any]:
        """Train all network parameters with Adam and mean squared error."""
        if epochs <= 0 or batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        inputs = self._inputs(X_train)
        targets = torch.as_tensor(np.asarray(y_train, dtype=np.float32).reshape(-1))
        if not len(inputs) or len(inputs) != len(targets):
            raise ValueError("Training inputs and targets must have equal nonzero lengths")

        validation = None
        if val_data is not None:
            val_inputs = self._inputs(val_data[0])
            val_targets = torch.as_tensor(np.asarray(val_data[1], dtype=np.float32).reshape(-1))
            if not len(val_inputs) or len(val_inputs) != len(val_targets):
                raise ValueError("Validation inputs and targets must have equal nonzero lengths")
            validation = (val_inputs, val_targets)

        logger.info(f"Training stacked PyTorch LSTM on X shape {X_train.shape} for {epochs} epochs...")
        start_time = time.perf_counter()
        self.history = {"loss": [], "val_loss": []}
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.learning_rate)
        loss_function = nn.MSELoss()
        best_state = None
        best_val_loss = float("inf")

        for _ in range(epochs):
            self.network.train()
            total_loss = 0.0
            for batch_inputs, batch_targets in loader:
                optimizer.zero_grad()
                loss = loss_function(self.network(batch_inputs), batch_targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch_inputs)
            self.history["loss"].append(total_loss / len(inputs))

            if validation is not None:
                self.network.eval()
                with torch.no_grad():
                    val_loss = loss_function(self.network(validation[0]), validation[1]).item()
                self.history["val_loss"].append(val_loss)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(self.network.state_dict())

        if best_state is not None:
            self.network.load_state_dict(best_state)
        self.training_time = time.perf_counter() - start_time
        self.is_trained = True
        if checkpoint_path is not None:
            self.save(checkpoint_path)
        logger.info(f"PyTorch LSTM training completed in {self.training_time:.2f} seconds.")
        return {
            "training_time_sec": self.training_time,
            "final_train_loss": self.history["loss"][-1],
            "epochs_run": len(self.history["loss"]),
        }

    def save(self, filepath: Path) -> None:
        """Save the architecture, trained weights, and training history."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format_version": 1,
            "sequence_length": self.sequence_length,
            "n_features": self.n_features,
            "lstm_units": self.lstm_units,
            "dropout_rate": self.dropout_rate,
            "learning_rate": self.learning_rate,
            "state_dict": self.network.state_dict(),
            "history": self.history,
            "training_time": self.training_time,
            "is_trained": self.is_trained,
        }, filepath)
        logger.info(f"Saved PyTorch LSTM model to {filepath}")

    def load(self, filepath: Path) -> None:
        """Load a PyTorch checkpoint; legacy NumPy models must be retrained."""
        try:
            checkpoint = torch.load(filepath, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ValueError("Could not load LSTM checkpoint; legacy NumPy models must be retrained") from exc
        if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
            raise ValueError("Unsupported LSTM checkpoint; legacy NumPy models must be retrained")
        self.sequence_length = checkpoint["sequence_length"]
        self.n_features = checkpoint["n_features"]
        self.lstm_units = checkpoint["lstm_units"]
        self.dropout_rate = checkpoint["dropout_rate"]
        self.learning_rate = checkpoint["learning_rate"]
        self.network = _StackedLSTM(self.n_features, self.lstm_units, self.dropout_rate)
        self.network.load_state_dict(checkpoint["state_dict"])
        self.network.eval()
        self.history = checkpoint["history"]
        self.training_time = checkpoint["training_time"]
        self.is_trained = checkpoint["is_trained"]
        logger.info(f"Loaded PyTorch LSTM model from {filepath}")