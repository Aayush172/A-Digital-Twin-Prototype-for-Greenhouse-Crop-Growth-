"""
Growth Predictor Interface.
Provides real-time single-step and multi-horizon crop growth predictions for the Digital Twin state update engine.
"""

import numpy as np
import pandas as pd
from typing import Union, Dict, Any, List

from models.preprocess import DataPreprocessor
from models.linear_regression_model import BaselineLinearRegressionModel
from models.lstm_model import GreenhouseLSTMModel
from utils.logger import get_logger

logger = get_logger("GrowthPredictor")

class GrowthPredictor:
    """Provides inference services for plant height growth forecasting."""

    def __init__(self, preprocessor: DataPreprocessor,
                 lr_model: BaselineLinearRegressionModel,
                 lstm_model: GreenhouseLSTMModel):
        self.preprocessor = preprocessor
        self.lr_model = lr_model
        self.lstm_model = lstm_model

    def predict_next_height_cm(self, recent_history_df: pd.DataFrame, model_type: str = "lstm") -> float:
        """
        Predicts next step plant height (cm) given recent history window (DataFrame of length >= sequence_length).
        """
        if len(recent_history_df) < self.preprocessor.sequence_length:
            raise ValueError(f"History window must contain at least {self.preprocessor.sequence_length} timesteps.")

        if "plant_id" in recent_history_df.columns and recent_history_df["plant_id"].nunique(dropna=False) != 1:
            raise ValueError("History must contain observations for one plant-season")
        window_df = recent_history_df.copy()
        if "timestamp" in window_df.columns:
            window_df["timestamp"] = pd.to_datetime(window_df["timestamp"], errors="raise")
            window_df = window_df.sort_values("timestamp", kind="stable")
        window_df = window_df.tail(self.preprocessor.sequence_length)
        df_scaled = self.preprocessor.transform(window_df)
        feat_matrix = df_scaled[self.preprocessor.feature_cols].to_numpy()

        if model_type.lower() == "lstm":
            X_seq = np.expand_dims(feat_matrix, axis=0)
            pred_scaled = self.lstm_model.predict(X_seq)[-1]
        elif model_type.lower() in ["lr", "linear_regression"]:
            X_tab = feat_matrix.flatten().reshape(1, -1)
            pred_scaled = self.lr_model.predict(X_tab)[-1]
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        pred_cm = float(self.preprocessor.inverse_transform_target(np.array([pred_scaled]))[0])
        return pred_cm
