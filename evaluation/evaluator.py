import logging
import numpy as np
from typing import Dict

logger = logging.getLogger("pipeline.evaluation")


class DemandEvaluator:
    """
    Standard demand forecasting evaluator computing key supply-chain accuracy metrics.
    Includes robust handling for zero actuals to prevent division-by-zero errors.
    """

    @staticmethod
    def calculate_wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Weighted Mean Absolute Percentage Error (wMAPE)."""
        sum_actuals = np.sum(y_true)
        if sum_actuals == 0:
            return 0.0 if np.sum(y_pred) == 0 else 100.0
        return (np.sum(np.abs(y_true - y_pred)) / sum_actuals) * 100.0

    @staticmethod
    def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Absolute Percentage Error (MAPE) with zero-protection."""
        mask = y_true != 0
        if np.sum(mask) == 0:
            return 0.0
        return np.mean(np.abs(y_true[mask] - y_pred[mask]) / y_true[mask]) * 100.0

    @staticmethod
    def calculate_mase(y_train: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Absolute Scaled Error (MASE)."""
        # Calculate training naive absolute difference (1-period lag)
        if len(y_train) <= 1:
            mae_naive = 1.0
        else:
            mae_naive = np.mean(np.abs(np.diff(y_train)))
            if mae_naive == 0:
                mae_naive = 1.0

        mae_test = np.mean(np.abs(y_true - y_pred))
        return mae_test / mae_naive

    @staticmethod
    def calculate_rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Root Mean Squared Logarithmic Error (RMSLE)."""
        return np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))

    def evaluate(self, y_train: np.ndarray, y_pred_train: np.ndarray, y_true: np.ndarray, y_pred_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate forecast metrics for a model on both train and test predictions.
        """
        # Test error metrics
        mae = np.mean(np.abs(y_true - y_pred_test))
        mse = np.mean((y_true - y_pred_test) ** 2)
        rmse = np.sqrt(mse)
        
        wmape = self.calculate_wmape(y_true, y_pred_test)
        mape = self.calculate_mape(y_true, y_pred_test)
        rmsle = self.calculate_rmsle(y_true, y_pred_test)
        mase = self.calculate_mase(y_train, y_true, y_pred_test)

        # R2 score
        ss_res = np.sum((y_true - y_pred_test) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1.0 - (ss_res / (ss_tot + 1e-10))

        # Bias percentage
        sum_actuals = np.sum(y_true)
        bias_pct = ((np.sum(y_pred_test) - sum_actuals) / (sum_actuals + 1e-10)) * 100.0

        # Tracking signal: cumulative bias / MAD
        residuals = y_true - y_pred_test
        cum_error = np.sum(residuals)
        mad = np.mean(np.abs(residuals))
        tracking_signal = cum_error / (mad + 1e-10) if len(residuals) > 0 else 0.0

        return {
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "wmape": float(wmape),
            "rmsle": float(rmsle),
            "mase": float(mase),
            "r2": float(r2),
            "bias_pct": float(bias_pct),
            "tracking_signal": float(tracking_signal),
        }
