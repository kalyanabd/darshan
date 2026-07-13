import logging
import numpy as np
import pandas as pd
from typing import Optional, Any
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted
import xgboost as xgb

logger = logging.getLogger("pipeline.models.hurdle")


class HurdleModel(BaseEstimator, RegressorMixin):
    """
    A Hurdle Model for intermittent demand forecasting.
    Consists of:
      1. A binary classifier to predict P(demand > 0)
      2. A regressor to predict demand magnitude, trained only on positive sales.
    """

    def __init__(
        self,
        classifier: Optional[BaseEstimator] = None,
        regressor: Optional[BaseEstimator] = None,
        random_state: int = 42,
    ):
        self.classifier = classifier
        self.regressor = regressor
        self.random_state = random_state
        
        # Default sub-models if none are provided
        self._default_classifier = xgb.XGBClassifier(
            objective="binary:logistic",
            random_state=self.random_state,
            n_jobs=-1,
            eval_metric="logloss",
            subsample=0.8,
            colsample_bytree=0.8,
        )
        self._default_regressor = xgb.XGBRegressor(
            objective="reg:absoluteerror",
            random_state=self.random_state,
            n_jobs=-1,
            subsample=0.8,
            colsample_bytree=0.8,
        )
        self.is_fitted_ = False

    def fit(self, X: Any, y: Any, sample_weight: Optional[np.ndarray] = None) -> "HurdleModel":
        """
        Fit the classifier on zero/non-zero targets, and the regressor
        on positive-only target subsets.
        """
        # Convert to numpy arrays if pandas structures are passed
        X_arr = X.values if isinstance(X, (pd.DataFrame, pd.Series)) else np.asarray(X)
        y_arr = y.values if isinstance(y, (pd.DataFrame, pd.Series)) else np.asarray(y)

        # 1. Train classification hurdle (demand > 0)
        y_binary = (y_arr > 0).astype(int)
        
        clf = self.classifier if self.classifier is not None else self._default_classifier
        logger.info(f"Fitting Hurdle classifier on {len(y_binary)} samples...")
        if sample_weight is not None:
            clf.fit(X_arr, y_binary, sample_weight=sample_weight)
        else:
            clf.fit(X_arr, y_binary)
        self.fitted_classifier_ = clf

        # 2. Train regression hurdle (positive values only)
        pos_mask = y_arr > 0
        X_pos = X_arr[pos_mask]
        y_pos = y_arr[pos_mask]

        reg = self.regressor if self.regressor is not None else self._default_regressor

        if len(y_pos) >= 5:
            logger.info(f"Fitting Hurdle regressor on {len(y_pos)} positive demand samples...")
            if sample_weight is not None:
                reg.fit(X_pos, y_pos, sample_weight=sample_weight[pos_mask])
            else:
                reg.fit(X_pos, y_pos)
            self.fitted_regressor_ = reg
            self.skip_regression_ = False
        else:
            logger.warning(
                f"Too few positive demand samples ({len(y_pos)}) to fit regressor. "
                f"Predictions will fallback to zero."
            )
            self.skip_regression_ = True

        self.is_fitted_ = True
        return self

    def predict(self, X: Any) -> np.ndarray:
        """
        Predict demand: P(demand > 0) * E(demand | demand > 0)
        """
        check_is_fitted(self, "is_fitted_")
        X_arr = X.values if isinstance(X, (pd.DataFrame, pd.Series)) else np.asarray(X)

        # Get probability of positive demand
        probs = self.fitted_classifier_.predict_proba(X_arr)[:, 1]

        if self.skip_regression_:
            return np.zeros(len(X_arr))

        # Get predicted magnitude on positive samples
        preds_nonzero = self.fitted_regressor_.predict(X_arr)

        # Expected value prediction
        final_preds = probs * preds_nonzero
        
        # Ensure prediction is non-negative
        return np.maximum(final_preds, 0.0)
