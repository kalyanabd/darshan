import os
import logging
import joblib
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

from src.models.hurdle import HurdleModel
from src.evaluation.evaluator import DemandEvaluator

# Graceful imports for optional dependencies
try:
    import optuna
except ImportError:
    optuna = None

try:
    import mlflow
except ImportError:
    mlflow = None

logger = logging.getLogger("pipeline.training")


class EnsembleBlendModel:
    """
    Weighted average ensemble of multiple trained regression models.
    Can be serialized and deserialized using joblib.
    """
    def __init__(self, models: Dict[str, Any], weights: Dict[str, float]):
        self.models = models
        self.weights = weights

    def predict(self, X) -> np.ndarray:
        preds = np.zeros(len(X))
        for name, model in self.models.items():
            preds += self.weights[name] * np.maximum(model.predict(X), 0.0)
        return preds


class MultiHorizonDemandTrainer:
    """
    Orchestrates production-grade training of multi-horizon direct forecasting models.
    Supports segment-based models, GPU acceleration, early stopping,
    walk-forward validation via Optuna, and MLflow logging.
    """

    def __init__(
        self,
        horizons: List[int],
        config: Dict[str, Any],
        random_seed: int = 42,
        verbose: bool = True,
    ):
        self.horizons = sorted(horizons)
        self.config = config
        self.random_seed = random_seed
        self.verbose = verbose
        
        self.target_column = "Sales_Qty"
        self.date_column = "Sales_Date"
        self.groupby_columns = ["Sub_World_Area", "Model_Family"]
        self.sort_by = ["Sales_Date", "Sub_World_Area", "Model_Family"]

        # Storage for models and metrics
        self.models: Dict[str, Any] = {}
        self.model_configs: Dict[str, Any] = {}
        self.horizon_best_models: Dict[str, Any] = {}
        self.predictions: Dict[str, Any] = {}
        self.test_data: Dict[str, Any] = {}

        # Setup MLflow Experiment
        if mlflow and self.config.get("enable_mlflow", False):
            try:
                mlflow.set_experiment(self.config.get("mlflow_experiment_name", "demand_forecasting_production"))
            except Exception as e:
                logger.warning(f"Failed to set MLflow experiment: {e}")

        # Check GPU/OpenCL availability to prevent hardware errors
        self.use_gpu = self.config.get("use_gpu", False)
        if self.use_gpu:
            logger.info("GPU acceleration enabled in config. Verifying device drivers...")
            try:
                # Test LightGBM with GPU device parameter
                import lightgbm as lgb_check
                check_model = lgb_check.LGBMRegressor(device="gpu", n_estimators=2, verbosity=-1)
                check_model.fit(np.random.randn(5, 2), np.random.randn(5))
                logger.info("  GPU/OpenCL check passed. Accelerating training.")
            except Exception as e:
                logger.warning(
                    f"  GPU/OpenCL diagnostics failed (device driver or OpenCL runtime not found): {e}. "
                    f"Falling back to CPU training for all models."
                )
                self.use_gpu = False

    def _create_horizon_target(self, df: pd.DataFrame, horizon: int) -> Tuple[pd.DataFrame, str]:
        """
        Create target variable for specific direct forecasting horizon: y_t = sales_{t+H}.
        Removes the last H rows which do not have future sales data.
        """
        df = df.copy().sort_values(self.sort_by).reset_index(drop=True)
        horizon_target = f"{self.target_column}_h{horizon}"
        
        # Shift target backwards (look H weeks into the future)
        df[horizon_target] = df.groupby(self.groupby_columns)[self.target_column].shift(-horizon)
        
        # Drop rows with NaN targets (the final H weeks)
        df_valid = df.dropna(subset=[horizon_target]).copy()
        
        if self.verbose:
            logger.info(f"  Horizon target '{horizon_target}' created: {len(df_valid)} valid samples (dropped {len(df) - len(df_valid)} edge rows).")
            
        return df_valid, horizon_target

    def _tune_xgboost_optuna(self, X_train: np.ndarray, y_train: np.ndarray, sample_weight: Optional[np.ndarray], cv_folds: int) -> Dict[str, Any]:
        """Optimize XGBoost hyperparameters using Optuna and walk-forward validation folds."""
        if not optuna:
            logger.warning("Optuna is not installed. Using default XGBoost hyperparameters.")
            return {"n_estimators": 150, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8}

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 2000),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
                "gamma": trial.suggest_float("gamma", 1e-8, 1.0, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
                "grow_policy": trial.suggest_categorical("grow_policy", ["depthwise", "lossguide"]),
                "tree_method": "hist",
                "random_state": self.random_seed,
                "n_jobs": -1,
                "objective": "reg:absoluteerror",
            }
            
            if self.use_gpu:
                params["device"] = "cuda"

            scores = []
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, y_tr = X_train.iloc[train_idx], y_train[train_idx]
                X_va, y_va = X_train.iloc[val_idx], y_train[val_idx]
                w_tr = sample_weight[train_idx] if sample_weight is not None else None
                w_va = sample_weight[val_idx] if sample_weight is not None else None
                
                model = xgb.XGBRegressor(
                    **params, 
                    early_stopping_rounds=self.config.get("early_stopping_rounds", 50)
                )
                model.fit(
                    X_tr, y_tr,
                    sample_weight=w_tr,
                    eval_set=[(X_va, y_va)],
                    sample_weight_eval_set=[w_va] if w_va is not None else None,
                    verbose=False
                )
                
                preds = np.maximum(model.predict(X_va), 0.0)
                zero_thresh = self.config.get("zero_threshold", 0.15)
                preds[preds < zero_thresh] = 0.0
                
                scores.append(np.mean(np.abs(y_va - preds)))
                
            return np.mean(scores)

        study = optuna.create_study(direction="minimize")
        study.optimize(
            objective, 
            n_trials=self.config.get("optuna_n_trials", 30),
            timeout=self.config.get("optuna_timeout", 600)
        )
        return study.best_params

    def _tune_lightgbm_optuna(self, X_train: np.ndarray, y_train: np.ndarray, sample_weight: Optional[np.ndarray], cv_folds: int) -> Dict[str, Any]:
        """Optimize LightGBM hyperparameters using Optuna and walk-forward validation folds."""
        if not optuna:
            logger.warning("Optuna is not installed. Using default LightGBM hyperparameters.")
            return {"n_estimators": 150, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "num_leaves": 31}

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 2000),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 255),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
                "random_state": self.random_seed,
                "n_jobs": -1,
                "objective": "regression_l1",
                "verbosity": -1,
            }
            
            if self.use_gpu:
                params["device"] = "gpu"

            scores = []
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, y_tr = X_train.iloc[train_idx], y_train[train_idx]
                X_va, y_va = X_train.iloc[val_idx], y_train[val_idx]
                w_tr = sample_weight[train_idx] if sample_weight is not None else None
                
                callbacks = [lgb.early_stopping(stopping_rounds=self.config.get("early_stopping_rounds", 50), verbose=False)]
                
                model = lgb.LGBMRegressor(**params)
                model.fit(
                    X_tr, y_tr,
                    sample_weight=w_tr,
                    eval_set=[(X_va, y_va)],
                    callbacks=callbacks
                )
                
                preds = np.maximum(model.predict(X_va), 0.0)
                zero_thresh = self.config.get("zero_threshold", 0.15)
                preds[preds < zero_thresh] = 0.0
                
                scores.append(np.mean(np.abs(y_va - preds)))
                
            return np.mean(scores)

        study = optuna.create_study(direction="minimize")
        study.optimize(
            objective, 
            n_trials=self.config.get("optuna_n_trials", 30),
            timeout=self.config.get("optuna_timeout", 600)
        )
        return study.best_params

    def _tune_catboost_optuna(self, X_train: np.ndarray, y_train: np.ndarray, sample_weight: Optional[np.ndarray], cv_folds: int) -> Dict[str, Any]:
        """Optimize CatBoost hyperparameters using Optuna and walk-forward validation folds."""
        if not optuna:
            logger.warning("Optuna is not installed. Using default CatBoost hyperparameters.")
            return {"iterations": 150, "depth": 5, "learning_rate": 0.05, "l2_leaf_reg": 3.0}

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        def objective(trial):
            params = {
                "iterations": trial.suggest_int("iterations", 100, 2000),
                "depth": trial.suggest_int("depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 10.0, log=True),
                "random_seed": self.random_seed,
                "loss_function": "MAE",
                "verbose": 0,
                "thread_count": -1,
            }
            
            if self.use_gpu:
                params["task_type"] = "GPU"

            scores = []
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, y_tr = X_train.iloc[train_idx], y_train[train_idx]
                X_va, y_va = X_train.iloc[val_idx], y_train[val_idx]
                w_tr = sample_weight[train_idx] if sample_weight is not None else None
                
                model = CatBoostRegressor(**params, early_stopping_rounds=self.config.get("early_stopping_rounds", 50))
                model.fit(
                    X_tr, y_tr,
                    sample_weight=w_tr,
                    eval_set=[(X_va, y_va)],
                    verbose=False
                )
                
                preds = np.maximum(model.predict(X_va), 0.0)
                zero_thresh = self.config.get("zero_threshold", 0.15)
                preds[preds < zero_thresh] = 0.0
                
                scores.append(np.mean(np.abs(y_va - preds)))
                
            return np.mean(scores)

        study = optuna.create_study(direction="minimize")
        study.optimize(
            objective, 
            n_trials=self.config.get("optuna_n_trials", 30),
            timeout=self.config.get("optuna_timeout", 600)
        )
        return study.best_params

    def _tune_hurdle_optuna(self, X_train: np.ndarray, y_train: np.ndarray, sample_weight: Optional[np.ndarray], cv_folds: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Independently tune classification hurdle and magnitude regressor using Optuna."""
        if not optuna:
            logger.warning("Optuna is not installed. Using default Hurdle sub-model configurations.")
            return (
                {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.05, "colsample_bytree": 0.8},
                {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.05, "colsample_bytree": 0.8}
            )

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        # 1. Tune Classifier sub-model
        y_binary = (y_train > 0).astype(int)
        
        def classifier_objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 50, 1000),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
                "random_state": self.random_seed,
                "n_jobs": -1,
                "objective": "binary:logistic",
                "eval_metric": "logloss",
            }
            
            scores = []
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, y_tr = X_train.iloc[train_idx], y_binary[train_idx]
                X_va, y_va = X_train.iloc[val_idx], y_binary[val_idx]
                w_tr = sample_weight[train_idx] if sample_weight is not None else None
                
                clf = xgb.XGBClassifier(**params, early_stopping_rounds=self.config.get("early_stopping_rounds", 50))
                clf.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_va, y_va)], verbose=False)
                
                from sklearn.metrics import log_loss
                preds = clf.predict_proba(X_va)[:, 1]
                scores.append(log_loss(y_va, preds))
            return np.mean(scores)
            
        clf_study = optuna.create_study(direction="minimize")
        clf_study.optimize(classifier_objective, n_trials=self.config.get("optuna_n_trials", 15), timeout=300)
        best_clf_params = clf_study.best_params
        
        # 2. Tune Regressor sub-model on positive samples
        pos_mask = y_train > 0
        X_pos = X_train[pos_mask]
        y_pos = y_train[pos_mask]
        w_pos = sample_weight[pos_mask] if sample_weight is not None else None
        
        if len(y_pos) < 15:
            best_reg_params = {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8}
            return best_clf_params, best_reg_params

        pos_tscv = TimeSeriesSplit(n_splits=min(cv_folds, len(y_pos) - 2))
        
        def regressor_objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 50, 1000),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
                "random_state": self.random_seed,
                "n_jobs": -1,
                "objective": "reg:absoluteerror",
            }
            scores = []
            for train_idx, val_idx in pos_tscv.split(X_pos):
                X_tr, y_tr = X_pos.iloc[train_idx], y_pos[train_idx]
                X_va, y_va = X_pos.iloc[val_idx], y_pos[val_idx]
                w_tr = w_pos[train_idx] if w_pos is not None else None
                
                reg = xgb.XGBRegressor(**params, early_stopping_rounds=self.config.get("early_stopping_rounds", 30))
                reg.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_va, y_va)], verbose=False)
                
                preds = np.maximum(reg.predict(X_va), 0.0)
                zero_thresh = self.config.get("zero_threshold", 0.15)
                preds[preds < zero_thresh] = 0.0
                
                scores.append(np.mean(np.abs(y_va - preds)))
            return np.mean(scores)
            
        reg_study = optuna.create_study(direction="minimize")
        reg_study.optimize(regressor_objective, n_trials=self.config.get("optuna_n_trials", 15), timeout=300)
        best_reg_params = reg_study.best_params
        
        return best_clf_params, best_reg_params

    def train_single_horizon(
        self,
        segmented_data: Dict[str, pd.DataFrame],
        segmented_data_test: Dict[str, pd.DataFrame],
        horizon: int,
        feature_columns: Optional[List[str]] = None,
        target_column: str = "Sales_Qty",
        test_start_date: Optional[str] = None,
        cv_folds: int = 3,
        early_stopping_rounds: int = 50,
        tune_hyperparameters: bool = False,
        n_bayes_iter: int = 20,
    ) -> Dict[str, Any]:
        """
        Train and evaluate all models for a single horizon across all segments.
        Tuning is executed using Optuna walk-forward splits if enabled.
        """
        logger.info(f"Training models for horizon {horizon} weeks...")
        horizon_results = {}

        for segment_key, segment_df in segmented_data.items():
            logger.info(f"Segment: {segment_key} | Horizon: {horizon}w")
            
            # 1. Create proper horizon target variable
            df_train_valid, horizon_target_col = self._create_horizon_target(segment_df, horizon)
            test_df = segmented_data_test[segment_key]
            df_test_valid, _ = self._create_horizon_target(test_df, horizon)

            if len(df_train_valid) < 10 or len(df_test_valid) < 1:
                logger.warning(f"Segment {segment_key} has too few samples for horizon {horizon}w. Skipping.")
                continue

            # Infer features
            if feature_columns is None:
                exclude_cols = [self.date_column, target_column, horizon_target_col, "Sub_World_Area", "Model_Family"]
                features = [col for col in df_train_valid.columns if col not in exclude_cols]
            else:
                features = [f for f in feature_columns if f in df_train_valid.columns]

            # Prepare X and y
            X_train = df_train_valid[features]
            y_train = df_train_valid[horizon_target_col].values
            X_test = df_test_valid[features]
            y_test = df_test_valid[horizon_target_col].values
            test_dates = df_test_valid[self.date_column].values

            # Calculate time-decay weights for training samples
            decay_rate = self.config.get("time_weight_decay", 0.002)
            n_samples = len(y_train)
            sample_weight = np.exp(np.linspace(-decay_rate * n_samples, 0.0, n_samples))

            # Save test info for monitoring
            horizon_segment_key = f"{segment_key}_h{horizon}"
            self.test_data[horizon_segment_key] = {
                "X_test": X_test,
                "y_test": y_test,
                "dates": test_dates,
                "features": features,
            }

            segment_results = {
                "models": {},
                "metrics": {},
                "y_train": y_train,
                "y_test": y_test,
                "feature_names": features,
            }

            # Setup Tuning Flag
            tuning_enabled = self.config.get("tune_hyperparameters", tune_hyperparameters)

            # -----------------------------------------------------------------
            # 1. XGBoost
            # -----------------------------------------------------------------
            if tuning_enabled and optuna:
                logger.info("  Tuning XGBoost using Optuna...")
                xgb_params = self._tune_xgboost_optuna(X_train, y_train, sample_weight, cv_folds)
            else:
                xgb_params = {
                    "n_estimators": 150,
                    "max_depth": 5,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "objective": "reg:absoluteerror",
                    "tree_method": "hist",
                    "random_state": self.random_seed,
                    "n_jobs": -1
                }
            
            if not tuning_enabled and self.use_gpu:
                xgb_params["device"] = "cuda"
            
            xgb_model = xgb.XGBRegressor(**xgb_params)
            xgb_model.fit(X_train, y_train, sample_weight=sample_weight)

            self.models[f"{horizon_segment_key}_xgboost"] = xgb_model
            self.model_configs[f"{horizon_segment_key}_xgboost"] = xgb_params
            segment_results["models"]["xgboost"] = xgb_model

            # -----------------------------------------------------------------
            # 2. LightGBM
            # -----------------------------------------------------------------
            if tuning_enabled and optuna:
                logger.info("  Tuning LightGBM using Optuna...")
                lgb_params = self._tune_lightgbm_optuna(X_train, y_train, sample_weight, cv_folds)
            else:
                lgb_params = {
                    "n_estimators": 150,
                    "max_depth": 5,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "num_leaves": 31,
                    "objective": "regression_l1",
                    "random_state": self.random_seed,
                    "n_jobs": -1,
                    "verbosity": -1
                }
                
            if not tuning_enabled and self.use_gpu:
                lgb_params["device"] = "gpu"
                
            lgb_model = lgb.LGBMRegressor(**lgb_params)
            lgb_model.fit(X_train, y_train, sample_weight=sample_weight)

            self.models[f"{horizon_segment_key}_lightgbm"] = lgb_model
            self.model_configs[f"{horizon_segment_key}_lightgbm"] = lgb_params
            segment_results["models"]["lightgbm"] = lgb_model

            # -----------------------------------------------------------------
            # 3. CatBoost
            # -----------------------------------------------------------------
            if tuning_enabled and optuna:
                logger.info("  Tuning CatBoost using Optuna...")
                cat_params = self._tune_catboost_optuna(X_train, y_train, sample_weight, cv_folds)
            else:
                cat_params = {
                    "iterations": 150,
                    "depth": 5,
                    "learning_rate": 0.05,
                    "l2_leaf_reg": 3.0,
                    "loss_function": "MAE",
                    "random_seed": self.random_seed,
                    "verbose": 0,
                    "thread_count": -1
                }
                
            if not tuning_enabled and self.use_gpu:
                cat_params["task_type"] = "GPU"
                
            cat_model = CatBoostRegressor(**cat_params)
            cat_model.fit(X_train, y_train, sample_weight=sample_weight)

            self.models[f"{horizon_segment_key}_catboost"] = cat_model
            self.model_configs[f"{horizon_segment_key}_catboost"] = cat_params
            segment_results["models"]["catboost"] = cat_model

            # -----------------------------------------------------------------
            # 4. Hurdle Model (Skip if there are no zeros)
            # -----------------------------------------------------------------
            n_zeros = np.sum(y_train == 0)
            if n_zeros >= 15:
                if tuning_enabled and optuna:
                    logger.info("  Tuning Hurdle sub-models independently using Optuna...")
                    clf_params, reg_params = self._tune_hurdle_optuna(X_train, y_train, sample_weight, cv_folds)
                else:
                    clf_params = {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.05, "colsample_bytree": 0.8}
                    reg_params = {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.05, "colsample_bytree": 0.8}
                
                clf = xgb.XGBClassifier(**clf_params, objective="binary:logistic", random_state=self.random_seed, eval_metric="logloss", n_jobs=-1)
                reg = xgb.XGBRegressor(**reg_params, objective="reg:absoluteerror", random_state=self.random_seed, n_jobs=-1)
                
                hurdle_model = HurdleModel(classifier=clf, regressor=reg, random_state=self.random_seed)
                logger.info("  Training Hurdle model...")
                hurdle_model.fit(X_train, y_train, sample_weight=sample_weight)
                
                self.models[f"{horizon_segment_key}_hurdle"] = hurdle_model
                segment_results["models"]["hurdle"] = hurdle_model

            # -----------------------------------------------------------------
            # Blending and Evaluation
            # -----------------------------------------------------------------
            evaluator = DemandEvaluator()
            target_trans = self.config.get("target_transformation")
            zero_thresh = self.config.get("zero_threshold", 0.15)

            # A. Prepare original scale actuals
            y_train_orig = y_train.copy()
            y_test_orig = y_test.copy()
            if target_trans == "log1p":
                y_train_orig = np.maximum(np.expm1(y_train_orig), 0.0)
                y_test_orig = np.maximum(np.expm1(y_test_orig), 0.0)

            # B. Calculate model weights for ensembling based on training MAE
            model_maes = {}
            for name, model in segment_results["models"].items():
                y_tr_pred = np.maximum(model.predict(X_train), 0.0)
                if target_trans == "log1p":
                    y_tr_pred = np.maximum(np.expm1(y_tr_pred), 0.0)
                y_tr_pred[y_tr_pred < zero_thresh] = 0.0
                mae = np.mean(np.abs(y_train_orig - y_tr_pred))
                model_maes[name] = max(mae, 1e-4)

            # Inverse-MAE blending weights
            inv_sum = sum(1.0 / val for val in model_maes.values())
            weights = {name: (1.0 / val) / inv_sum for name, val in model_maes.items()}

            # Create and train the ensemble blend model
            ensemble_model = EnsembleBlendModel(segment_results["models"], weights)
            segment_results["models"]["ensemble"] = ensemble_model
            self.models[f"{horizon_segment_key}_ensemble"] = ensemble_model
            self.model_configs[f"{horizon_segment_key}_ensemble"] = {"weights": weights}

            # C. Evaluate all models (including ensemble)
            best_model_name = ""
            best_score = float("inf")
            selection_metric = self.config.get("model_selection_metric", "wmape")

            for name, model in segment_results["models"].items():
                y_pred_train = np.maximum(model.predict(X_train), 0.0)
                y_pred_test = np.maximum(model.predict(X_test), 0.0)

                # Inverse target transformation
                if target_trans == "log1p":
                    y_pred_train = np.maximum(np.expm1(y_pred_train), 0.0)
                    y_pred_test = np.maximum(np.expm1(y_pred_test), 0.0)

                # Apply zero thresholding post-processing
                y_pred_train[y_pred_train < zero_thresh] = 0.0
                y_pred_test[y_pred_test < zero_thresh] = 0.0

                metrics = evaluator.evaluate(y_train_orig, y_pred_train, y_test_orig, y_pred_test)
                segment_results["metrics"][name] = metrics

                # Save predictions on original scale
                if segment_key not in self.predictions:
                    self.predictions[segment_key] = {}
                self.predictions[segment_key][f"h{horizon}_{name}"] = {
                    "y_true": y_test_orig,
                    "y_pred": y_pred_test,
                    "dates": test_dates,
                }

                # Select best model based on validation metric
                score_val = metrics.get(selection_metric, metrics["wmape"])
                if score_val < best_score:
                    best_score = score_val
                    best_model_name = name

            wmape_score = segment_results["metrics"][best_model_name]["wmape"]
            logger.info(f"  Best Model for {segment_key} (h={horizon}w): {best_model_name.upper()} (Score ({selection_metric}): {best_score:.4f} | wMAPE: {wmape_score:.2f}%)")
            
            # Log results to MLflow
            if mlflow and self.config.get("enable_mlflow", False):
                try:
                    with mlflow.start_run(run_name=f"{segment_key}_h{horizon}", nested=True):
                        mlflow.log_param("segment", segment_key)
                        mlflow.log_param("horizon", horizon)
                        mlflow.log_param("best_model", best_model_name)
                        
                        # Log params
                        best_params = self.model_configs.get(f"{horizon_segment_key}_{best_model_name}", {})
                        for pk, pv in best_params.items():
                            mlflow.log_param(f"best_{best_model_name}_{pk}", pv)
                        
                        # Log metrics
                        best_metrics = segment_results["metrics"][best_model_name]
                        for mk, mv in best_metrics.items():
                            mlflow.log_metric(mk, mv)
                except Exception as e:
                    logger.warning(f"Failed to log run details to MLflow: {e}")

            # Register best model info
            best_model_key = f"{horizon_segment_key}_{best_model_name}"
            self.horizon_best_models[horizon_segment_key] = {
                "model_type": best_model_name,
                "score": best_score,
                "metrics": segment_results["metrics"][best_model_name],
                "model_key": best_model_key,
            }
            
            horizon_results[segment_key] = segment_results

        return horizon_results

    def export_predictions(self, output_dir: str = "model_results") -> Dict[str, pd.DataFrame]:
        """Save prediction actuals vs forecasts as CSV files."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        exported = {}
        for segment_key, h_preds in self.predictions.items():
            combined_df = None
            for key, data in h_preds.items():
                df = pd.DataFrame({
                    "Sales_Date": data["dates"],
                    f"Actual_{key}": data["y_true"],
                    f"Predicted_{key}": data["y_pred"],
                })
                if combined_df is None:
                    combined_df = df
                else:
                    combined_df = pd.merge(combined_df, df, on="Sales_Date", how="outer")
            
            if combined_df is not None:
                combined_df = combined_df.sort_values("Sales_Date")
                csv_path = output_path / f"{segment_key}_forecasts.csv"
                combined_df.to_csv(csv_path, index=False)
                exported[segment_key] = combined_df
                logger.info(f"Exported forecasts for '{segment_key}' to: {csv_path}")
                
        return exported

    def save_multi_horizon_models(
        self, base_path: str = "models", version: str = "v1", data_pipeline: Any = None
    ) -> str:
        """Serialize best models and preprocessing pipeline pipelines to disk."""
        save_dir = Path(base_path) / version
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save all best models
        for horizon_key, best_info in self.horizon_best_models.items():
            model_key = best_info["model_key"]
            model = self.models.get(model_key)
            if model:
                model_path = save_dir / f"{model_key}.joblib"
                joblib.dump(model, model_path)
                logger.info(f"Saved best model: {model_path}")

        # Save the preprocessing pipeline if provided
        if data_pipeline:
            pipeline_path = save_dir / "preprocessor_pipeline.joblib"
            joblib.dump(data_pipeline, pipeline_path)
            logger.info(f"Saved stateful preprocessor: {pipeline_path}")

        # Save model configurations and mapping metadata
        meta_path = save_dir / "best_model_metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.horizon_best_models, f, indent=4)
        logger.info(f"Saved model metadata to: {meta_path}")

        return str(save_dir)
