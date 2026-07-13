import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Set
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit

logger = logging.getLogger("pipeline.feature_selection")


class FeatureSelector:
    """
    Feature selector to prune near-zero-variance, highly correlated, and low-importance features
    while preserving business-essential features. Includes checks for look-ahead bias leakage.
    """

    def __init__(
        self,
        date_column: str = "Sales_Date",
        target_column: str = "Sales_Qty",
        segmentation_columns: List[str] = None,
        verbose: bool = True,
        random_state: int = 42,
    ):
        self.date_column = date_column
        self.target_column = target_column
        self.segmentation_columns = segmentation_columns or ["Sub_World_Area"]
        self.verbose = verbose
        self.random_state = random_state

        # Essential features that should always be preserved if they exist
        self.essential_features = {
            "Sub_World_Area",
            "Model_Family",
            "Average_Unit_Price",
            "Fiscal_Month",
            "Fiscal_Quarter",
            "Fiscal_Year",
            "ARCA_OIL_And_GAS_Index",
            "Dow_Jones_Index",
            "WTI_Stock_Value",
            "Fidelity_Chemical_Index",
            "Total_Rig_Count",
        }

    def _filter_features_by_horizon(self, df: pd.DataFrame, horizon: int) -> pd.DataFrame:
        """
        Scan all columns and drop any target lags or rolling windows <= horizon
        to mathematically enforce no target look-ahead leakage.
        """
        df = df.copy()
        features_to_drop = []

        for col in df.columns:
            if col in [self.date_column, self.target_column] + self.segmentation_columns:
                continue

            # Check target lag features (new or old naming conventions)
            if "target_lag_" in col or "Sales_Qty_lag_" in col:
                try:
                    # Extract lag number
                    if "target_lag_" in col:
                        lag_str = col.split("target_lag_")[1].split("_")[0]
                    else:
                        lag_str = col.split("Sales_Qty_lag_")[1].split("_")[0]
                    lag_num = int(lag_str)

                    if lag_num <= horizon:
                        features_to_drop.append(col)
                        if self.verbose:
                            logger.info(f"  [Leakage Prevention] Dropping '{col}' (lag {lag_num} <= horizon {horizon})")
                except Exception:
                    pass

            # Check rolling features
            elif "target_roll_" in col or "rollmean_" in col or "rollstd_" in col:
                try:
                    # Extract window size
                    if "target_roll_" in col:
                        window_str = col.split("target_roll_")[1].split("w")[0]
                    elif "rollmean_" in col:
                        window_str = col.split("rollmean_")[1].split("_")[0]
                    else:
                        window_str = col.split("rollstd_")[1].split("_")[0]
                    window_size = int(window_str)

                    if window_size <= horizon:
                        features_to_drop.append(col)
                        if self.verbose:
                            logger.info(f"  [Leakage Prevention] Dropping '{col}' (window {window_size} <= horizon {horizon})")
                except Exception:
                    pass

        if features_to_drop:
            df = df.drop(columns=features_to_drop)
            logger.info(f"Dropped {len(features_to_drop)} look-ahead features for horizon {horizon}w.")

        return df

    def _remove_constant_and_low_variance(self, df: pd.DataFrame, feature_cols: List[str]) -> List[str]:
        """Remove constant and near-constant columns."""
        valid_cols = []
        for col in feature_cols:
            if col in self.essential_features:
                valid_cols.append(col)
                continue

            # Calculate variance or unique ratio
            val_range = df[col].max() - df[col].min()
            if pd.isnull(val_range) or val_range < 1e-6:
                logger.info(f"  Dropping near-constant column: {col}")
                continue
            valid_cols.append(col)
        return valid_cols

    def _remove_correlated_features(
        self, df: pd.DataFrame, feature_cols: List[str], max_correlation: float
    ) -> List[str]:
        """
        Prune highly correlated features, keeping the one with higher correlation
        to the target. Always preserves essential features.
        """
        logger.info(f"Checking correlation among {len(feature_cols)} features...")
        features_to_keep = set(feature_cols)
        essential_cols = features_to_keep.intersection(self.essential_features)
        candidate_cols = list(features_to_keep - essential_cols)

        # Compute correlation matrix for candidate columns
        if not candidate_cols:
            return list(features_to_keep)

        corr_matrix = df[candidate_cols].corr().abs()
        
        # Calculate correlation of all features with target to break ties
        target_corr = df[candidate_cols].apply(lambda x: df[self.target_column].corr(x)).abs().fillna(0.0)

        dropped = set()
        for i in range(len(candidate_cols)):
            col1 = candidate_cols[i]
            if col1 in dropped:
                continue

            for j in range(i + 1, len(candidate_cols)):
                col2 = candidate_cols[j]
                if col2 in dropped:
                    continue

                if corr_matrix.loc[col1, col2] > max_correlation:
                    # Keep the one with higher correlation to target
                    if target_corr[col1] >= target_corr[col2]:
                        dropped.add(col2)
                        features_to_keep.discard(col2)
                    else:
                        dropped.add(col1)
                        features_to_keep.discard(col1)
                        break

        logger.info(f"Correlation check complete. Dropped {len(dropped)} highly correlated features.")
        return list(features_to_keep)

    def select_features_for_horizon(
        self,
        df: pd.DataFrame,
        horizon: int,
        target_n_features: int = 35,
        max_correlation: float = 0.85,
        preserve_essential: bool = True,
        method: str = "lightgbm",
        cv_folds: int = 3,
    ) -> Dict[str, Any]:
        """
        Run the complete feature selection pipeline for a single horizon.
        Inputs:
            df: training split dataframe containing date, target, and engineered features.
        """
        logger.info(f"Selecting features for horizon {horizon}w...")
        
        # 1. First enforce strict direct forecasting horizon-specific lag checks
        df_filtered = self._filter_features_by_horizon(df, horizon)

        # Exclude metadata columns from predictors
        meta_cols = [self.date_column, self.target_column] + self.segmentation_columns
        feature_cols = [c for c in df_filtered.columns if c not in meta_cols]

        # 2. Filter constant and near-constant columns
        feature_cols = self._remove_constant_and_low_variance(df_filtered, feature_cols)

        # 3. Correlation-based pruning
        feature_cols = self._remove_correlated_features(df_filtered, feature_cols, max_correlation)

        # 4. Importance-based pruning
        final_features = feature_cols
        essential_present = [f for f in feature_cols if f in self.essential_features]
        non_essential_candidates = [f for f in feature_cols if f not in self.essential_features]

        if len(feature_cols) > target_n_features and len(non_essential_candidates) > 0:
            logger.info(f"Feature count ({len(feature_cols)}) exceeds target ({target_n_features}). Running importance-based selection...")
            
            # Prepare X and y
            X = df_filtered[feature_cols]
            y = df_filtered[self.target_column]

            # Fit LightGBM with TimeSeriesSplit to calculate feature importances
            tscv = TimeSeriesSplit(n_splits=cv_folds)
            importances = np.zeros(len(feature_cols))

            for train_idx, val_idx in tscv.split(X):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

                # Setup LGBM Regressor
                lgb_reg = lgb.LGBMRegressor(
                    n_estimators=100,
                    learning_rate=0.05,
                    max_depth=5,
                    random_state=self.random_seed,
                    verbosity=-1,
                    n_jobs=-1,
                )
                
                lgb_reg.fit(X_train, y_train)
                importances += lgb_reg.feature_importances_ / cv_folds

            importance_series = pd.Series(importances, index=feature_cols).sort_values(ascending=False)
            
            # Select top non-essential features based on importance
            n_essential = len(essential_present)
            n_to_select = max(0, target_n_features - n_essential)
            
            importance_selected = importance_series.drop(essential_present).head(n_to_select).index.tolist()
            final_features = list(set(essential_present) | set(importance_selected))
            
            logger.info(f"Importance selection complete. Kept {len(essential_present)} essential + {len(importance_selected)} importance-based features.")
        else:
            logger.info(f"Feature count ({len(feature_cols)}) is within target ({target_n_features}). Keeping all features.")

        # Re-sort features so that essentials are listed first, then others alphabetically
        final_features = sorted(final_features, key=lambda x: (x not in self.essential_features, x))

        # Return subset dataframe and selection summaries
        df_selected = df_filtered[[self.date_column, self.target_column] + self.segmentation_columns + final_features].copy()
        
        return {
            "dataframe": df_selected,
            "final": final_features,
            "essential": essential_present,
            "importance_selected": [f for f in final_features if f not in essential_present],
        }
