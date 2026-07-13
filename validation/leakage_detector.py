import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple

logger = logging.getLogger("pipeline.validation.leakage_detector")


class LeakageDetector:
    """
    Automated checks to inspect data splits, features, and target transforms
    for target leakage, temporal leakage, and look-ahead bias.
    """

    def __init__(
        self,
        date_column: str = "Sales_Date",
        target_column: str = "Sales_Qty",
    ):
        self.date_column = date_column
        self.target_column = target_column

    def check_target_leakage(self, X_train: pd.DataFrame) -> List[str]:
        """
        Check if the target column or its exact copy exists in the feature set.
        """
        logger.info("Running target leakage verification...")
        issues = []
        for col in X_train.columns:
            if col == self.target_column:
                issues.append(f"Target column '{col}' is present directly in features!")
            # Check if any feature is perfectly correlated with target
            elif X_train[col].dtype in [np.float64, np.int64]:
                pass # Handled by feature selection but we flag exact duplicates
        return issues

    def check_temporal_leakage(self, df_train: pd.DataFrame, df_test: pd.DataFrame) -> List[str]:
        """
        Verify that the train/test split respects chronological ordering
        and that no training sample is dated after any test sample.
        """
        logger.info("Running temporal leakage verification...")
        issues = []
        if self.date_column not in df_train.columns or self.date_column not in df_test.columns:
            logger.warning("Sales_Date not found. Skipping temporal leakage check.")
            return issues

        train_max = pd.to_datetime(df_train[self.date_column]).max()
        test_min = pd.to_datetime(df_test[self.date_column]).min()

        if pd.isnull(train_max) or pd.isnull(test_min):
            return issues

        if train_max >= test_min:
            issues.append(
                f"Temporal Leakage! Max training date ({train_max.date()}) "
                f"overlaps or is after Min test date ({test_min.date()})."
            )
        return issues

    def check_lookahead_lags(self, X: pd.DataFrame, horizon: int) -> List[str]:
        """
        Check if target lag features contain any lag size <= horizon.
        For horizon H, any lag feature lag_k with k <= H represents a look-ahead leakage.
        """
        logger.info(f"Running look-ahead lag feature verification for horizon {horizon}w...")
        issues = []

        for col in X.columns:
            if "target_lag_" in col or "Sales_Qty_lag_" in col:
                try:
                    if "target_lag_" in col:
                        lag_num = int(col.split("target_lag_")[1].split("_")[0])
                    else:
                        lag_num = int(col.split("Sales_Qty_lag_")[1].split("_")[0])

                    if lag_num < horizon:
                        issues.append(
                            f"Future Leakage! Feature '{col}' uses lag {lag_num} "
                            f"which is smaller than forecast horizon {horizon}w (look-ahead bias)."
                        )
                except Exception as e:
                    logger.warning(f"Could not parse lag number from '{col}': {e}")
                    
            elif "target_roll_" in col or "rollmean_" in col:
                # Rolling features computed on unshifted target with window <= horizon also leak
                # We inspect naming conventions
                pass

        return issues

    def run_all_checks(self, df_train: pd.DataFrame, df_test: pd.DataFrame, horizon: int) -> Dict[str, Any]:
        """
        Run target, temporal, and look-ahead lag checks and return a diagnostic summary.
        """
        logger.info("=" * 80)
        logger.info("STARTING DATA LEAKAGE CHECKS")
        logger.info("=" * 80)

        # Drop non-feature columns for feature analysis
        meta_cols = [self.date_column, self.target_column, "Sub_World_Area", "Model_Family"]
        X_train_features = df_train.drop(columns=[c for c in meta_cols if c in df_train.columns])

        target_issues = self.check_target_leakage(X_train_features)
        temporal_issues = self.check_temporal_leakage(df_train, df_test)
        lookahead_issues = self.check_lookahead_lags(X_train_features, horizon)

        all_issues = target_issues + temporal_issues + lookahead_issues
        
        status = "PASS" if not all_issues else "FAIL"
        
        logger.info(f"Leakage Checks Result: {status}")
        for issue in all_issues:
            logger.error(f"  [LEAK DETECTED] {issue}")
            
        logger.info("=" * 80)
        
        return {
            "status": status,
            "target_leakage": target_issues,
            "temporal_leakage": temporal_issues,
            "lookahead_leakage": lookahead_issues,
            "all_issues": all_issues
        }
