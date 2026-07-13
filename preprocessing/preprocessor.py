import logging
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional, Any
from scipy import stats
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger("pipeline.preprocessing")


class StatefulPreprocessor:
    """
    A stateful preprocessor that fits statistical parameters only on training data
    to prevent target and preprocessing leakage into validation/testing sets.
    """

    def __init__(
        self,
        target_column: str = "Sales_Qty",
        date_column: str = "Sales_Date",
        groupby_columns: List[str] = None,
        sort_by: List[str] = None,
        target_transformation: Optional[str] = None,
    ):
        self.target_column = target_column
        self.date_column = date_column
        self.groupby_columns = groupby_columns or ["Sub_World_Area", "Model_Family"]
        self.sort_by = sort_by or ["Sales_Date", "Sub_World_Area", "Model_Family"]
        self.target_transformation = target_transformation

        # Numeric columns that need cleaning/standardization
        self.external_features = [
            "ARCA_OIL_And_GAS_Index",
            "Dow_Jones_Index",
            "WTI_Stock_Value",
            "Fidelity_Chemical_Index",
            "Total_Rig_Count",
        ]
        self.numeric_columns = [
            self.target_column,
            "Average_Unit_Price",
            "Fiscal_Month",
            "Fiscal_Quarter",
            "Fiscal_Year",
        ] + self.external_features

        # Stateful parameters fit on training data
        self.is_fit = False
        self.imputation_values: Dict[str, Any] = {}
        self.price_median_by_family: Dict[str, float] = {}
        self.winsorization_bounds: Dict[str, Tuple[float, float]] = {}
        self.boxcox_lambda: Optional[float] = None
        self.boxcox_shift: float = 0.0
        self.encoders: Dict[str, LabelEncoder] = {}

    def clean_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean formatting issues in numeric columns: commas, spaces, currency symbols.
        """
        df = df.copy()
        for col in self.numeric_columns:
            if col not in df.columns:
                continue
            try:
                # Standardize strings before casting to numeric
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.replace(",", "", regex=False)
                    .str.replace(" ", "", regex=False)
                    .str.replace("$", "", regex=False)
                    .str.replace("%", "", regex=False)
                    .str.replace("(", "-", regex=False)
                    .str.replace(")", "", regex=False)
                )
                df[col] = df[col].replace(
                    {
                        "nan": np.nan, "NaN": np.nan, "null": np.nan, "NULL": np.nan,
                        "none": np.nan, "None": np.nan, "NONE": np.nan,
                        "": np.nan, "-": np.nan, "--": np.nan, "n/a": np.nan, "N/A": np.nan,
                    }
                )
                df[col] = pd.to_numeric(df[col], errors="coerce")
            except Exception as e:
                logger.warning(f"Failed to clean numeric column '{col}': {e}")
        return df

    def filter_zero_only_products(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter out product-region pairs that have zero sales over their entire history.
        """
        logger.info("Filtering zero-only products...")
        before = len(df)
        df = df.groupby(self.groupby_columns, group_keys=False).filter(
            lambda g: (g[self.target_column] != 0).any()
        )
        logger.info(f"Removed {before - len(df)} rows from zero-only product-region pairs.")
        return df

    def fill_missing_weeks_per_group(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, bool, pd.DataFrame]:
        """
        Fills missing weeks in the time series for each product-region combination.
        Returns (reindexed_df, has_missing, log_df).
        """
        logger.info("Filling missing weeks per product-region combination...")
        df = df.copy().sort_values(self.sort_by)
        has_missing = False
        filled_log = []
        df_list = []

        for group_key, group_df in df.groupby(self.groupby_columns):
            if group_df[self.date_column].isnull().any():
                group_df = group_df.dropna(subset=[self.date_column])

            min_date = group_df[self.date_column].min()
            max_date = group_df[self.date_column].max()
            
            if pd.isnull(min_date) or pd.isnull(max_date):
                df_list.append(group_df)
                continue

            date_range = pd.date_range(start=min_date, end=max_date, freq="W")
            expected_weeks = len(date_range)
            actual_weeks = len(group_df)

            if actual_weeks < expected_weeks:
                has_missing = True
                reindexed = group_df.set_index(self.date_column).reindex(date_range)
                
                # Forward-fill target features safely, backward-fill, then fill rest with 0
                reindexed = reindexed.ffill().bfill().fillna(0)
                reindexed["Sub_World_Area"] = group_key[0]
                reindexed["Model_Family"] = group_key[1]
                reindexed = reindexed.reset_index().rename(columns={"index": self.date_column})
                df_list.append(reindexed)
                filled_log.append({str(group_key): expected_weeks - actual_weeks})
            else:
                df_list.append(group_df)

        if len(df_list) > 0:
            df_final = pd.concat(df_list, ignore_index=True)
        else:
            df_final = df

        df_final = df_final.drop_duplicates(subset=[self.date_column] + self.groupby_columns, keep="first")
        df_final = df_final.sort_values(self.sort_by)
        logger.info(f"Filled {len(filled_log)} groups with missing weeks.")
        return df_final, has_missing, pd.DataFrame(filled_log) if filled_log else pd.DataFrame()

    def fit(self, df_train: pd.DataFrame) -> "StatefulPreprocessor":
        """
        Fit preprocessing statistics ONLY on the training split.
        """
        logger.info("Fitting StatefulPreprocessor on training data...")
        df = df_train.copy()
        df = self.clean_numeric_columns(df)

        # 1. Fit median of Average_Unit_Price by Model_Family
        if "Model_Family" in df.columns and "Average_Unit_Price" in df.columns:
            price_medians = df.groupby("Model_Family")["Average_Unit_Price"].median()
            self.price_median_by_family = price_medians.to_dict()
        
        # 2. Fit imputation values for all columns
        for col in df.columns:
            if col == self.target_column:
                continue
            if col in self.external_features:
                # Continuous market indices get global medians
                self.imputation_values[col] = df[col].median()
            elif col == "Average_Unit_Price":
                self.imputation_values[col] = df[col].median()
            else:
                if df[col].dtype in ["object", "category"]:
                    modes = df[col].mode()
                    self.imputation_values[col] = modes[0] if len(modes) > 0 else "Unknown"
                else:
                    self.imputation_values[col] = df[col].median()

        # 3. Fit outlier winsorization bounds using MAD on train set only
        for col in [self.target_column, "Average_Unit_Price"]:
            if col not in df.columns:
                continue
            s = df[col].dropna()
            if len(s) >= 10:
                median = s.median()
                mad = np.median(np.abs(s - median))
                if mad == 0:
                    mad = 1.4826 * np.median(np.abs(s - median)) + 1e-5
                lower = median - 3 * mad
                upper = median + 3 * mad
                self.winsorization_bounds[col] = (lower, upper)
                logger.info(f"Winsorization bounds for '{col}' fit: [{lower:.2f}, {upper:.2f}]")

        # 4. Fit target transformation (Box-Cox) parameters
        if self.target_transformation == "boxcox":
            y = df[self.target_column].dropna()
            self.boxcox_shift = 1.0 - y.min() if y.min() <= 0 else 0.0
            shifted_y = y + self.boxcox_shift
            _, lmbda = stats.boxcox(shifted_y)
            self.boxcox_lambda = lmbda
            logger.info(f"Box-Cox shift fit: {self.boxcox_shift}, lambda fit: {self.boxcox_lambda:.4f}")

        self.is_fit = True
        return self

    def transform(self, df: pd.DataFrame, is_test: bool = False) -> pd.DataFrame:
        """
        Transform a dataset (train or test split) using parameters fit on training data.
        """
        if not self.is_fit:
            raise ValueError("Preprocessor must be fit before calling transform.")

        df = df.copy()
        if self.date_column in df.columns:
            df[self.date_column] = pd.to_datetime(df[self.date_column])

        df = self.clean_numeric_columns(df)

        # 1. Handle missing values using fit imputation parameters
        for col in df.columns:
            if df[col].isnull().sum() == 0:
                continue

            if col in self.external_features:
                # Linear interpolation for continuous columns, fallback to fit median
                df[col] = df[col].interpolate(method="linear", limit_direction="both")
                df[col] = df[col].fillna(self.imputation_values.get(col, 0.0))
            elif col == "Average_Unit_Price":
                if "Model_Family" in df.columns:
                    # Fill by family-specific median first
                    family_medians = df["Model_Family"].map(self.price_median_by_family)
                    df[col] = df[col].fillna(family_medians)
                # Fill remaining with global train median
                df[col] = df[col].fillna(self.imputation_values.get(col, 0.0))
            elif col == self.target_column:
                # Target is forward filled up to 2 steps, then filled with 0 (not looking forward!)
                df[col] = df[col].fillna(method="ffill", limit=2)
                df[col] = df[col].fillna(0.0)
            else:
                df[col] = df[col].fillna(self.imputation_values.get(col, 0.0))

        # 2. Outlier winsorization using bounds fit on train set
        for col, bounds in self.winsorization_bounds.items():
            if col in df.columns:
                lower, upper = bounds
                df[col] = df[col].clip(lower=lower, upper=upper)

        # 3. Apply target transformation fit on train set
        if self.target_transformation:
            if self.target_transformation == "log1p":
                df[self.target_column] = np.log1p(df[self.target_column].clip(lower=0.0))
            elif self.target_transformation == "boxcox":
                shifted = df[self.target_column] + self.boxcox_shift
                # If values are out of bounds, clip to prevent errors
                shifted = np.maximum(shifted, 1e-5)
                if self.boxcox_lambda == 0:
                    df[self.target_column] = np.log(shifted)
                else:
                    df[self.target_column] = (shifted**self.boxcox_lambda - 1) / self.boxcox_lambda

        # 4. Label Encode categorical variables
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        cat_cols = [c for c in cat_cols if c not in [self.date_column]]
        for col in cat_cols:
            if col not in self.encoders:
                # Fit new encoders for training or unseen values in test
                self.encoders[col] = LabelEncoder()
                df[col] = self.encoders[col].fit_transform(df[col].astype(str))
            else:
                # For test set, encode values safely (handle unseen classes as -1)
                le = self.encoders[col]
                # Reconstruct class map to avoid errors on new values
                class_mapping = {c: i for i, c in enumerate(le.classes_)}
                df[col] = df[col].astype(str).map(class_mapping).fillna(-1).astype(int)

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit on and transform a dataset simultaneously (typically the training set).
        """
        return self.fit(df).transform(df)

    def inverse_transform_target(self, y: np.ndarray) -> np.ndarray:
        """
        Invert target transformation on predictions.
        """
        if not self.target_transformation:
            return y
        
        y_inv = y.copy()
        if self.target_transformation == "log1p":
            y_inv = np.expm1(y_inv)
        elif self.target_transformation == "boxcox":
            if self.boxcox_lambda == 0:
                y_inv = np.exp(y_inv) - self.boxcox_shift
            else:
                y_inv = (y_inv * self.boxcox_lambda + 1) ** (1 / self.boxcox_lambda) - self.boxcox_shift
        return np.maximum(y_inv, 0.0)
