import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional

logger = logging.getLogger("pipeline.feature_engineering")


class FeatureEngineer:
    """
    Stateful and leak-free feature engineering for multi-horizon direct demand forecasting.
    Guarantees no look-ahead bias by enforcing that all target-derived features at time t
    are based on target values lagged by at least the forecast horizon H.
    """

    def __init__(
        self,
        horizon: int,
        target_column: str = "Sales_Qty",
        date_column: str = "Sales_Date",
        groupby_columns: List[str] = None,
    ):
        self.horizon = horizon
        self.target_column = target_column
        self.date_column = date_column
        self.groupby_columns = groupby_columns or ["Sub_World_Area", "Model_Family"]

        # External features
        self.external_features = [
            "ARCA_OIL_And_GAS_Index",
            "Dow_Jones_Index",
            "WTI_Stock_Value",
            "Fidelity_Chemical_Index",
            "Total_Rig_Count",
        ]

        # Define horizon-specific configs for valid lags and windows (must be >= horizon)
        self.lags = [self.horizon, self.horizon + 1, self.horizon + 4, self.horizon + 8, self.horizon + 12]
        self.windows = [max(4, self.horizon), max(12, self.horizon), max(26, self.horizon)]
        
        # State fit on training data
        self.is_fit = False
        self.external_trends: Dict[str, np.ndarray] = {}
        self.high_demand_thresholds: Dict[str, float] = {}

    def fit(self, df_train: pd.DataFrame) -> "FeatureEngineer":
        """
        Fit feature engineering parameters on the training set to prevent leakage.
        For example, fit linear trends for external index detrending.
        """
        logger.info(f"Fitting FeatureEngineer for horizon {self.horizon}w...")
        df = df_train.copy().sort_values(self.date_column)

        # 1. Fit linear trend lines for external features
        for col in self.external_features:
            if col not in df.columns:
                continue
            s = df[col].copy()
            # Find valid indices
            valid_mask = ~s.isna()
            if valid_mask.sum() > 10:
                idx = np.arange(len(s))
                # Fit 1st degree polynomial (slope, intercept)
                trend_coefs = np.polyfit(idx[valid_mask], s[valid_mask], 1)
                self.external_trends[col] = trend_coefs
                logger.info(f"  External trend fit for '{col}': slope={trend_coefs[0]:.4f}, intercept={trend_coefs[1]:.4f}")

        # 2. Fit 95th percentile threshold for MRO vs Project classification
        if "Sub_World_Area" in df.columns:
            for area, area_df in df.groupby("Sub_World_Area"):
                q95 = area_df[self.target_column].quantile(0.95)
                self.high_demand_thresholds[str(area)] = q95
                logger.info(f"  High-demand threshold (95th) for '{area}' fit: {q95:.2f}")
        else:
            self.high_demand_thresholds["global"] = df[self.target_column].quantile(0.95)

        self.is_fit = True
        return self

    def _create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create calendar-based and cyclic features."""
        df = df.copy()
        if self.date_column not in df.columns:
            return df

        dates = pd.to_datetime(df[self.date_column])
        df["year"] = dates.dt.year
        df["quarter"] = dates.dt.quarter
        df["month"] = dates.dt.month
        df["week"] = dates.dt.isocalendar().week.astype(int)
        df["dayofweek"] = dates.dt.dayofweek
        df["dayofyear"] = dates.dt.dayofyear

        # Cyclic encodings for seasonal elements
        df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12.0)
        df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12.0)
        df["sin_week"] = np.sin(2 * np.pi * df["week"] / 52.18)
        df["cos_week"] = np.cos(2 * np.pi * df["week"] / 52.18)

        # Fourier seasonal factors (yearly patterns)
        t = 2 * np.pi * df["dayofyear"].values / 365.25
        for order in range(1, 3):
            df[f"sin_doy_{order}"] = np.sin(order * t)
            df[f"cos_doy_{order}"] = np.cos(order * t)

        return df

    def _create_target_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create target lags, rolling windows, and growth rates.
        All calculations are based on the target column shifted by 'horizon'
        to guarantee no leak of future targets.
        """
        df = df.copy()
        
        # Shift target by horizon first
        shifted_target_col = f"target_shifted_{self.horizon}"
        df[shifted_target_col] = df.groupby(self.groupby_columns)[self.target_column].shift(self.horizon)

        # 1. Create target lags
        # Since shifted_target is already lagged by self.horizon, a lag of 'k' on it
        # corresponds to a total lag of self.horizon + k.
        for lag_idx, lag in enumerate(self.lags):
            col_name = f"target_lag_{lag}"
            # Total shift should be exactly 'lag'
            df[col_name] = df.groupby(self.groupby_columns)[self.target_column].shift(lag)

        # 2. Create rolling statistics
        # We compute rolling statistics on shifted_target_col (which represents data up to t - horizon)
        for window in self.windows:
            gp = df.groupby(self.groupby_columns)[shifted_target_col]
            df[f"target_roll_{window}w_mean"] = gp.transform(lambda x: x.rolling(window=window, min_periods=1).mean())
            df[f"target_roll_{window}w_std"] = gp.transform(lambda x: x.rolling(window=window, min_periods=1).std())
            df[f"target_roll_{window}w_min"] = gp.transform(lambda x: x.rolling(window=window, min_periods=1).min())
            df[f"target_roll_{window}w_max"] = gp.transform(lambda x: x.rolling(window=window, min_periods=1).max())
            df[f"target_roll_{window}w_median"] = gp.transform(lambda x: x.rolling(window=window, min_periods=1).median())

        # 3. Growth rate features (pct change over window on shifted target)
        for window in [4, 12]:
            col_name = f"target_growth_{window}w"
            # Shifted target pct change over window
            df[col_name] = df.groupby(self.groupby_columns)[shifted_target_col].pct_change(window)
            # Clip extreme growth rates
            df[col_name] = df[col_name].clip(lower=-1.0, upper=10.0).fillna(0.0)

        # 4. Intermittent demand features
        # Non-zero rate: percent of non-zero sales in the past window
        df["demand_nonzero_rate"] = df.groupby(self.groupby_columns)[shifted_target_col].transform(
            lambda x: (x != 0).rolling(window=52, min_periods=1).mean()
        )
        
        # Zero run-length indicator
        df["weeks_since_nonzero"] = df.groupby(self.groupby_columns)[shifted_target_col].transform(
            lambda x: (x == 0).rolling(window=52, min_periods=1).sum()
        )

        # Drop the intermediate shifted target column to clean up
        df = df.drop(columns=[shifted_target_col])
        return df

    def _create_external_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detrend external indices (detrending coefficients fit on train only)
        and create valid lags.
        """
        df = df.copy()

        for col in self.external_features:
            if col not in df.columns:
                continue

            # Detrend external features (if trend fit coefficients exist)
            if col in self.external_trends:
                trend_coefs = self.external_trends[col]
                idx = np.arange(len(df))
                trend = np.polyval(trend_coefs, idx)
                df[f"{col}_detrended"] = df[col] - trend
            else:
                df[f"{col}_detrended"] = df[col]

            # Create lags for external features (must be >= horizon)
            for lag in [self.horizon, self.horizon + 4]:
                col_name = f"{col}_lag_{lag}"
                df[col_name] = df.groupby(self.groupby_columns)[col].shift(lag)

        return df

    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create price and activity interactions using valid lagged target features."""
        df = df.copy()

        # Capex activity indicator: rig count × oil price
        if "Total_Rig_Count" in df.columns and "WTI_Stock_Value" in df.columns:
            df["rig_x_wti"] = df["Total_Rig_Count"] * df["WTI_Stock_Value"]
            df["rig_wti_ratio"] = df["Total_Rig_Count"] / (df["WTI_Stock_Value"] + 1.0)

        # Market sentiment index activity
        if "Dow_Jones_Index" in df.columns and "Total_Rig_Count" in df.columns:
            df["market_activity"] = df["Dow_Jones_Index"] * df["Total_Rig_Count"]

        # Leak-free Price elasticity: Price × (lagged target demand)
        # Use target_lag_H (first lag in self.lags which equals self.horizon)
        target_lag_col = f"target_lag_{self.horizon}"
        if "Average_Unit_Price" in df.columns and target_lag_col in df.columns:
            df["price_x_demand"] = df["Average_Unit_Price"] * df[target_lag_col]
            df["price_demand_ratio"] = df["Average_Unit_Price"] / (df[target_lag_col] + 1.0)

        # MRO vs Project classification based on fit thresholds applied to lagged sales
        if target_lag_col in df.columns:
            df["is_high_demand"] = 0
            if "Sub_World_Area" in df.columns:
                for area, threshold in self.high_demand_thresholds.items():
                    area_mask = df["Sub_World_Area"] == area
                    if area_mask.any():
                        df.loc[area_mask, "is_high_demand"] = (df.loc[area_mask, target_lag_col] > threshold).astype(int)
            else:
                threshold = self.high_demand_thresholds.get("global", 100.0)
                df["is_high_demand"] = (df[target_lag_col] > threshold).astype(int)

        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate engineered features for the dataset.
        """
        if not self.is_fit:
            raise ValueError("FeatureEngineer must be fit before calling transform.")

        df = df.copy().sort_values(self.groupby_columns + [self.date_column])

        # Step 1: Calendar features
        df = self._create_time_features(df)

        # Step 2: Target-derived features (strictly lagged >= horizon)
        df = self._create_target_derived_features(df)

        # Step 3: External features and external lags
        df = self._create_external_features(df)

        # Step 4: Interaction features
        df = self._create_interaction_features(df)

        # Fill any NaNs created by lagging (using zeros or medians)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            df[col] = df[col].fillna(0.0)

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit on and transform a dataset simultaneously.
        """
        return self.fit(df).transform(df)
