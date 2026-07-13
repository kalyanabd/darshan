import unittest
import numpy as np
import pandas as pd
from src.feature_engineering.engineer import FeatureEngineer


class TestFeatureEngineer(unittest.TestCase):

    def setUp(self):
        dates = pd.date_range(start="2024-01-01", periods=100, freq="W")
        self.df = pd.DataFrame({
            "Sales_Date": dates,
            "Sales_Qty": np.random.poisson(lam=5, size=100).astype(float),
            "Average_Unit_Price": np.random.normal(loc=150, scale=10, size=100),
            "Sub_World_Area": ["AMER"] * 100,
            "Model_Family": ["3051L"] * 100,
            "ARCA_OIL_And_GAS_Index": np.random.normal(loc=1500, scale=50, size=100),
            "Dow_Jones_Index": np.random.normal(loc=34000, scale=500, size=100),
            "WTI_Stock_Value": np.random.normal(loc=75, scale=5, size=100),
            "Fidelity_Chemical_Index": np.random.normal(loc=12, scale=1, size=100),
            "Total_Rig_Count": np.random.normal(loc=700, scale=20, size=100),
        })
        
        self.df_train = self.df.iloc[:80].copy()
        self.df_test = self.df.iloc[80:].copy()

    def test_horizon_feature_generation(self):
        horizon = 4
        engineer = FeatureEngineer(horizon=horizon)
        engineer.fit(self.df_train)
        
        # Transform both
        df_train_eng = engineer.transform(self.df_train)
        df_test_eng = engineer.transform(self.df_test)
        
        # Verify columns exist
        self.assertIn("target_lag_4", df_train_eng.columns)
        self.assertIn("target_lag_5", df_train_eng.columns)
        self.assertNotIn("target_lag_1", df_train_eng.columns)
        self.assertNotIn("target_lag_2", df_train_eng.columns)
        self.assertNotIn("target_lag_3", df_train_eng.columns)

        # Verify rolling features exist
        self.assertIn("target_roll_4w_mean", df_train_eng.columns)
        self.assertIn("target_roll_12w_mean", df_train_eng.columns)

        # Confirm all lags are >= horizon
        lag_cols = [c for c in df_train_eng.columns if "target_lag_" in c]
        for col in lag_cols:
            lag_num = int(col.split("target_lag_")[1])
            self.assertGreaterEqual(lag_num, horizon)

        # Confirm external lags are >= horizon
        ext_lag_cols = [c for c in df_train_eng.columns if "WTI_Stock_Value_lag_" in c]
        for col in ext_lag_cols:
            lag_num = int(col.split("WTI_Stock_Value_lag_")[1])
            self.assertGreaterEqual(lag_num, horizon)


if __name__ == "__main__":
    unittest.main()
