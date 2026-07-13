import unittest
import numpy as np
import pandas as pd
from src.preprocessing.preprocessor import StatefulPreprocessor


class TestStatefulPreprocessor(unittest.TestCase):

    def setUp(self):
        # Generate raw-like dummy data
        dates = pd.date_range(start="2024-01-01", periods=100, freq="W")
        self.df = pd.DataFrame({
            "Sales_Date": dates,
            "Sales_Qty": np.random.poisson(lam=10, size=100).astype(float),
            "Average_Unit_Price": np.random.normal(loc=150, scale=10, size=100),
            "Sub_World_Area": ["AMER"] * 50 + ["APAC"] * 50,
            "Model_Family": ["3051L"] * 100,
        })
        
        # Inject missing values and outliers
        self.df.loc[0, "Sales_Qty"] = 10.0  # Exactly median, will not be clipped
        self.df.loc[10, "Average_Unit_Price"] = np.nan
        self.df.loc[20, "Sales_Qty"] = np.nan
        self.df.loc[30, "Sales_Qty"] = 500.0  # Outlier

        self.df_train = self.df.iloc[:80].copy()
        self.df_test = self.df.iloc[80:].copy()

    def test_fit_transform_prevents_leakage(self):
        preprocessor = StatefulPreprocessor(target_transformation="log1p")
        
        # Fit on training set only
        preprocessor.fit(self.df_train)
        self.assertTrue(preprocessor.is_fit)
        
        # Median imputation value for price should be computed from training set
        expected_median = self.df_train["Average_Unit_Price"].median()
        self.assertAlmostEqual(preprocessor.imputation_values["Average_Unit_Price"], expected_median)

        # Transform both
        df_train_proc = preprocessor.transform(self.df_train)
        df_test_proc = preprocessor.transform(self.df_test)

        # Assert no NaNs remain
        self.assertEqual(df_train_proc.isna().sum().sum(), 0)
        self.assertEqual(df_test_proc.isna().sum().sum(), 0)

        # Outlier winsorization on test set should be bounded by train set limits
        lower, upper = preprocessor.winsorization_bounds["Sales_Qty"]
        
        # Train outlier was at index 30. Check that it was clipped
        self.assertLessEqual(df_train_proc.loc[30, "Sales_Qty"], upper)
        
        # Check target transformation log1p was applied
        self.assertAlmostEqual(df_train_proc.loc[0, "Sales_Qty"], np.log1p(self.df_train.loc[0, "Sales_Qty"]))

        # Check inverse transform
        y_original = np.array([10.0, 20.0, 0.0])
        y_transformed = np.log1p(y_original)
        y_inverted = preprocessor.inverse_transform_target(y_transformed)
        np.testing.assert_allclose(y_original, y_inverted)


if __name__ == "__main__":
    unittest.main()
