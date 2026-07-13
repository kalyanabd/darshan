import unittest
import pandas as pd
from src.validation.leakage_detector import LeakageDetector


class TestLeakageDetector(unittest.TestCase):

    def setUp(self):
        self.detector = LeakageDetector(date_column="Sales_Date", target_column="Sales_Qty")

    def test_detects_target_leakage(self):
        # Feature matrix containing target
        X = pd.DataFrame({
            "Sales_Qty": [1, 2, 3],
            "Average_Unit_Price": [100, 101, 102],
        })
        issues = self.detector.check_target_leakage(X)
        self.assertTrue(any("Sales_Qty" in issue for issue in issues))

    def test_detects_temporal_leakage(self):
        # Overlapping train/test sets
        df_train = pd.DataFrame({"Sales_Date": ["2024-01-01", "2024-01-15"]})
        df_test = pd.DataFrame({"Sales_Date": ["2024-01-10", "2024-01-20"]})
        issues = self.detector.check_temporal_leakage(df_train, df_test)
        self.assertTrue(len(issues) > 0)

    def test_detects_lookahead_lags(self):
        # Feature matrix with invalid lag size for horizon 4
        X = pd.DataFrame({
            "target_lag_2": [10, 11, 12],
            "target_lag_5": [8, 9, 10],
        })
        issues = self.detector.check_lookahead_lags(X, horizon=4)
        self.assertTrue(any("target_lag_2" in issue for issue in issues))
        self.assertFalse(any("target_lag_5" in issue for issue in issues))


if __name__ == "__main__":
    unittest.main()
