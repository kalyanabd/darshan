import os
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any

logger = logging.getLogger("pipeline.utils.connection")


class DatabricksConnector:
    """
    Manages Databricks SQL connectivity and offers a robust, local synthetic
    mock data generator fallback to run the pipeline offline.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.server_hostname = os.environ.get("DATABRICKS_SERVER_HOST_NAME") or os.environ.get("DATABRICKS_SERVER_HOSTNAME")
        self.http_path = os.environ.get("DATABRICKS_HTTP_PATH")
        self.access_token = os.environ.get("DATABRICKS_ACCESS_TOKEN")

    def _generate_mock_data(self) -> pd.DataFrame:
        """
        Generate high-quality synthetic sales history with intermittent demand,
        seasonality, prices, and external oil & gas market indicators.
        """
        logger.warning("Databricks credentials not configured or connection failed. Generating local synthetic demand data...")
        
        # Setup reproducibility
        np.random.seed(self.config.get("random_seed", 42))

        # Dates: weekly from 2021-02-07 to 2025-12-28
        dates = pd.date_range(start="2021-02-07", end="2025-12-28", freq="W")
        n_weeks = len(dates)

        regions = ["AMER", "APAC", "EMEA", "LATAM", "MEA", "INDIA", "CHINA"]
        family = self.config.get("model_family_group", "3051L")

        rows = []
        for region in regions:
            # Setup distinct demand parameters per region to simulate real-world diversity
            if region == "AMER":
                zero_prob = 0.1  # Continuous demand
                base_qty = 15.0
            elif region == "APAC":
                zero_prob = 0.35  # Intermittent
                base_qty = 8.0
            elif region == "EMEA":
                zero_prob = 0.2  # Semi-continuous
                base_qty = 12.0
            else:
                zero_prob = 0.6  # Highly sparse/intermittent
                base_qty = 3.0

            # Generate weekly indices and values
            for i, date in enumerate(dates):
                # Seasonality factor (sine wave)
                seasonality = 1.0 + 0.25 * np.sin(2 * np.pi * date.dayofyear / 365.25)
                
                # Check for zero sales
                is_zero = np.random.rand() < zero_prob
                sales_qty = 0.0 if is_zero else max(1.0, np.round(np.random.poisson(base_qty * seasonality)))

                # Macroeconomics values with small random walk trends
                wti = 75.0 + 5.0 * np.sin(i / 20.0) + np.random.normal(0, 1.0)
                rigs = 700.0 + 50.0 * np.cos(i / 15.0) + np.random.normal(0, 5.0)
                arca = 1500.0 + 100.0 * np.sin(i / 25.0) + np.random.normal(0, 10.0)
                dow = 34000.0 + 1000.0 * (i / 10.0) + np.random.normal(0, 200.0)
                chemical = 12.0 + 0.5 * np.sin(i / 12.0) + np.random.normal(0, 0.2)
                price = 150.0 + np.random.normal(0, 10.0)

                rows.append({
                    "Sub_World_Area": region,
                    "Model_Family": family,
                    "Sales_Date": date,
                    "Sales_Qty": sales_qty,
                    "Average_Unit_Price": price,
                    "Fiscal_Month": date.month,
                    "Fiscal_Quarter": (date.month - 1) // 3 + 1,
                    "Fiscal_Year": date.year,
                    "WTI_Stock_Value": wti,
                    "Total_Rig_Count": rigs,
                    "ARCA_OIL_And_GAS_Index": arca,
                    "Dow_Jones_Index": dow,
                    "Fidelity_Chemical_Index": chemical,
                })

        df_mock = pd.DataFrame(rows)
        logger.info(f"Generated synthetic dataset: {df_mock.shape[0]} rows x {df_mock.shape[1]} columns.")
        return df_mock

    def load_data(self) -> pd.DataFrame:
        """
        Loads data from Azure Databricks. Fallback to local mock data generator if credentials
        are missing or query fails.
        """
        credentials_present = all([self.server_hostname, self.http_path, self.access_token])
        is_dummy = self.server_hostname == "........" or self.http_path == "......"

        if not credentials_present or is_dummy:
            return self._generate_mock_data()

        logger.info("Connecting to Azure Databricks digital_operations.planning.vw_sales_forecast_training_data table...")
        
        try:
            from databricks import sql
        except ImportError:
            logger.error("databricks-sql-connector is not installed in the environment. Falling back to synthetic mock data.")
            return self._generate_mock_data()

        query = f"""
            select
                Sub_World_Area,
                Model_Family,
                Sales_Date,
                Sales_Qty,
                Average_Unit_Price,
                Fiscal_Month,
                Fiscal_Quarter,
                Fiscal_Year,
                WTI_Stock_Value,
                Total_Rig_Count,
                ARCA_OIL_And_GAS_Index,
                Dow_Jones_Index,
                Fidelity_Chemical_Index
            from digital_operations.planning.vw_sales_forecast_training_data
            where Model_Family = '{self.config["model_family_group"]}'
            and Sales_Date > '2021-02-01'
            and Sales_Date < '2025-12-31'
        """

        try:
            with sql.connect(
                server_hostname=self.server_hostname,
                http_path=self.http_path,
                access_token=self.access_token,
            ) as conn:
                df_raw = pd.read_sql(query, conn)
                logger.info(f"Loaded {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns from Databricks.")
                return df_raw
        except Exception as e:
            logger.error(f"Databricks query failed with exception: {e}. Falling back to synthetic mock data.")
            return self._generate_mock_data()
