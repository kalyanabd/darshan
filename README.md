# Multi-Horizon Demand Forecasting Pipeline

A production-grade, state-of-the-art multi-horizon demand forecasting system designed for intermittent supply chain forecasting. The pipeline trains segmented models across multiple horizons (e.g. 1 to 52 weeks ahead) utilizing XGBoost, LightGBM, CatBoost, and Hurdle models, enforcing strict chronological splits and look-ahead data leakage validations.

---

## 📂 Project Structure

The project has been refactored into a modular, production-ready package structure:

```
Enhanced/
├── configs/
│   └── pipeline_config.yaml    # Config-driven pipeline parameters
├── data/                       # Local directory for cached datasets
├── notebooks/
│   └── data_leakage.ipynb      # Notebook detailing data leakage scenarios
├── src/                        # Core codebase package
│   ├── preprocessing/          # Stateful, leakage-free data preprocessors
│   ├── feature_engineering/    # Feature generators & correlation selectors
│   ├── models/                 # Custom architectures (e.g. Hurdle Estimator)
│   ├── training/               # Multi-horizon trainer (Direct Forecasting)
│   ├── inference/              # Prediction/Forecasting inference drivers
│   ├── validation/             # Automated leakage checks & split validators
│   ├── evaluation/             # Supply chain metric calculator (wMAPE, MASE)
│   └── utils/                  # Connection managers & logger setups
├── models/                     # Checkpoints & serialized model pipelines
├── logs/                       # Runner logs directory
├── tests/                      # Automated unit tests
├── scripts/
│   └── check_databricks_connection.py  # Diagnostic checker
├── requirements.txt            # Package dependencies
├── README.md                   # System documentation
└── main.py                     # Pipeline orchestrator CLI entry point
```

---

## 🛠️ Getting Started

### 1. Prerequisites
Verify you have python 3.12+ installed.

### 2. Installation
Activate your virtual environment and install the required dependencies:
```bash
pip install -r requirements.txt
```

### 3. Connection Configuration
Configure your Databricks connection credentials inside the `.env` file at the project root:
```env
DATABRICKS_SERVER_HOST_NAME="your-databricks-host.cloud.databricks.com"
DATABRICKS_HTTP_PATH="/sql/1.0/warehouses/your-warehouse-id"
DATABRICKS_ACCESS_TOKEN="dapi-your-personal-access-token"
```

*Note: If the `.env` file is missing or contains placeholder characters, the connector will print a warning and automatically fall back to generating synthetic sales history locally to allow offline pipeline runs.*

### 4. Running the Pipeline
Run the training pipeline end-to-end:
```bash
python main.py
```

To run unit tests:
```bash
python -m unittest discover -s tests
```

---

## 🛡️ Data Leakage Audit & Remediation

This productionized version fixes several critical data leakages present in the experimental codebase:

### 1. Target Lag Look-Ahead Bias (Future Leakage)
* **The Issue**: Lags smaller than the forecast horizon (e.g. `target_lag_1` for a `52-week-ahead` forecast) were kept because of a naming mismatch in the feature selector (it matched `"Sales_Qty_lag_"` while the columns were named `"target_lag_"`). This allowed the model to predict $y_{t+H}$ using future target values $y_{t+H-1}$ that are unknown at prediction origin $t$.
* **The Fix**: Standardized lag patterns to `"target_lag_"` and `"target_roll_"`. The feature selector now drops any lags/rolling windows less than or equal to the forecast horizon $H$.

### 2. Preprocessing & Standardization Leakage
* **The Issue**: Box-Cox target transformations, MAD winsorization bounds, and missing value imputations were fit on the entire dataset *before* splitting, leaking test-set statistics to the training phase.
* **The Fix**: Re-architected preprocessing as a `StatefulPreprocessor` class. Statistics are fit on the training split only, and applied to train and test splits, mimicking a scikit-learn transformer.

### 3. Price Elasticity Label Leakage
* **The Issue**: Interaction features were computed as `Average_Unit_Price * Sales_Qty` at time $t$. At prediction time $T$, $Sales\_Qty_{T+H}$ is the target and is unknown, leaking the target label directly to predictors.
* **The Fix**: Re-mapped interaction features to compute price elasticity on valid lagged target demand (e.g. `Average_Unit_Price * target_lag_H`).

---

## ⚙️ Configuration File (`configs/pipeline_config.yaml`)

The pipeline runs completely driven by `pipeline_config.yaml`. Key configurations:
* `test_start_date`: The chronological split date separating training and test sets.
* `horizons`: List of target forecast horizons (direct forecasting).
* `tune_hyperparameters`: Toggles RandomizedSearchCV hyperparameter optimization.
* `target_n_features`: Informs the feature selector on how many top columns to preserve per horizon.

---

## 🔍 Checking Pipeline Results

Once the training pipeline finishes, you can verify and inspect the outputs in the following locations:

### 1. Forecast Forecasts & CSV Reports (`model_results/`)
This directory contains forecast predictions comparing actual target sales to predictions on the test set:
* **Segment Forecasts File**: `<Sub_World_Area>_forecasts.csv` (e.g., `AMER_forecasts.csv`).
* **Format**:
  * `Sales_Date`: Datetime timestamp.
  * `Actual_h<horizon>_<model_type>`: The actual demand sales quantity.
  * `Predicted_h<horizon>_<model_type>`: The model's forecast output.

### 2. Model Pipelines & Checkpoints (`models/v2_production/`)
This directory holds the serialized artifacts ready for inference:
* **Best Models**: `<Sub_World_Area>_h<horizon>_<model_type>.joblib` (contains the trained estimator, e.g. `AMER_h4_lightgbm.joblib`).
* **Stateful Preprocessor**: `preprocessor_pipeline.joblib` (contains the fitted imputers, winsorization limits, and Box-Cox constants).
* **Metadata report**: `best_model_metadata.json` (summarizes the best model selected per segment/horizon along with its wMAPE, RMSE, MAE, R², bias, and tracking signals).

### 3. Pipeline Logs (`logs/pipeline.log`)
Contains complete terminal run details, feature selection drops, and performance validation outputs.

