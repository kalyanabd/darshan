import os
import logging
import argparse
from pathlib import Path
from typing import Dict, Any

from src.utils.logging import setup_logger
from src.utils.connection import DatabricksConnector
from src.preprocessing.preprocessor import StatefulPreprocessor
from src.feature_engineering.engineer import FeatureEngineer
from src.feature_engineering.selector import FeatureSelector
from src.training.trainer import MultiHorizonDemandTrainer
from src.validation.leakage_detector import LeakageDetector


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML. If PyYAML is missing, fall back to a
    lightweight, dependency-free custom YAML parser.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        # Robust, dependency-free key-value YAML parser fallback
        config = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if ":" in line:
                    parts = line.split(":", 1)
                    key = parts[0].strip()
                    val = parts[1].strip()
                    
                    # Handle booleans
                    if val.lower() == "true":
                        val = True
                    elif val.lower() == "false":
                        val = False
                    # Handle lists (e.g. [1, 4, 8])
                    elif val.startswith("[") and val.endswith("]"):
                        items = [i.strip().strip('"').strip("'") for i in val[1:-1].split(",")]
                        val = [int(i) if i.isdigit() else i for i in items]
                    # Handle integers
                    elif val.isdigit():
                        val = int(val)
                    # Handle floats
                    elif val.replace(".", "", 1).isdigit() and "." in val:
                        val = float(val)
                    else:
                        val = val.strip('"').strip("'")
                    
                    config[key] = val
        return config


def main(config_path: str):
    # 1. Load config
    cfg = load_config(config_path)
    
    # 2. Setup logging
    log_file = cfg.get("pipeline_log", "logs/pipeline.log")
    verbose = cfg.get("verbose", True)
    logger = setup_logger(log_file=log_file, verbose=verbose)
    
    logger.info("=" * 80)
    logger.info("STARTING DEMAND FORECASTING PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Config loaded from: {config_path}")

    # 3. Load data
    connector = DatabricksConnector(cfg)
    df_raw = connector.load_data()

    # 4. Basic filtering & preprocessing (stateful & leak-free)
    preprocessor = StatefulPreprocessor(
        target_column="Sales_Qty",
        date_column="Sales_Date",
        target_transformation=cfg.get("target_transformation"),
    )
    
    df_raw = preprocessor.filter_zero_only_products(df_raw)
    df_filled, _, _ = preprocessor.fill_missing_weeks_per_group(df_raw)
    
    # Split into train/test dates BEFORE preprocessing fits parameters
    test_start = pd.to_datetime(cfg["test_start_date"])
    train_mask = pd.to_datetime(df_filled["Sales_Date"]) < test_start
    
    df_train_raw = df_filled[train_mask].copy()
    df_test_raw = df_filled[~train_mask].copy()

    logger.info(f"Split raw data into: Train ({len(df_train_raw)} rows) | Test ({len(df_test_raw)} rows).")

    # Fit preprocessor on training data only, and transform both splits
    preprocessor.fit(df_train_raw)
    df_train_processed = preprocessor.transform(df_train_raw)
    df_test_processed = preprocessor.transform(df_test_raw)

    # 5. Segment data (grouping by Sub_World_Area)
    # Fit preprocessor segmentation mapping
    segmented_train = {k: v for k, v in df_train_processed.groupby("Sub_World_Area")}
    segmented_test = {k: v for k, v in df_test_processed.groupby("Sub_World_Area")}

    logger.info(f"Segmented data into {len(segmented_train)} areas.")

    # 6. Feature Engineering, Selection, & Multi-Horizon direct training
    horizons = cfg.get("horizons", [1, 4])
    trainer = MultiHorizonDemandTrainer(horizons=horizons, config=cfg, random_seed=cfg.get("random_seed", 42), verbose=verbose)

    feature_selector = FeatureSelector(
        date_column="Sales_Date",
        target_column="Sales_Qty",
        segmentation_columns=["Sub_World_Area"],
        verbose=verbose,
    )

    leakage_detector = LeakageDetector(date_column="Sales_Date", target_column="Sales_Qty")

    # Storage for selected features and data subsets per horizon
    all_selected_train = {}
    all_selected_test = {}

    for horizon in horizons:
        logger.info(f"\nProcessing Horizon: {horizon} Weeks")
        logger.info("-" * 40)
        
        all_selected_train[horizon] = {}
        all_selected_test[horizon] = {}

        for segment_key in segmented_train.keys():
            if segment_key not in segmented_test:
                continue

            train_seg = segmented_train[segment_key]
            test_seg = segmented_test[segment_key]

            # A. Feature Engineering (lags and rolls are shifted by >= horizon to prevent look-ahead bias)
            engineer = FeatureEngineer(horizon=horizon)
            engineer.fit(train_seg)
            
            df_train_eng = engineer.transform(train_seg)
            df_test_eng = engineer.transform(test_seg)

            # B. Feature Selection (includes pruning and essential preservation)
            target_n = cfg.get("target_n_features", {}).get(horizon, 30)
            selection = feature_selector.select_features_for_horizon(
                df=df_train_eng,
                horizon=horizon,
                target_n_features=target_n,
                cv_folds=cfg.get("cv_folds", 3),
            )
            
            selected_features = selection["final"]
            
            # Align subsets
            df_train_selected = selection["dataframe"]
            df_test_selected = df_test_eng[["Sales_Date", "Sales_Qty", "Sub_World_Area"] + selected_features].copy()

            all_selected_train[horizon][segment_key] = df_train_selected
            all_selected_test[horizon][segment_key] = df_test_selected

            # C. Run Automated Leakage Diagnostics on engineered/selected sets
            leakage_summary = leakage_detector.run_all_checks(df_train_selected, df_test_selected, horizon)
            if leakage_summary["status"] == "FAIL":
                logger.error(f"  WARNING: Data Leakage checks failed for {segment_key} | Horizon {horizon}w!")

        # D. Train Models for this horizon
        trainer.train_single_horizon(
            segmented_data=all_selected_train[horizon],
            segmented_data_test=all_selected_test[horizon],
            horizon=horizon,
            target_column="Sales_Qty",
            cv_folds=cfg.get("cv_folds", 3),
            early_stopping_rounds=cfg.get("early_stopping_rounds", 50),
            tune_hyperparameters=cfg.get("tune_hyperparameters", False),
            n_bayes_iter=cfg.get("n_bayes_iter", 20),
        )

    # 7. Save outputs and best models
    model_dir = cfg.get("model_dir", "models")
    trainer.save_multi_horizon_models(base_path=model_dir, version="v2_production", data_pipeline=preprocessor)
    trainer.export_predictions(output_dir=cfg.get("model_results", "model_results"))

    logger.info("=" * 80)
    logger.info("PIPELINE TRAINING COMPLETE")
    logger.info("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Horizon Demand Forecasting Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/pipeline_config.yaml",
        help="Path to YAML configuration file",
    )
    args = parser.parse_args()
    main(args.config)
