"""
Demand forecasting module using LightGBM.

Trains a gradient-boosted tree model to predict log1p-transformed sales,
then converts predictions back to the original scale for evaluation.
"""

import os
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths relative to the project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
def load_config(config_path: str = "config.yaml") -> dict:
    """Load YAML configuration from the project root."""
    config_file = PROJECT_ROOT / config_path
    with open(config_file, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Load train / val / test feature sets and the feature-column list.

    Returns
    -------
    train : pd.DataFrame
    val   : pd.DataFrame
    test  : pd.DataFrame
    feature_cols : list[str]
        Column names to use as model features.
    """
    train = pd.read_parquet(DATA_DIR / "train_features.parquet")
    val = pd.read_parquet(DATA_DIR / "val_features.parquet")
    test = pd.read_parquet(DATA_DIR / "test_features.parquet")

    feature_cols = pd.read_csv(DATA_DIR / "feature_columns.csv").squeeze("columns").tolist()

    return train, val, test, feature_cols


def prepare_xy(
    df: pd.DataFrame, feature_cols: list[str]
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract feature matrix X and target y (if present).

    Parameters
    ----------
    df           : Input DataFrame.
    feature_cols : Columns to use as features.

    Returns
    -------
    X : np.ndarray
    y : np.ndarray or None  (None if the target column is missing, e.g. test set).
    """
    X = df[feature_cols].values
    y = df["log1p_sales"].values if "log1p_sales" in df.columns else None
    return X, y


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute MAE, RMSE, SMAPE, and WAPE on the **original** sales scale.

    Parameters
    ----------
    y_true : np.ndarray  (non-negative, original scale)
    y_pred : np.ndarray  (non-negative, original scale)

    Returns
    -------
    dict with keys "mae", "rmse", "smape", "wape".
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    # Clip negative predictions that can arise from expm1 of a very negative log-pred.
    y_pred = np.clip(y_pred, 0.0, None)

    eps = 1e-8
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    smape = float(
        100.0 * np.mean(
            2.0 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + eps)
        )
    )
    wape = float(100.0 * np.sum(np.abs(y_true - y_pred)) / np.sum(y_true + eps))
    return {"mae": mae, "rmse": rmse, "smape": smape, "wape": wape}


def print_metrics(name: str, metrics: dict) -> None:
    """Pretty-print a metrics dictionary."""
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    for k, v in metrics.items():
        print(f"  {k.upper():>6s}: {v:.2f}")


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
def save_feature_importance(
    model: lgb.Booster, feature_cols: list[str], output_path: str | Path
) -> None:
    """Compute gain-based feature importance and save to CSV.

    Parameters
    ----------
    model        : Trained LightGBM Booster.
    feature_cols : Feature names matching the training columns.
    output_path  : Where to write the CSV.
    """
    importance_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": model.feature_importance(importance_type="gain"),
        }
    )
    importance_df = importance_df.sort_values("importance", ascending=False)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(output_path, index=False)
    print(f"\n[INFO] Feature importance saved to {output_path}")
    print(importance_df.head(20).to_string(index=False))


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the full demand-forecast pipeline: train, predict, evaluate, persist."""
    config = load_config()
    demand_cfg = config.get("demand_model", {})

    # ---- Load data ----------------------------------------------------------
    print("[INFO] Loading data ...")
    train_df, val_df, test_df, feature_cols = load_data()
    print(f"  Train : {train_df.shape[0]:,} rows, {len(feature_cols)} features")
    print(f"  Val   : {val_df.shape[0]:,} rows")
    print(f"  Test  : {test_df.shape[0]:,} rows")

    # ---- Prepare train / val / test arrays ----------------------------------
    X_train, y_train = prepare_xy(train_df, feature_cols)
    X_val, y_val = prepare_xy(val_df, feature_cols)
    X_test, _ = prepare_xy(test_df, feature_cols)

    # ---- LightGBM datasets with early-stopping callback ---------------------
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    # ---- Hyperparameters from config ----------------------------------------
    params = {
        "objective": demand_cfg.get("objective", "regression"),
        "metric": demand_cfg.get("metric", "rmse"),
        "boosting_type": demand_cfg.get("boosting_type", "gbdt"),
        "num_leaves": demand_cfg.get("num_leaves", 127),
        "learning_rate": demand_cfg.get("learning_rate", 0.05),
        "feature_fraction": demand_cfg.get("feature_fraction", 0.8),
        "bagging_fraction": demand_cfg.get("bagging_fraction", 0.8),
        "bagging_freq": demand_cfg.get("bagging_freq", 5),
        "min_data_in_leaf": demand_cfg.get("min_data_in_leaf", 50),
        "verbose": demand_cfg.get("verbose", -1),
        "seed": demand_cfg.get("seed", 42),
        "n_jobs": demand_cfg.get("n_jobs", -1),
    }
    num_boost_round = demand_cfg.get("num_boost_round", 5000)
    early_stopping_rounds = demand_cfg.get("early_stopping_rounds", 100)

    print("\n[INFO] Training LightGBM ...")
    callbacks = [
        lgb.early_stopping(stopping_rounds=early_stopping_rounds),
        lgb.log_evaluation(period=demand_cfg.get("log_evaluation_period", 100)),
    ]

    model = lgb.train(
        params,
        train_data,
        valid_sets=[val_data],
        valid_names=["validation"],
        num_boost_round=num_boost_round,
        callbacks=callbacks,
    )

    # ---- Feature importance -------------------------------------------------
    importance_path = DATA_DIR / "feature_importance.csv"
    save_feature_importance(model, feature_cols, importance_path)

    # ---- Predict on test (log1p scale) and convert back --------------------
    print("\n[INFO] Predicting on test set ...")
    pred_log = model.predict(X_test)
    pred_orig = np.expm1(pred_log)

    # ---- Save test predictions with actuals (if available) ------------------
    results = test_df[feature_cols].copy()
    results["pred_log1p"] = pred_log
    results["pred_sales"] = pred_orig
    if "log1p_sales" in test_df.columns:
        results["actual_log1p"] = test_df["log1p_sales"].values
        results["actual_sales"] = test_df["sales"].values if "sales" in test_df.columns else np.expm1(test_df["log1p_sales"].values)
    pred_path = DATA_DIR / "test_predictions.parquet"
    results.to_parquet(pred_path)
    print(f"[INFO] Test predictions saved to {pred_path}")

    # ---- Save model ---------------------------------------------------------
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "demand_model.pkl"
    joblib.dump(model, model_path)
    print(f"[INFO] Model saved to {model_path}")

    # ---- Metrics on validation set (log1p scale for reference) ---------------
    val_pred_log = model.predict(X_val)
    val_pred_orig = np.expm1(val_pred_log)
    val_actual_orig = np.expm1(y_val)

    val_metrics = compute_metrics(val_actual_orig, val_pred_orig)
    print_metrics("Validation Metrics (original scale)", val_metrics)

    # ---- Metrics on test set if actuals exist --------------------------------
    if "actual_sales" in results.columns:
        test_metrics = compute_metrics(
            results["actual_sales"].values, results["pred_sales"].values
        )
        print_metrics("Test Metrics (original scale)", test_metrics)

    print("\n[INFO] Demand forecasting pipeline completed.\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
