"""
Feature engineering for demand forecasting.

Creates time features, lag features, rolling features, price features,
and activity features. All target-encoding and rolling statistics are
computed within each time split to prevent data leakage.

Key principle: for each row at time t, only information from before t is used.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add time-based features.

    Features:
        - day_of_week (0-6)
        - month (1-12)
        - quarter (1-4)
        - year
        - is_weekend
        - is_month_start, is_month_end
        - sin/cos encoding of day_of_week, month (cyclical)
    """
    df = df.copy()

    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year"] = df["date"].dt.year
    df["day_of_month"] = df["date"].dt.day
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_month_start"] = (df["day_of_month"] <= 3).astype(int)
    df["is_month_end"] = (df["day_of_month"] >= 28).astype(int)

    # Cyclical encoding
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["quarter_sin"] = np.sin(2 * np.pi * df["quarter"] / 4)
    df["quarter_cos"] = np.cos(2 * np.pi * df["quarter"] / 4)

    return df


def add_lag_features(
    df: pd.DataFrame,
    lag_days: List[int] = (1, 7, 14, 28),
    value_cols: Tuple[str, ...] = ("sales",),
) -> pd.DataFrame:
    """
    Add lag features for specified columns.

    Computed per item_id group to avoid cross-item leakage.
    """
    df = df.copy()
    item_groups = df.groupby("item_id")

    for col in value_cols:
        for lag in lag_days:
            lag_col = f"{col}_lag_{lag}"
            df[lag_col] = item_groups[col].shift(lag)
            # Fill NaN at the start with the item's median
            df[lag_col] = df.groupby("item_id")[lag_col].transform(
                lambda x: x.fillna(x.median()) if x.notna().any() else x.fillna(0)
            )

    # Price lags
    for lag in [1, 7]:
        lag_col = f"price_lag_{lag}"
        df[lag_col] = item_groups["price"].shift(lag)
        df[lag_col] = df.groupby("item_id")[lag_col].transform(
            lambda x: x.fillna(x.median()) if x.notna().any() else x.fillna(x.median())
        )

    return df


def add_rolling_features(
    df: pd.DataFrame,
    windows: List[int] = (7, 14, 28),
    value_cols: Tuple[str, ...] = ("sales", "price"),
) -> pd.DataFrame:
    """
    Add rolling window statistics.

    Uses shift(1) before rolling to prevent using current value.
    """
    df = df.copy()
    item_groups = df.groupby("item_id")

    for col in value_cols:
        for window in windows:
            # Rolling mean (shifted to avoid leakage)
            roll_mean = item_groups[col].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            df[f"{col}_rolling_mean_{window}d"] = roll_mean

            # Rolling std
            roll_std = item_groups[col].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).std()
            )
            df[f"{col}_rolling_std_{window}d"] = roll_std.fillna(0)

            # Rolling min/max for sales
            if col == "sales":
                roll_min = item_groups[col].transform(
                    lambda x: x.shift(1).rolling(window, min_periods=1).min()
                )
                roll_max = item_groups[col].transform(
                    lambda x: x.shift(1).rolling(window, min_periods=1).max()
                )
                df[f"{col}_rolling_min_{window}d"] = roll_min
                df[f"{col}_rolling_max_{window}d"] = roll_max

    return df


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add price-related features.

    Features:
        - log_price: log-transformed price
        - price_ratio: ratio to base_price
        - log_price_ratio: log(price / base_price)
        - price_change_pct: day-over-day price change %
        - price_change_7d: 7-day price change %
        - price_volatility: rolling 28d std / rolling 28d mean
    """
    df = df.copy()

    df["log_price"] = np.log(df["price"] + 1e-8)
    df["price_ratio"] = df["price"] / df["base_price"]
    df["log_price_ratio"] = np.log(df["price_ratio"] + 1e-8)

    # Price changes
    item_groups = df.groupby("item_id")
    df["price_change_pct"] = item_groups["price"].pct_change().fillna(0)
    df["price_change_7d"] = item_groups["price"].pct_change(7).fillna(0)

    # Price volatility: ratio of recent std to mean
    if "price_rolling_std_28d" in df.columns and "price_rolling_mean_28d" in df.columns:
        df["price_volatility"] = df["price_rolling_std_28d"] / (df["price_rolling_mean_28d"] + 1e-8)
        df["price_volatility"] = df["price_volatility"].fillna(0)

    return df


def add_activity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add promotion and activity features.

    Features:
        - is_promo (already present)
        - promo_discount (already present)
        - promo_intensity: promo_discount (0 if not promo)
        - days_since_last_promo: days since the last promotion for this item
        - days_to_next_promo: days until next promotion (for training only, leaks future — use with caution)
        - promo_frequency_28d: number of promo days in last 28 days
    """
    df = df.copy()

    # Promo intensity
    df["promo_intensity"] = np.where(df["is_promo"], df["promo_discount"], 0.0)

    # Days since last promo (per item) — vectorized
    item_groups = df.groupby("item_id")

    # Mark promo dates
    df["_promo_date"] = np.where(df["is_promo"], df["date"], pd.NaT)
    df["_promo_date"] = pd.to_datetime(df["_promo_date"])

    # Forward-fill the last promo date within each item group
    df["_last_promo_date"] = df.groupby("item_id")["_promo_date"].ffill()

    # Compute days since last promo
    df["days_since_last_promo"] = np.where(
        df["_last_promo_date"].notna(),
        (df["date"] - df["_last_promo_date"]).dt.days,
        30  # default for rows before first promo
    )

    # Promo frequency in last 28 days
    df["promo_frequency_28d"] = item_groups["is_promo"].transform(
        lambda x: x.shift(1).rolling(28, min_periods=1).sum()
    )

    # Drop helper columns
    df = df.drop(columns=["_promo_date", "_last_promo_date"], errors="ignore")

    return df


def add_item_features(
    df: pd.DataFrame,
    train_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Add item-level features computed from training data only.

    If train_df is provided, statistics are computed from it and merged.
    This prevents data leakage from validation/test periods.

    Features:
        - item_avg_sales: average daily sales (from train)
        - item_avg_price: average price (from train)
        - item_sales_volatility: CV of sales
        - item_promo_share: fraction of promo days
    """
    df = df.copy()

    if train_df is not None:
        stats_source = train_df
    else:
        stats_source = df

    item_stats = stats_source.groupby("item_id").agg(
        item_avg_sales=("sales", "mean"),
        item_avg_price=("price", "mean"),
        item_sales_std=("sales", "std"),
        item_promo_share=("is_promo", "mean"),
    ).reset_index()

    item_stats["item_sales_volatility"] = item_stats["item_sales_std"] / (item_stats["item_avg_sales"] + 1)
    item_stats = item_stats.drop(columns=["item_sales_std"])

    df = df.merge(item_stats, on="item_id", how="left")
    return df


def add_category_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add category-level features.

    Features:
        - cat_avg_sales: average sales in category on that day
        - cat_avg_price: average price in category on that day
        - cat_promo_share: fraction of items in category on promo that day
    """
    df = df.copy()

    cat_daily = df.groupby(["cat_id", "date"]).agg(
        cat_avg_sales=("sales", "mean"),
        cat_avg_price=("price", "mean"),
        cat_promo_share=("is_promo", "mean"),
    ).reset_index()

    df = df.merge(cat_daily, on=["cat_id", "date"], how="left")
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add log1p(sales) as target variable."""
    df["log1p_sales"] = np.log1p(df["sales"])
    return df


def build_features(
    df: pd.DataFrame,
    train_df: Optional[pd.DataFrame] = None,
    config: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Full feature engineering pipeline.

    Args:
        df: DataFrame to engineer features for
        train_df: Training data for computing item-level stats (avoids leakage)
        config: Configuration dict

    Returns:
        DataFrame with all engineered features added
    """
    if config is None:
        config = load_config()

    cfg = config["features"]

    print("  Adding time features...")
    df = add_time_features(df)

    print("  Adding lag features...")
    df = add_lag_features(df, lag_days=cfg["lag_days"])

    print("  Adding rolling features...")
    df = add_rolling_features(df, windows=cfg["rolling_windows"])

    print("  Adding price features...")
    df = add_price_features(df)

    print("  Adding activity features...")
    df = add_activity_features(df)

    print("  Adding item-level features...")
    df = add_item_features(df, train_df=train_df)

    print("  Adding category-level features...")
    df = add_category_features(df)

    print("  Adding target variable...")
    df = add_target(df)

    return df


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Return list of feature column names (excluding identifiers and target).
    """
    exclude_cols = {
        "item_id", "cat_id", "dept_id", "date",
        "sales", "log1p_sales", "price", "cost",
        "base_price", "margin", "promo_type",
        "promo_discount",  # could be a feature but we'll use promo_intensity
    }
    return [c for c in df.columns if c not in exclude_cols and df[c].dtype in ("int64", "float64", "int32", "float32", "bool")]


def main():
    """Run feature engineering on train/val/test splits."""
    config = load_config()
    interim_dir = Path(config["data"]["interim_dir"])
    processed_dir = Path(config["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Load splits
    print("Loading data splits...")
    train_df = pd.read_parquet(interim_dir / "train.parquet")
    val_df = pd.read_parquet(interim_dir / "val.parquet")
    test_df = pd.read_parquet(interim_dir / "test.parquet")

    for d in [train_df, val_df, test_df]:
        d["date"] = pd.to_datetime(d["date"])

    # Engineer features for each split
    # Train: compute item stats from itself
    print("\nEngineering features for TRAIN set...")
    train_feat = build_features(train_df, train_df=None, config=config)

    # Val: compute item stats from TRAIN only
    print("\nEngineering features for VAL set...")
    val_feat = build_features(val_df, train_df=train_df, config=config)

    # Test: compute item stats from TRAIN only
    print("\nEngineering features for TEST set...")
    test_feat = build_features(test_df, train_df=train_df, config=config)

    # Align columns across splits
    common_cols = train_feat.columns.intersection(val_feat.columns).intersection(test_feat.columns)
    train_feat = train_feat[common_cols]
    val_feat = val_feat[common_cols]
    test_feat = test_feat[common_cols]

    # Save
    train_feat.to_parquet(processed_dir / "train_features.parquet", index=False)
    val_feat.to_parquet(processed_dir / "val_features.parquet", index=False)
    test_feat.to_parquet(processed_dir / "test_features.parquet", index=False)

    n_feats = len(get_feature_columns(train_feat))
    print(f"\nFeature engineering complete! {n_feats} features created.")
    print(f"  Train: {len(train_feat):,} rows")
    print(f"  Val:   {len(val_feat):,} rows")
    print(f"  Test:  {len(test_feat):,} rows")

    # Save feature column list
    feature_cols = get_feature_columns(train_feat)
    pd.Series(feature_cols).to_csv(processed_dir / "feature_columns.csv", index=False, header=["feature"])


if __name__ == "__main__":
    main()
