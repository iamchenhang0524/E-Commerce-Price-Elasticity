"""
Data loading, cleaning, and time-based splitting.

Loads synthetic sales data, handles missing values, clips outliers,
and splits into train/val/test sets using strictly temporal splits.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_raw_data(raw_dir: str = "data/raw") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load raw sales data and item metadata.

    Returns:
        sales_df: DataFrame with daily sales records
        metadata_df: DataFrame with item metadata
    """
    raw_path = Path(raw_dir)
    sales_df = pd.read_parquet(raw_path / "synthetic_sales.parquet")
    metadata_df = pd.read_parquet(raw_path / "item_metadata.parquet")

    sales_df["date"] = pd.to_datetime(sales_df["date"])
    sales_df = sales_df.sort_values(["item_id", "date"]).reset_index(drop=True)

    return sales_df, metadata_df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic data cleaning:
    - Ensure positive sales
    - Clip extreme price outliers
    - Fill any missing values
    """
    df = df.copy()

    # Ensure sales >= 0
    df["sales"] = df["sales"].clip(lower=0)

    # Clip extreme prices (within [0.1x, 10x] of base_price)
    df["price"] = np.clip(
        df["price"],
        df["base_price"] * 0.1,
        df["base_price"] * 10.0,
    )

    # Ensure cost is positive
    df["cost"] = df["cost"].clip(lower=0.01)

    # Fill any NaN (shouldn't exist, but defensive)
    for col in ["price", "sales", "cost", "base_price"]:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    return df


def time_split(
    df: pd.DataFrame,
    train_end: str = "2020-12-31",
    val_end: str = "2021-12-31",
    test_end: str = "2022-12-31",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Time-based train/val/test split.

    Args:
        df: Full dataset sorted by date
        train_end: End date for training set (inclusive)
        val_end: End date for validation set (inclusive)
        test_end: End date for test set (inclusive)

    Returns:
        train_df, val_df, test_df
    """
    train_end = pd.Timestamp(train_end)
    val_end = pd.Timestamp(val_end)
    test_end = pd.Timestamp(test_end)

    train_df = df[df["date"] <= train_end].copy()
    val_df = df[(df["date"] > train_end) & (df["date"] <= val_end)].copy()
    test_df = df[(df["date"] > val_end) & (df["date"] <= test_end)].copy()

    return train_df, val_df, test_df


def compute_summary_stats(df: pd.DataFrame) -> dict:
    """Compute summary statistics for reporting."""
    return {
        "n_items": df["item_id"].nunique(),
        "n_categories": df["cat_id"].nunique(),
        "n_departments": df["dept_id"].nunique(),
        "date_range": f"{df['date'].min().date()} to {df['date'].max().date()}",
        "total_records": len(df),
        "total_sales_units": int(df["sales"].sum()),
        "avg_daily_sales_per_item": round(df["sales"].mean(), 2),
        "avg_price": round(df["price"].mean(), 2),
        "promo_share": round(df["is_promo"].mean() * 100, 2),
    }


def main():
    """Load, clean, split data and save processed versions."""
    config = load_config()

    raw_dir = Path(config["data"]["raw_dir"])
    interim_dir = Path(config["data"]["interim_dir"])
    processed_dir = Path(config["data"]["processed_dir"])
    for d in [interim_dir, processed_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Load
    print("Loading raw data...")
    sales_df, metadata_df = load_raw_data(str(raw_dir))

    # Clean
    print("Cleaning data...")
    sales_df = clean_data(sales_df)

    # Summary
    stats = compute_summary_stats(sales_df)
    print("Data summary:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # Split
    print("\nSplitting data (time-based)...")
    train_df, val_df, test_df = time_split(
        sales_df,
        train_end=config["split"]["train_end"],
        val_end=config["split"]["val_end"],
        test_end=config["split"]["test_end"],
    )
    print(f"  Train: {len(train_df):,} records ({train_df['date'].min().date()} to {train_df['date'].max().date()})")
    print(f"  Val:   {len(val_df):,} records ({val_df['date'].min().date()} to {val_df['date'].max().date()})")
    print(f"  Test:  {len(test_df):,} records ({test_df['date'].min().date()} to {test_df['date'].max().date()})")

    # Save
    train_df.to_parquet(interim_dir / "train.parquet", index=False)
    val_df.to_parquet(interim_dir / "val.parquet", index=False)
    test_df.to_parquet(interim_dir / "test.parquet", index=False)
    metadata_df.to_parquet(processed_dir / "item_metadata.parquet", index=False)

    print("\nData loading and splitting complete!")


if __name__ == "__main__":
    main()
