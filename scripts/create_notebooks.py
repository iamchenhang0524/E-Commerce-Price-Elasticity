#!/usr/bin/env python3
"""
Generate all 5 Jupyter notebooks for the E-Commerce Price Elasticity
& Subsidy ROI Optimization project.

Usage:
    python scripts/create_notebooks.py

Output:
    notebooks/01_eda.ipynb
    notebooks/02_feature_engineering.ipynb
    notebooks/03_demand_forecasting.ipynb
    notebooks/04_price_elasticity_dml.ipynb
    notebooks/05_subsidy_optimization.ipynb
"""

import os
import sys
from pathlib import Path

import nbformat as nbf

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def nb() -> nbf.NotebookNode:
    """Return a fresh notebook with standard metadata (kernelspec, etc.)."""
    nb_node = nbf.v4.new_notebook()
    nb_node.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
    }
    return nb_node


def md(source: str) -> nbf.NotebookNode:
    """Create a markdown cell."""
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str) -> nbf.NotebookNode:
    """Create a code cell."""
    return nbf.v4.new_code_cell(source.strip())


# ============================================================================
# Notebook 1: Exploratory Data Analysis
# ============================================================================

def build_01_eda() -> nbf.NotebookNode:
    n = nb()

    n.cells = [
        md("""
# Exploratory Data Analysis — E-Commerce Sales Data

This notebook loads the synthetic e-commerce data and explores:
- Data shape and data types
- Summary statistics
- Sales and price distributions
- Daily total sales trends
- Promotional activity patterns
- Category-level comparisons
"""),

        md("## 1. Imports and Project Setup"),
        code("""\
import sys
from pathlib import Path

# Project root
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Plot style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("viridis")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["figure.figsize"] = (12, 5)
"""),

        md("## 2. Load Raw Data"),
        code("""\
from src.data.load_data import load_raw_data, compute_summary_stats

sales_df, metadata_df = load_raw_data(str(PROJECT_ROOT / "data" / "raw"))

print(f"Sales data shape: {sales_df.shape}")
print(f"Metadata shape:  {metadata_df.shape}")
"""),

        md("## 3. Preview the Data"),
        code("""\
print("--- Sales DataFrame (first 5 rows) ---")
display(sales_df.head())

print("\\n--- Metadata DataFrame (first 5 rows) ---")
display(metadata_df.head())
"""),

        md("## 4. Data Types and Column Info"),
        code("""\
print("--- Sales DataFrame dtypes ---")
print(sales_df.dtypes)
print(f"\\nColumns: {list(sales_df.columns)}")
print(f"\\nDate range: {sales_df['date'].min().date()} to {sales_df['date'].max().date()}")
print(f"Unique items:  {sales_df['item_id'].nunique()}")
print(f"Unique categories: {sales_df['cat_id'].nunique()}")
print(f"Unique departments: {sales_df['dept_id'].nunique()}")
"""),

        md("## 5. Summary Statistics"),
        code("""\
# Summary stats for numeric columns
display(sales_df.describe().T)

# Project summary
stats = compute_summary_stats(sales_df)
print("\\nProject Summary:")
for k, v in stats.items():
    print(f"  {k}: {v}")
"""),

        md("## 6. Sales Distribution"),
        code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Sales distribution (raw)
ax = axes[0]
ax.hist(sales_df["sales"], bins=100, color="steelblue", edgecolor="white", alpha=0.8)
ax.set_xlabel("Daily Sales (units)")
ax.set_ylabel("Frequency")
ax.set_title("Distribution of Daily Sales per Item")
ax.axvline(sales_df["sales"].mean(), color="red", linestyle="--", label=f"Mean: {sales_df['sales'].mean():.1f}")
ax.axvline(sales_df["sales"].median(), color="orange", linestyle="--", label=f"Median: {sales_df['sales'].median():.1f}")
ax.legend()

# Log-scaled sales
ax = axes[1]
log_sales = np.log1p(sales_df["sales"])
ax.hist(log_sales, bins=80, color="darkorange", edgecolor="white", alpha=0.8)
ax.set_xlabel("log1p(Daily Sales)")
ax.set_ylabel("Frequency")
ax.set_title("Distribution of log1p(Daily Sales)")
ax.axvline(log_sales.mean(), color="red", linestyle="--", label=f"Mean: {log_sales.mean():.2f}")
ax.legend()

fig.tight_layout()
plt.show()
"""),

        md("## 7. Price Distribution"),
        code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Price distribution
ax = axes[0]
ax.hist(sales_df["price"], bins=80, color="seagreen", edgecolor="white", alpha=0.8)
ax.set_xlabel("Price ($)")
ax.set_ylabel("Frequency")
ax.set_title("Distribution of Item Prices")
ax.axvline(sales_df["price"].mean(), color="red", linestyle="--", label=f"Mean: ${sales_df['price'].mean():.2f}")
ax.axvline(sales_df["price"].median(), color="orange", linestyle="--", label=f"Median: ${sales_df['price'].median():.2f}")
ax.legend()

# Price vs Base Price
ax = axes[1]
sample_items = sales_df["item_id"].unique()[:10]
for item in sample_items:
    item_df = sales_df[sales_df["item_id"] == item]
    ax.plot(item_df["date"], item_df["price"], alpha=0.5, linewidth=0.6, label=item)
    ax.axhline(item_df["base_price"].iloc[0], color="gray", linestyle=":", alpha=0.5)
ax.set_xlabel("Date")
ax.set_ylabel("Price ($)")
ax.set_title("Price Variation for 10 Sample Items (dashed = base_price)")
ax.legend(fontsize=7, loc="upper right")

fig.tight_layout()
plt.show()
"""),

        md("## 8. Daily Total Sales Trend"),
        code("""\
# Aggregate total daily sales
daily_sales = sales_df.groupby("date").agg(
    total_sales=("sales", "sum"),
    total_gmv=("price", lambda x: (x * sales_df.loc[x.index, "sales"]).sum()),
    n_items=("item_id", "nunique"),
    avg_price=("price", "mean"),
).reset_index()

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

ax = axes[0]
ax.plot(daily_sales["date"], daily_sales["total_sales"], color="steelblue", linewidth=0.8)
ax.set_ylabel("Total Daily Sales (units)")
ax.set_title("Total Daily Sales Over Time")

# 30-day rolling mean
ax.plot(daily_sales["date"], daily_sales["total_sales"].rolling(30).mean(),
        color="red", linewidth=2, label="30-day MA")
ax.legend()

ax = axes[1]
ax.plot(daily_sales["date"], daily_sales["avg_price"], color="darkorange", linewidth=0.8)
ax.set_ylabel("Average Price ($)")
ax.set_xlabel("Date")
ax.set_title("Average Daily Price Over Time")
ax.plot(daily_sales["date"], daily_sales["avg_price"].rolling(30).mean(),
        color="red", linewidth=2, label="30-day MA")
ax.legend()

fig.tight_layout()
plt.show()
"""),

        md("## 9. Promotional Activity Analysis"),
        code("""\
# Overall promo share
promo_share = sales_df["is_promo"].mean() * 100
print(f"Overall promo share: {promo_share:.2f}%")

# Promo by type
promo_stats = sales_df.groupby("promo_type").agg(
    count=("is_promo", "sum"),
    avg_discount=("promo_discount", "mean"),
    avg_sales_lift=("sales", "mean"),
).reset_index()
promo_stats["pct_of_total"] = promo_stats["count"] / len(sales_df) * 100
display(promo_stats)

# Daily promo intensity
daily_promo = sales_df.groupby("date").agg(
    promo_share=("is_promo", "mean"),
    avg_discount=("promo_discount", "mean"),
).reset_index()

fig, ax = plt.subplots(figsize=(14, 4))
ax.fill_between(daily_promo["date"], daily_promo["promo_share"] * 100, alpha=0.4, color="tomato")
ax.plot(daily_promo["date"], daily_promo["promo_share"] * 100, color="tomato", linewidth=1)
ax.set_ylabel("Share of Items on Promo (%)")
ax.set_xlabel("Date")
ax.set_title("Daily Promotional Activity: Share of Items on Promotion")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
fig.tight_layout()
plt.show()
"""),

        md("## 10. Category-Level Sales Comparison"),
        code("""\
cat_stats = sales_df.groupby("cat_id").agg(
    total_sales=("sales", "sum"),
    avg_daily_sales=("sales", "mean"),
    avg_price=("price", "mean"),
    avg_base_price=("base_price", "mean"),
    promo_share=("is_promo", "mean"),
    n_items=("item_id", "nunique"),
).reset_index()

cat_stats = cat_stats.sort_values("total_sales", ascending=False)

fig, axes = plt.subplots(1, 3, figsize=(16, 6))

# Total sales by category
ax = axes[0]
bars = ax.bar(cat_stats["cat_id"], cat_stats["total_sales"] / 1e6, color="steelblue", edgecolor="white")
ax.set_xlabel("Category")
ax.set_ylabel("Total Sales (millions)")
ax.set_title("Total Sales by Category")
ax.tick_params(axis="x", rotation=45)

# Average price by category
ax = axes[1]
bars = ax.bar(cat_stats["cat_id"], cat_stats["avg_price"], color="darkorange", edgecolor="white")
ax.set_xlabel("Category")
ax.set_ylabel("Average Price ($)")
ax.set_title("Average Price by Category")
ax.tick_params(axis="x", rotation=45)

# Promo share by category
ax = axes[2]
bars = ax.bar(cat_stats["cat_id"], cat_stats["promo_share"] * 100, color="seagreen", edgecolor="white")
ax.set_xlabel("Category")
ax.set_ylabel("Promo Share (%)")
ax.set_title("Promotional Intensity by Category")
ax.tick_params(axis="x", rotation=45)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

fig.tight_layout()
plt.show()

print("\\nCategory Summary Table:")
display(cat_stats)
"""),

        md("## 11. Missing Values and Data Quality"),
        code("""\
# Check missing values
print("Missing values per column:")
print(sales_df.isnull().sum())
print(f"\\nTotal missing values: {sales_df.isnull().sum().sum()}")

# Check for negative values
print("\\nNegative sales count:", (sales_df["sales"] < 0).sum())
print("Negative price count:", (sales_df["price"] < 0).sum())

# Outlier check: sales > 3 std above mean
sales_mean = sales_df["sales"].mean()
sales_std = sales_df["sales"].std()
outliers = sales_df[sales_df["sales"] > sales_mean + 3 * sales_std]
print(f"\\nSales outliers (>3 std above mean): {len(outliers)} rows ({len(outliers)/len(sales_df)*100:.3f}%)")
"""),

        md("## 12. Key Takeaways"),
        md("""
### EDA Summary

1. **Data scale**: 300 items across 10 categories with daily data from 2018-2022
2. **Sales distribution**: Right-skewed — most items sell modestly with a few high-volume items
3. **Seasonality**: Visible annual and weekly patterns in total daily sales
4. **Promotions**: ~3-5% of item-days are on promotion, concentrated around major shopping events
5. **Price variation**: Prices vary around base prices with occasional larger shifts
6. **Category differences**: Significant variation in sales volume, pricing, and promo strategies across categories

These patterns motivate the feature engineering and modeling steps that follow.
"""),
    ]

    return n


# ============================================================================
# Notebook 2: Feature Engineering
# ============================================================================

def build_02_feature_engineering() -> nbf.NotebookNode:
    n = nb()

    n.cells = [
        md("""
# Feature Engineering for Demand Forecasting

This notebook demonstrates the feature engineering pipeline:
- Time-based features (day of week, month, cyclical encoding)
- Lag features (1-day, 7-day, 14-day, 28-day)
- Rolling window statistics (mean, std, min, max)
- Price features (log price, price ratio, price changes)
- Activity features (promo intensity, days since last promo)
- Item-level and category-level features
"""),

        md("## 1. Imports and Setup"),
        code("""\
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("viridis")
plt.rcParams["figure.dpi"] = 120
"""),

        md("## 2. Load Raw and Processed Data"),
        code("""\
from src.data.load_data import load_raw_data, clean_data, time_split

# Load raw data
sales_df, metadata_df = load_raw_data(str(PROJECT_ROOT / "data" / "raw"))

# Clean
sales_df = clean_data(sales_df)
print(f"Raw data shape: {sales_df.shape}")

# Check processed features if pipeline has been run
processed_dir = PROJECT_ROOT / "data" / "processed"
if (processed_dir / "train_features.parquet").exists():
    train_feat = pd.read_parquet(processed_dir / "train_features.parquet")
    print(f"\\nProcessed train features available: {train_feat.shape}")
    print(f"Features: {len([c for c in train_feat.columns if c not in ('item_id','cat_id','dept_id','date','sales','price','cost','base_price','margin','promo_type')])}")
else:
    print("\\n(Processed features not found — run the pipeline first)")
"""),

        md("## 3. Time Features"),
        code("""\
from src.features.feature_engineering import add_time_features

# Demonstrate on a sample of data
sample_df = sales_df[sales_df["item_id"].isin(sales_df["item_id"].unique()[:5])].copy()
sample_feat = add_time_features(sample_df)

# Show time features
time_cols = ["day_of_week", "month", "quarter", "year", "is_weekend",
             "dow_sin", "dow_cos", "month_sin", "month_cos"]
print("Time features added:")
display(sample_feat[["date", "item_id"] + time_cols].head(10))

# Visualize cyclical encoding
fig, ax = plt.subplots(figsize=(8, 8))
theta = np.linspace(0, 2 * np.pi, 7, endpoint=False)
ax.scatter(np.cos(theta), np.sin(theta), c=range(7), s=200, cmap="viridis", edgecolors="black")
for i, day_name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
    ax.annotate(day_name, (np.cos(theta[i]) * 1.15, np.sin(theta[i]) * 1.15),
                ha="center", va="center", fontsize=10)
ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
ax.set_aspect("equal")
ax.axhline(0, color="gray", alpha=0.3); ax.axvline(0, color="gray", alpha=0.3)
ax.set_title("Cyclical Encoding of Day-of-Week")
plt.show()
"""),

        md("## 4. Lag Features"),
        code("""\
from src.features.feature_engineering import add_lag_features

# Add lag features to the sample
lagged = add_lag_features(sample_feat, lag_days=[1, 7, 14, 28])

# Show sales lags for one item
item_lag = lagged[lagged["item_id"] == lagged["item_id"].iloc[0]].copy()
lag_cols = ["date", "sales"] + [c for c in item_lag.columns if "lag" in c]
print("Sales and lag features for one item:")
display(item_lag[lag_cols].head(15))

# Visualize autocorrelation for a sample item
item_id = sales_df["item_id"].unique()[0]
item_data = sales_df[sales_df["item_id"] == item_id].sort_values("date")["sales"].values

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

ax = axes[0]
ax.plot(item_data[-90:], color="steelblue")
ax.set_title(f"Last 90 Days of Sales — {item_id}")
ax.set_xlabel("Day")
ax.set_ylabel("Sales")

ax = axes[1]
from pandas.plotting import autocorrelation_plot
autocorrelation_plot(item_data, ax=ax)
ax.set_title(f"Autocorrelation of Sales — {item_id}")
ax.set_xlim(0, 60)

fig.tight_layout()
plt.show()
"""),

        md("## 5. Rolling Window Features"),
        code("""\
from src.features.feature_engineering import add_rolling_features

# Add rolling features
rolled = add_rolling_features(lagged, windows=[7, 14, 28])

# Show rolling means for one item
item_rolled = rolled[rolled["item_id"] == rolled["item_id"].iloc[0]]
roll_cols = ["date", "sales"] + [c for c in item_rolled.columns if "rolling_mean" in c]
display(item_rolled[roll_cols].tail(10))

# Plot rolling features
fig, ax = plt.subplots(figsize=(14, 5))
recent = item_rolled.tail(180)
ax.plot(recent["date"], recent["sales"], color="steelblue", alpha=0.6, linewidth=1, label="Daily Sales")
ax.plot(recent["date"], recent["sales_rolling_mean_7d"], color="darkorange", linewidth=1.5, label="7-day MA")
ax.plot(recent["date"], recent["sales_rolling_mean_28d"], color="red", linewidth=2, label="28-day MA")
ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title("Sales with Rolling Means")
ax.legend()
fig.tight_layout()
plt.show()
"""),

        md("## 6. Price Features"),
        code("""\
from src.features.feature_engineering import add_price_features

# Add price features
priced = add_price_features(rolled)

price_feat_cols = ["log_price", "price_ratio", "log_price_ratio",
                   "price_change_pct", "price_change_7d", "price_volatility"]
existing = [c for c in price_feat_cols if c in priced.columns]
display(priced[["date", "item_id", "price", "base_price"] + existing].head(10))

# Price vs Sales relationship for one item
fig, ax = plt.subplots(figsize=(8, 6))
one_item = priced[priced["item_id"] == priced["item_id"].iloc[0]].tail(180)
sc = ax.scatter(one_item["log_price_ratio"], np.log1p(one_item["sales"]),
                c=one_item["is_promo"], cmap="coolwarm", alpha=0.6, edgecolors="none")
ax.set_xlabel("log(Price / Base Price)")
ax.set_ylabel("log1p(Sales)")
ax.set_title("Price-Sales Relationship (colored by promo status)")
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label("Is Promo")
fig.tight_layout()
plt.show()
"""),

        md("## 7. Activity (Promo) Features"),
        code("""\
from src.features.feature_engineering import add_activity_features

# Add activity features
active = add_activity_features(priced)

act_cols = ["promo_intensity", "days_since_last_promo", "promo_frequency_28d"]
display(active[["date", "item_id", "is_promo", "promo_discount"] + act_cols].head(15))
"""),

        md("## 8. Category-Level Features"),
        code("""\
from src.features.feature_engineering import add_category_features

# Add category features
cat_feat = add_category_features(active)

cat_cols = ["cat_avg_sales", "cat_avg_price", "cat_promo_share"]
display(cat_feat[["date", "cat_id", "sales", "price", "is_promo"] + cat_cols].head(10))
"""),

        md("## 9. Correlation Matrix of Key Features"),
        code("""\
# If processed features are available, show correlation
if 'train_feat' in locals() and train_feat is not None:
    # Select numeric feature columns
    exclude = {"item_id", "cat_id", "dept_id", "date", "promo_type", "sales", "log1p_sales"}
    num_cols = [c for c in train_feat.columns
                if c not in exclude and train_feat[c].dtype in ("float64", "int64", "float32", "int32")]

    # Pick a subset of interesting features
    interesting = [c for c in num_cols if any(kw in c for kw in
        ["sales", "price", "log", "promo", "rolling", "lag", "dow", "month", "weekend"])]

    if len(interesting) > 20:
        # Take top features by correlation with target
        corr_with_target = train_feat[interesting].corrwith(train_feat["log1p_sales"]).abs().sort_values(ascending=False)
        interesting = corr_with_target.head(20).index.tolist()

    corr_matrix = train_feat[interesting].corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, mask=mask, annot=False, cmap="RdBu_r",
                center=0, ax=ax, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix (Top 20 Features by Target Correlation)")
    fig.tight_layout()
    plt.show()
else:
    print("Run the pipeline to generate processed features for correlation analysis.")
"""),

        md("## 10. Feature Distribution Comparison (Before vs After)"),
        code("""\
# Compare raw feature distributions with engineered
fig, axes = plt.subplots(2, 3, figsize=(16, 8))

sample = sales_df.head(5000)

# Before: raw features
axes[0, 0].hist(np.log1p(sample["sales"]), bins=40, color="steelblue", edgecolor="white")
axes[0, 0].set_title("Raw: log1p(sales)")
axes[0, 1].hist(sample["price"], bins=40, color="darkorange", edgecolor="white")
axes[0, 1].set_title("Raw: price")
axes[0, 2].hist(sample["is_promo"], bins=3, color="seagreen", edgecolor="white")
axes[0, 2].set_title("Raw: is_promo")

# After: engineered features (if available)
if 'train_feat' in locals() and train_feat is not None:
    eng = train_feat.head(5000)
    for col_name, ax in [("sales_rolling_mean_7d", axes[1, 0]),
                          ("price_rolling_std_28d", axes[1, 1]),
                          ("promo_frequency_28d", axes[1, 2])]:
        if col_name in eng.columns:
            ax.hist(eng[col_name], bins=40, color="mediumpurple", edgecolor="white", alpha=0.8)
            ax.set_title(f"Engineered: {col_name}")
else:
    for ax in axes[1]:
        ax.text(0.5, 0.5, "Run pipeline first", ha="center", va="center", transform=ax.transAxes)
        ax.set_facecolor("#f0f0f0")

fig.suptitle("Feature Distribution: Raw vs Engineered", fontsize=14)
fig.tight_layout()
plt.show()
"""),

        md("## 11. Full Feature Engineering Pipeline"),
        code("""\
from src.features.feature_engineering import build_features, get_feature_columns
from src.data.load_data import time_split
import yaml

# Demonstrate the full pipeline on a small subset
with open(str(PROJECT_ROOT / "config.yaml"), "r") as f:
    config = yaml.safe_load(f)

# Use a small sample for demonstration
small_df = sales_df.head(2000).copy()

print("Running full feature engineering pipeline...")
small_feat = build_features(small_df, config=config)

feature_cols = get_feature_columns(small_feat)
print(f"\\nOriginal columns: {len([c for c in small_df.columns])}")
print(f"Engineered columns: {len(small_feat.columns)}")
print(f"Feature columns: {len(feature_cols)}")
print(f"\\nAll feature names:")
for i, fc in enumerate(feature_cols, 1):
    print(f"  {i:2d}. {fc}")
"""),

        md("## 12. Data Leakage Prevention"),
        md("""
### Feature Engineering Principles

All rolling statistics and lag features are computed with a **shift** to prevent data leakage:

1. **Lag features**: `shift(k)` uses only data from k days before the current row
2. **Rolling features**: `shift(1).rolling(window)` ensures the current observation is excluded
3. **Item-level stats**: Computed from training data only, then merged into validation/test
4. **Time-based splits**: Strict temporal separation (train: 2018-2020, val: 2021, test: 2022)

This ensures the model evaluates on truly unseen data and doesn't peek into the future.
"""),

        md("## 13. Summary"),
        code("""\
if 'train_feat' in locals():
    n_feats = len([c for c in train_feat.columns
                   if c not in ("item_id", "cat_id", "dept_id", "date", "sales", "log1p_sales",
                                "price", "cost", "base_price", "margin", "promo_type")])
    print(f"Total features created: {n_feats}")
    print(f"Feature categories:")
    categories = {
        "Time": ["day_of_week", "month", "quarter", "dow_sin", "month_sin"],
        "Lag": ["lag_"],
        "Rolling": ["rolling"],
        "Price": ["log_price", "price_ratio", "price_change"],
        "Activity": ["promo_intensity", "days_since", "promo_frequency"],
        "Item/Category": ["item_avg", "cat_avg", "item_sales_volatility"],
    }
    for cat_name, keywords in categories.items():
        count = sum(1 for c in train_feat.columns if any(kw in c for kw in keywords))
        print(f"  {cat_name}: {count} features")
"""),
    ]

    return n


# ============================================================================
# Notebook 3: Demand Forecasting
# ============================================================================

def build_03_demand_forecasting() -> nbf.NotebookNode:
    n = nb()

    n.cells = [
        md("""
# Demand Forecasting with LightGBM

This notebook trains a gradient-boosted tree model to predict daily sales:
- Loads feature-engineered data from `data/processed/`
- Trains LightGBM on log1p-transformed sales
- Evaluates with MAE, RMSE, SMAPE, WAPE
- Analyzes feature importance
- Visualizes actual vs predicted sales
"""),

        md("## 1. Imports and Setup"),
        code("""\
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
import yaml

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("viridis")
plt.rcParams["figure.dpi"] = 120
"""),

        md("## 2. Load Configuration"),
        code("""\
with open(str(PROJECT_ROOT / "config.yaml"), "r") as f:
    config = yaml.safe_load(f)

demand_cfg = config["demand_model"]
print("Demand model configuration:")
for k, v in demand_cfg.items():
    print(f"  {k}: {v}")
"""),

        md("## 3. Load Processed Data"),
        code("""\
from src.models.demand_forecast import load_data, prepare_xy

# Load train/val/test splits and feature column names
train_df, val_df, test_df, feature_cols = load_data()

print(f"Train: {train_df.shape[0]:,} rows, {len(feature_cols)} features")
print(f"Val:   {val_df.shape[0]:,} rows")
print(f"Test:  {test_df.shape[0]:,} rows")
print(f"\\nFirst 10 features: {feature_cols[:10]}")
print(f"... {len(feature_cols) - 10} more features")

# Prepare X, y
X_train, y_train = prepare_xy(train_df, feature_cols)
X_val, y_val = prepare_xy(val_df, feature_cols)
X_test, _ = prepare_xy(test_df, feature_cols)

print(f"\\nX_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
"""),

        md("## 4. Target Variable Analysis"),
        code("""\
# Distribution of log1p(sales) target
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.hist(y_train, bins=80, color="steelblue", edgecolor="white", alpha=0.8)
ax.axvline(y_train.mean(), color="red", linestyle="--", label=f"Mean: {y_train.mean():.3f}")
ax.set_xlabel("log1p(Sales)")
ax.set_ylabel("Frequency")
ax.set_title("Training Target Distribution: log1p(Sales)")
ax.legend()

ax = axes[1]
orig_sales = np.expm1(y_train)
ax.hist(orig_sales, bins=80, color="darkorange", edgecolor="white", alpha=0.8)
ax.axvline(orig_sales.mean(), color="red", linestyle="--", label=f"Mean: {orig_sales.mean():.1f}")
ax.set_xlabel("Sales (original scale)")
ax.set_ylabel("Frequency")
ax.set_title("Training Target Distribution: Sales (original)")
ax.legend()

fig.tight_layout()
plt.show()
"""),

        md("## 5. Train LightGBM Model"),
        code("""\
# Create LightGBM datasets
train_data = lgb.Dataset(X_train, label=y_train)
val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

params = {
    "objective": demand_cfg.get("objective", "regression"),
    "metric": demand_cfg.get("metric", "rmse"),
    "boosting_type": demand_cfg.get("boosting_type", "gbdt"),
    "num_leaves": demand_cfg.get("num_leaves", 63),
    "learning_rate": demand_cfg.get("learning_rate", 0.05),
    "feature_fraction": demand_cfg.get("feature_fraction", 0.8),
    "bagging_fraction": demand_cfg.get("bagging_fraction", 0.8),
    "bagging_freq": demand_cfg.get("bagging_freq", 5),
    "min_data_in_leaf": demand_cfg.get("min_data_in_leaf", 50),
    "verbose": demand_cfg.get("verbose", -1),
    "seed": demand_cfg.get("seed", 42),
    "n_jobs": -1,
}

print("Training LightGBM...")
print(f"  num_leaves: {params['num_leaves']}")
print(f"  learning_rate: {params['learning_rate']}")

callbacks = [
    lgb.early_stopping(stopping_rounds=100),
    lgb.log_evaluation(period=100),
]

model = lgb.train(
    params,
    train_data,
    valid_sets=[val_data],
    valid_names=["validation"],
    num_boost_round=5000,
    callbacks=callbacks,
)

n_trees = model.current_iteration()
print(f"\\nTraining complete! Best iteration: {n_trees}")
"""),

        md("## 6. Feature Importance"),
        code("""\
# Compute and plot feature importance
importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": model.feature_importance(importance_type="gain"),
})
importance_df = importance_df.sort_values("importance", ascending=False)

# Display top 20
print("Top 20 Features by Gain Importance:")
display(importance_df.head(20).style.bar(subset=["importance"], color="steelblue"))

# Plot
fig, ax = plt.subplots(figsize=(10, 8))
top_n = 30
top_features = importance_df.head(top_n).sort_values("importance", ascending=True)
colors = plt.cm.viridis(np.linspace(0.2, 0.9, top_n))
ax.barh(top_features["feature"], top_features["importance"], color=colors, edgecolor="white")
ax.set_xlabel("Importance (gain)")
ax.set_title(f"Top {top_n} Feature Importances — LightGBM Demand Model")
fig.tight_layout()
plt.show()

# Feature importance by category
print("\\nFeature importance by category:")
categories = {
    "Lag": ["lag"],
    "Rolling": ["rolling"],
    "Price": ["price"],
    "Time": ["dow", "month", "quarter", "year", "weekend", "sin", "cos"],
    "Activity": ["promo"],
    "Item/Category": ["item_", "cat_"],
}

for cat_name, keywords in categories.items():
    mask = importance_df["feature"].apply(
        lambda x: any(kw in x for kw in keywords)
    )
    cat_importance = importance_df[mask]["importance"].sum()
    pct = 100 * cat_importance / importance_df["importance"].sum()
    n_feats = mask.sum()
    print(f"  {cat_name:20s}: {cat_importance:,.0f} ({pct:.1f}%) from {n_feats} features")
"""),

        md("## 7. Evaluation Metrics"),
        code("""\
from src.models.demand_forecast import compute_metrics, print_metrics

# Validation set
val_pred_log = model.predict(X_val)
val_pred_orig = np.expm1(val_pred_log)
val_actual_orig = np.expm1(y_val)

val_metrics = compute_metrics(val_actual_orig, val_pred_orig)
print_metrics("Validation (Original Scale)", val_metrics)

# Test set
test_pred_log = model.predict(X_test)
test_pred_orig = np.expm1(test_pred_log)

if "log1p_sales" in test_df.columns:
    test_actual_orig = np.expm1(test_df["log1p_sales"].values)
    test_metrics = compute_metrics(test_actual_orig, test_pred_orig)
    print_metrics("Test (Original Scale)", test_metrics)
else:
    print("\\nTest actuals not available — can only show predictions.")
"""),

        md("## 8. Actual vs Predicted (Scatter Plot)"),
        code("""\
# Sample for visualization (too many points is slow)
n_sample = min(5000, len(val_pred_orig))
idx = np.random.default_rng(42).choice(len(val_pred_orig), n_sample, replace=False)
y_true_sample = val_actual_orig[idx]
y_pred_sample = val_pred_orig[idx]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Scatter plot
ax = axes[0]
max_val = max(y_true_sample.max(), y_pred_sample.max())
ax.scatter(y_true_sample, y_pred_sample, alpha=0.3, s=15, color="steelblue", edgecolors="none")
ax.plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Perfect Prediction")
ax.set_xlabel("Actual Sales")
ax.set_ylabel("Predicted Sales")
ax.set_title("Actual vs Predicted Sales (Validation Set)")
ax.legend()
ax.set_xlim(0, max_val * 1.05)
ax.set_ylim(0, max_val * 1.05)

# Annotate with metrics
mae = val_metrics["mae"]
rmse = val_metrics["rmse"]
smape = val_metrics["smape"]
ax.text(0.05, 0.95, f"MAE = {mae:.2f}\\nRMSE = {rmse:.2f}\\nSMAPE = {smape:.2f}%",
        transform=ax.transAxes, fontsize=10, verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

# Residual plot
ax = axes[1]
residuals = y_true_sample - y_pred_sample
ax.scatter(y_pred_sample, residuals, alpha=0.3, s=15, color="darkorange", edgecolors="none")
ax.axhline(y=0, color="red", linestyle="--", linewidth=2)
ax.set_xlabel("Predicted Sales")
ax.set_ylabel("Residuals (Actual - Predicted)")
ax.set_title("Residual Plot (Validation Set)")

fig.tight_layout()
plt.show()

# Residual distribution
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(residuals, bins=80, color="mediumpurple", edgecolor="white", alpha=0.8)
ax.axvline(0, color="red", linestyle="--", linewidth=2)
ax.axvline(np.mean(residuals), color="orange", linestyle="--", label=f"Mean: {np.mean(residuals):.2f}")
ax.set_xlabel("Residual")
ax.set_ylabel("Frequency")
ax.set_title("Residual Distribution")
ax.legend()
fig.tight_layout()
plt.show()
"""),

        md("## 9. Prediction by Category"),
        code("""\
# Evaluate performance by category
if "cat_id" in val_df.columns and "sales" in val_df.columns:
    pred_df = val_df[["cat_id", "sales"]].copy()
    pred_df["pred_sales"] = val_pred_orig

    cat_metrics = pred_df.groupby("cat_id").apply(
        lambda g: pd.Series({
            "n": len(g),
            "mae": np.mean(np.abs(g["sales"] - g["pred_sales"])),
            "rmse": np.sqrt(np.mean((g["sales"] - g["pred_sales"]) ** 2)),
            "wape": 100 * np.sum(np.abs(g["sales"] - g["pred_sales"])) / (np.sum(g["sales"]) + 1e-8),
        })
    ).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.bar(cat_metrics["cat_id"], cat_metrics["mae"], color="steelblue", edgecolor="white")
    ax.set_xlabel("Category")
    ax.set_ylabel("MAE")
    ax.set_title("MAE by Category")
    ax.tick_params(axis="x", rotation=45)

    ax = axes[1]
    ax.bar(cat_metrics["cat_id"], cat_metrics["wape"], color="darkorange", edgecolor="white")
    ax.set_xlabel("Category")
    ax.set_ylabel("WAPE (%)")
    ax.set_title("WAPE by Category")
    ax.tick_params(axis="x", rotation=45)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1f}%"))

    fig.tight_layout()
    plt.show()

    display(cat_metrics)
"""),

        md("## 10. Model Persistence"),
        code("""\
from src.models.demand_forecast import save_feature_importance
import joblib

# Save model
models_dir = PROJECT_ROOT / "models"
models_dir.mkdir(parents=True, exist_ok=True)
model_path = models_dir / "demand_model.pkl"
joblib.dump(model, str(model_path))
print(f"Model saved to: {model_path}")

# Save feature importance
importance_csv = PROJECT_ROOT / "data" / "processed" / "feature_importance.csv"
save_feature_importance(model, feature_cols, str(importance_csv))

# Save test predictions
test_results = test_df[["item_id", "cat_id", "date"]].copy()
test_results["pred_log1p"] = test_pred_log
test_results["pred_sales"] = test_pred_orig
test_results.to_parquet(
    str(PROJECT_ROOT / "data" / "processed" / "test_predictions.parquet"),
    index=False,
)
print(f"Test predictions saved to: data/processed/test_predictions.parquet")
"""),

        md("## 11. Key Findings"),
        md("""
### Demand Forecasting Summary

1. **Model performance**: LightGBM achieves strong predictive accuracy on the validation set
2. **Key features**: Lag features (especially 1-day and 7-day) and rolling means dominate importance, indicating strong temporal autocorrelation in sales
3. **Price features**: Log price and price ratio features contribute meaningfully, capturing the price-demand relationship
4. **Promo features**: Promotion indicators and intensity provide additional predictive signal
5. **Residual analysis**: Residuals are reasonably centered around zero with no strong heteroscedasticity

The demand model serves as the first-stage model for the DML price elasticity estimation in the next step.
"""),
    ]

    return n


# ============================================================================
# Notebook 4: Price Elasticity via DML
# ============================================================================

def build_04_price_elasticity_dml() -> nbf.NotebookNode:
    n = nb()

    n.cells = [
        md("""
# Price Elasticity Estimation via Double Machine Learning (DML)

This notebook estimates the causal effect of price on sales using DML:
- Treatment: log(price)
- Outcome: log1p(sales)
- Confounders: all time/lag/rolling/category features (excluding current price)

The DML approach controls for confounding by:
1. Predicting outcome (Y) from confounders (W) to get residuals
2. Predicting treatment (T) from confounders (W) to get residuals
3. Regressing Y-residuals on T-residuals to estimate the treatment effect

This yields an unbiased estimate of price elasticity under the unconfoundedness assumption.
"""),

        md("## 1. Imports and Setup"),
        code("""\
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("viridis")
plt.rcParams["figure.dpi"] = 120
"""),

        md("## 2. Load Data and Configuration"),
        code("""\
processed_dir = PROJECT_ROOT / "data" / "processed"
models_dir = PROJECT_ROOT / "models"

# Load feature-engineered training data
train_df = pd.read_parquet(processed_dir / "train_features.parquet")
feature_cols = pd.read_csv(processed_dir / "feature_columns.csv")["feature"].tolist()
metadata = pd.read_parquet(processed_dir / "item_metadata.parquet")

print(f"Training samples: {len(train_df):,}")
print(f"Features: {len(feature_cols)}")
print(f"Items: {train_df['item_id'].nunique()}")
print(f"Categories: {train_df['cat_id'].nunique()}")

# Configuration
with open(str(PROJECT_ROOT / "config.yaml"), "r") as f:
    config = yaml.safe_load(f)
dml_cfg = config["dml"]
"""),

        md("## 3. Causal Data Preparation"),
        code("""\
from src.causal.price_elasticity import prepare_causal_data

T, Y, W, confounders = prepare_causal_data(train_df, feature_cols)

print(f"Treatment T shape: {T.shape}")
print(f"Outcome Y shape:  {Y.shape}")
print(f"Confounders W shape: {W.shape}")

print(f"\\nTreatment (log_price) stats:")
print(f"  Mean: {T.mean():.4f}")
print(f"  Std:  {T.std():.4f}")
print(f"  Min:  {T.min():.4f}")
print(f"  Max:  {T.max():.4f}")

print(f"\\nOutcome (log1p_sales) stats:")
print(f"  Mean: {Y.mean():.4f}")
print(f"  Std:  {Y.std():.4f}")

print(f"\\nExcluded from confounders (to avoid simultaneity bias):")
excluded = [c for c in feature_cols if c not in confounders]
for c in excluded[:15]:
    print(f"  - {c}")
if len(excluded) > 15:
    print(f"  ... and {len(excluded) - 15} more")
"""),

        md("## 4. Naive OLS Estimate (for comparison)"),
        code("""\
from sklearn.linear_model import LinearRegression

# Naive OLS: Y ~ T (ignoring confounders)
ols = LinearRegression()
ols.fit(T.reshape(-1, 1), Y)
naive_elasticity = ols.coef_[0]
naive_r2 = ols.score(T.reshape(-1, 1), Y)

# OLS with selected confounders
ols_with_conf = LinearRegression()
X_combined = np.column_stack([T, W[:, :20]])  # first 20 confounders for stability
ols_with_conf.fit(X_combined, Y)
ols_with_conf_elas = ols_with_conf.coef_[0]

print(f"Naive OLS (Y ~ T):")
print(f"  Estimated elasticity: {naive_elasticity:.4f}")
print(f"  R-squared: {naive_r2:.4f}")

print(f"\\nOLS with confounders (first 20):")
print(f"  Estimated elasticity: {ols_with_conf_elas:.4f}")

# Visualize the naive relationship
fig, ax = plt.subplots(figsize=(8, 6))
sample_idx = np.random.default_rng(42).choice(len(T), min(5000, len(T)), replace=False)
sc = ax.scatter(T[sample_idx], Y[sample_idx], alpha=0.3, s=5, c="steelblue", edgecolors="none")
t_range = np.linspace(T.min(), T.max(), 100)
ax.plot(t_range, ols.predict(t_range.reshape(-1, 1)), "r-", linewidth=2,
        label=f"OLS: elasticity = {naive_elasticity:.3f}")
ax.set_xlabel("log(Price)")
ax.set_ylabel("log1p(Sales)")
ax.set_title("Naive Price-Sales Relationship (Confounded)")
ax.legend()
fig.tight_layout()
plt.show()
"""),

        md("## 5. DML Estimation — Global Elasticity"),
        code("""\
from src.causal.price_elasticity import estimate_elasticity

print("Estimating global price elasticity via DML...\\n")

global_result = estimate_elasticity(
    train_df,
    feature_cols,
    use_econml=dml_cfg.get("use_econml", True),
    n_folds=dml_cfg.get("n_folds", 5),
    clip_min=dml_cfg.get("elasticity_clip_min", -5.0),
    clip_max=dml_cfg.get("elasticity_clip_max", 0.1),
    random_state=dml_cfg.get("random_state", 42),
)

print(f"\\n{'='*50}")
print(f"  GLOBAL PRICE ELASTICITY")
print(f"{'='*50}")
print(f"  Estimate:  {global_result['theta']:.4f}")
print(f"  Std Error: {global_result['theta_se']:.4f}")
print(f"  95% CI:    [{global_result['theta'] - 1.96*global_result['theta_se']:.4f}, "
      f"{global_result['theta'] + 1.96*global_result['theta_se']:.4f}]")
print(f"  Samples:   {global_result['n_samples']:,}")
print(f"  Clipped:   {global_result['is_clipped']}")
print(f"  Confounders used: {len(global_result['confounders_used'])}")

if len(global_result["theta_folds"]) > 1:
    print(f"\\n  Per-fold elasticities:")
    for i, t in enumerate(global_result["theta_folds"]):
        print(f"    Fold {i+1}: {t:.4f}")
"""),

        md("## 6. DML Diagnostics — Residualized Relationship"),
        code("""\
# Plot the residualized relationship
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Raw: T vs Y (confounded)
ax = axes[0]
sample_idx = np.random.default_rng(42).choice(len(T), min(3000, len(T)), replace=False)
ax.scatter(T[sample_idx], Y[sample_idx], alpha=0.3, s=8, color="gray", edgecolors="none")
ax.set_xlabel("log(Price)")
ax.set_ylabel("log1p(Sales)")
ax.set_title("Raw: T vs Y (Confounded)")

# Residualized: t_resid vs y_resid
ax = axes[1]
t_resid = global_result["t_resid"]
y_resid = global_result["y_resid"]
ax.scatter(t_resid[sample_idx], y_resid[sample_idx], alpha=0.3, s=8, color="steelblue", edgecolors="none")
# DML slope
t_range = np.linspace(t_resid[sample_idx].min(), t_resid[sample_idx].max(), 100)
ax.plot(t_range, global_result["theta"] * t_range, "r-", linewidth=2,
        label=f"DML elasticity: {global_result['theta']:.3f}")
ax.plot(t_range, naive_elasticity * t_range, "orange", linestyle="--", linewidth=2,
        label=f"Naive OLS: {naive_elasticity:.3f}")
ax.set_xlabel("Residualized log(Price)")
ax.set_ylabel("Residualized log1p(Sales)")
ax.set_title("Residualized: T_resid vs Y_resid (DML)")
ax.legend()

fig.suptitle("DML Debiasing: Before vs After Residualization", fontsize=14)
fig.tight_layout()
plt.show()
"""),

        md("## 7. Category-Level Elasticities"),
        code("""\
from src.causal.price_elasticity import estimate_category_level_elasticities

print("Estimating category-level elasticities...\\n")

category_elasticities = estimate_category_level_elasticities(
    train_df,
    feature_cols,
    use_econml=dml_cfg.get("use_econml", True),
    n_folds=dml_cfg.get("n_folds", 5),
    clip_min=dml_cfg.get("elasticity_clip_min", -5.0),
    clip_max=dml_cfg.get("elasticity_clip_max", 0.1),
    random_state=dml_cfg.get("random_state", 42),
)

# Display
display(category_elasticities[["cat_id", "elasticity", "elasticity_se", "n_samples", "is_clipped"]])

# Plot
fig, ax = plt.subplots(figsize=(10, 6))
categories = category_elasticities.sort_values("elasticity")
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(categories)))
bars = ax.barh(categories["cat_id"], categories["elasticity"], color=colors, edgecolor="white")
ax.axvline(x=global_result["theta"], color="red", linestyle="--", linewidth=2,
           label=f"Global: {global_result['theta']:.3f}")
ax.set_xlabel("Price Elasticity")
ax.set_title("Category-Level Price Elasticity Estimates")
ax.legend()

# Add value labels
for bar, elas, se in zip(bars, categories["elasticity"], categories["elasticity_se"]):
    ax.text(bar.get_width() - 0.02, bar.get_y() + bar.get_height() / 2,
            f"{elas:.3f} (+/-{se:.3f})", va="center", ha="right", fontsize=8, color="white")

fig.tight_layout()
plt.show()
"""),

        md("## 8. Item-Level Elasticities"),
        code("""\
from src.causal.price_elasticity import estimate_item_level_elasticities, impute_missing_item_elasticities

print("Estimating item-level elasticities (this may take several minutes)...\\n")

item_elasticities = estimate_item_level_elasticities(
    train_df,
    feature_cols,
    use_econml=dml_cfg.get("use_econml", True),
    n_folds=dml_cfg.get("n_folds", 5),
    clip_min=dml_cfg.get("elasticity_clip_min", -5.0),
    clip_max=dml_cfg.get("elasticity_clip_max", 0.1),
    random_state=dml_cfg.get("random_state", 42),
)

# Impute missing items from category estimates
full_elasticities = impute_missing_item_elasticities(
    item_elasticities, category_elasticities, metadata
)

print(f"\\nItems with direct estimates: {len(item_elasticities)}")
print(f"Total items (after imputation): {len(full_elasticities)}")
imputed = (full_elasticities["level"] == "imputed_from_category").sum()
print(f"Imputed from category: {imputed}")
"""),

        md("## 9. Elasticity Distribution Visualization"),
        code("""\
# Overall elasticity distribution
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Histogram of all item elasticities
ax = axes[0, 0]
ax.hist(full_elasticities["elasticity"], bins=40, color="steelblue", edgecolor="white", alpha=0.8)
ax.axvline(full_elasticities["elasticity"].mean(), color="red", linestyle="--",
           label=f"Mean: {full_elasticities['elasticity'].mean():.3f}")
ax.axvline(full_elasticities["elasticity"].median(), color="orange", linestyle="--",
           label=f"Median: {full_elasticities['elasticity'].median():.3f}")
ax.axvline(global_result["theta"], color="green", linestyle=":",
           label=f"Global DML: {global_result['theta']:.3f}")
ax.set_xlabel("Price Elasticity")
ax.set_ylabel("Count")
ax.set_title("Item-Level Price Elasticity Distribution")
ax.legend(fontsize=8)

# Box plot by category
ax = axes[0, 1]
cat_order = full_elasticities.groupby("cat_id")["elasticity"].median().sort_values().index
box_data = [full_elasticities[full_elasticities["cat_id"] == c]["elasticity"].values for c in cat_order]
bp = ax.boxplot(box_data, labels=list(cat_order), patch_artist=True, vert=False)
for patch, c in zip(bp["boxes"], cat_order):
    idx = list(cat_order).index(c)
    patch.set_facecolor(plt.cm.viridis(idx / len(cat_order)))
ax.axvline(x=global_result["theta"], color="red", linestyle="--", alpha=0.7)
ax.set_xlabel("Price Elasticity")
ax.set_title("Elasticity Distribution by Category")

# Elasticity vs base price
ax = axes[1, 0]
merged = full_elasticities.merge(metadata[["item_id", "base_price", "true_elasticity"]], on="item_id", how="left")
sc = ax.scatter(merged["base_price"], merged["elasticity"],
                c=merged["true_elasticity"], cmap="coolwarm", alpha=0.6, edgecolors="none", s=30)
ax.set_xlabel("Base Price ($)")
ax.set_ylabel("Estimated Elasticity")
ax.set_title("Estimated Elasticity vs Base Price")
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label("True Elasticity")

# Estimated vs true elasticity
ax = axes[1, 1]
valid = merged.dropna(subset=["true_elasticity"])
if len(valid) > 0:
    ax.scatter(valid["true_elasticity"], valid["elasticity"],
               alpha=0.5, s=30, color="steelblue", edgecolors="none")
    min_val = min(valid["true_elasticity"].min(), valid["elasticity"].min())
    max_val = max(valid["true_elasticity"].max(), valid["elasticity"].max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Perfect recovery")
    ax.set_xlabel("True Elasticity")
    ax.set_ylabel("Estimated Elasticity")
    ax.set_title("Estimated vs True Elasticity (Validation)")
    ax.legend()
else:
    ax.text(0.5, 0.5, "True elasticities not available", ha="center", va="center", transform=ax.transAxes)

fig.suptitle("Price Elasticity Analysis", fontsize=14)
fig.tight_layout()
plt.show()
"""),

        md("## 10. Summary Statistics"),
        code("""\
elas = full_elasticities["elasticity"]

print("=" * 50)
print("ELASTICITY SUMMARY")
print("=" * 50)
print(f"  Count:   {len(elas)}")
print(f"  Mean:    {elas.mean():.4f}")
print(f"  Median:  {elas.median():.4f}")
print(f"  Std:     {elas.std():.4f}")
print(f"  Min:     {elas.min():.4f}")
print(f"  Max:     {elas.max():.4f}")
print(f"  Skew:    {elas.skew():.4f}")

# Share of elastic vs inelastic items
inelastic = (elas > -0.5).sum()
moderate = ((elas <= -0.5) & (elas > -1.5)).sum()
elastic = (elas <= -1.5).sum()
print(f"\\n  Inelastic (elas > -0.5):   {inelastic} ({100*inelastic/len(elas):.1f}%)")
print(f"  Moderate (-1.5 to -0.5):    {moderate} ({100*moderate/len(elas):.1f}%)")
print(f"  Elastic (elas <= -1.5):     {elastic} ({100*elastic/len(elas):.1f}%)")

# Compare DML vs naive OLS
print(f"\\n  DML Global Elasticity:     {global_result['theta']:.4f}")
print(f"  Naive OLS Elasticity:       {naive_elasticity:.4f}")
print(f"  Difference:                 {abs(global_result['theta'] - naive_elasticity):.4f}")
"""),

        md("## 11. DML Methodology Discussion"),
        md("""
### Why Double Machine Learning?

Estimating price elasticity is a **causal inference** problem, not just a prediction problem. The key challenge is **confounding**:

1. **Simultaneity bias**: Price and sales are determined simultaneously by market forces. Higher demand may lead to higher prices (reverse causality).

2. **Omitted variables**: Seasonal effects, promotions, and item characteristics affect both price and sales.

3. **Naive OLS is biased**: Regressing sales on price directly produces a biased elasticity estimate because it doesn't control for confounders.

### How DML Addresses This

Double Machine Learning (Chernozhukov et al., 2018) uses a two-stage residualization:

**Stage 1 (Nuisance functions):**
- `Y ~ W`: Predict sales from confounders (time, lags, rolling features, etc.)
- `T ~ W`: Predict price from the same confounders

**Stage 2 (Treatment effect):**
- Regress `Y_resid ~ T_resid` (residual-on-residual regression)
- This isolates the variation in price that is *orthogonal* to confounders

**Cross-fitting** (k-fold) prevents overfitting bias: nuisance functions are estimated on out-of-fold data.

### Assumptions

1. **Unconfoundedness**: All confounders are included in W (the key assumption)
2. **Positivity**: There is overlap in treatment across confounder values
3. **Consistency**: The observed outcome equals the potential outcome under the observed treatment
4. **No interference**: One item's price doesn't affect another item's sales

### Interpretation

The estimated coefficient is the **average treatment effect** of log(price) on log(sales), which is the **price elasticity of demand**: a 1% increase in price leads to an estimated θ% change in sales.
"""),

        md("## 12. Save Results"),
        code("""\
# Combine all estimates and save
global_row = pd.DataFrame([{
    "item_id": "GLOBAL",
    "cat_id": "GLOBAL",
    "dept_id": "GLOBAL",
    "elasticity": global_result["theta"],
    "elasticity_se": global_result["theta_se"],
    "n_samples": global_result["n_samples"],
    "is_clipped": global_result["is_clipped"],
    "level": "global",
}])

category_elasticities["item_id"] = category_elasticities["cat_id"]
category_elasticities["dept_id"] = category_elasticities["cat_id"].str.replace("CAT_0", "DEPT_0").str[:7]

all_elasticities = pd.concat(
    [global_row, category_elasticities, full_elasticities],
    ignore_index=True,
)

output_path = models_dir / "elasticity_estimates.parquet"
all_elasticities.to_parquet(output_path, index=False)
print(f"Elasticity estimates saved to: {output_path}")
print(f"Rows: {len(all_elasticities)}")
print(f"Levels: {all_elasticities['level'].value_counts().to_dict()}")
"""),
    ]

    return n


# ============================================================================
# Notebook 5: Subsidy Strategy Optimization
# ============================================================================

def build_05_subsidy_optimization() -> nbf.NotebookNode:
    n = nb()

    n.cells = [
        md("""
# Subsidy Strategy Optimization & ROI Analysis

This notebook simulates platform-subsidized discounts and optimizes allocation:

Six strategies are compared:
1. **No Subsidy** — Baseline (no discount)
2. **Uniform Discount** — Same discount for all items
3. **Random Subsidy** — Random discount allocation
4. **Demand-based** — Higher discounts for high-demand items
5. **Elasticity-based** — Higher discounts for more elastic items
6. **ROI-optimized** — Greedy allocation by ROI under budget constraint

For each strategy we compute: subsidy cost, incremental profit, ROI, and budget efficiency.
"""),

        md("## 1. Imports and Setup"),
        code("""\
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("viridis")
plt.rcParams["figure.dpi"] = 120
"""),

        md("## 2. Load Configuration and Data"),
        code("""\
processed_dir = PROJECT_ROOT / "data" / "processed"
models_dir = PROJECT_ROOT / "models"

with open(str(PROJECT_ROOT / "config.yaml"), "r") as f:
    config = yaml.safe_load(f)

subsidy_cfg = config["subsidy"]
discounts = subsidy_cfg["discount_candidates"]
budget_fraction = subsidy_cfg["budget_fraction"]

print(f"Discount candidates: {[f'{d*100:.0f}%' for d in discounts]}")
print(f"Budget fraction: {budget_fraction * 100:.1f}% of baseline GMV")

# Load data
test_df = pd.read_parquet(processed_dir / "test_features.parquet")
test_df["date"] = pd.to_datetime(test_df["date"])

elasticity_df = pd.read_parquet(models_dir / "elasticity_estimates.parquet")
elasticity_df = elasticity_df[elasticity_df["level"].isin(["item", "imputed_from_category"])].copy()

print(f"\\nTest samples: {len(test_df):,}")
print(f"Items with elasticity: {len(elasticity_df)}")
"""),

        md("## 3. Build Item Baselines"),
        code("""\
from src.strategy.subsidy_simulation import build_baseline

baseline = build_baseline(test_df, elasticity_df)

print(f"Items in baseline: {len(baseline)}")
print(f"\\nBaseline Summary:")
print(f"  Total daily GMV:      ${baseline['baseline_gmv'].sum():,.0f}")
print(f"  Total daily profit:   ${baseline['baseline_profit'].sum():,.0f}")
print(f"  Avg price:            ${baseline['avg_price'].mean():.2f}")
print(f"  Avg daily sales:      {baseline['avg_sales'].mean():.1f} units")
print(f"  Avg elasticity:       {baseline['elasticity'].mean():.3f}")
print(f"  Median elasticity:    {baseline['elasticity'].median():.3f}")

# Display baseline head
display(baseline.head())
"""),

        md("## 4. Simulate Single Discount Level"),
        code("""\
from src.strategy.subsidy_simulation import simulate_discount

# Simulate a specific discount
discount_pct = 0.15
sim_15 = simulate_discount(baseline, discount_pct)

print(f"Simulation for {discount_pct*100:.0f}% discount:")
print(f"  Total subsidy cost:        ${sim_15['subsidy_cost'].sum():,.0f}")
print(f"  Total incremental profit:  ${sim_15['incremental_profit'].sum():,.0f}")
print(f"  Overall ROI:               {sim_15['incremental_profit'].sum() / sim_15['subsidy_cost'].sum():.4f}")
print(f"  Items with positive ROI:   {(sim_15['roi'] > 0).sum()} / {len(sim_15)}")

# Show a few items
display(sim_15[["item_id", "cat_id", "avg_price", "new_price", "avg_sales", "new_sales",
                "subsidy_cost", "incremental_profit", "roi"]].head(10))
"""),

        md("## 5. Simulate All Discount Levels"),
        code("""\
from src.strategy.subsidy_simulation import simulate_all_discounts

print(f"Simulating {len(discounts)} discount levels...")
sim_results = simulate_all_discounts(baseline, discounts)
print(f"Simulation complete: {len(sim_results):,} rows ({len(sim_results) // len(discounts)} items x {len(discounts)} discounts)")

# ROI summary by discount level
roi_summary = sim_results.groupby("discount").agg(
    total_subsidy=("subsidy_cost", "sum"),
    total_inc_profit=("incremental_profit", "sum"),
    avg_roi=("roi", "mean"),
    positive_share=("roi", lambda x: (x > 0).mean()),
    n_items=("item_id", "nunique"),
).reset_index()

roi_summary["overall_roi"] = roi_summary["total_inc_profit"] / roi_summary["total_subsidy"].replace(0, np.nan)

print("\\nROI Summary by Discount Level:")
display(roi_summary)
"""),

        md("## 6. ROI Curve by Discount Level"),
        code("""\
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Total subsidy vs discount
ax = axes[0]
ax.plot(roi_summary["discount"] * 100, roi_summary["total_subsidy"] / 1e3, "o-",
        color="steelblue", linewidth=2, markersize=8)
ax.set_xlabel("Discount (%)")
ax.set_ylabel("Total Subsidy Cost ($K)")
ax.set_title("Subsidy Cost vs Discount Level")
ax.grid(True, alpha=0.3)

# Incremental profit vs discount
ax = axes[1]
ax.plot(roi_summary["discount"] * 100, roi_summary["total_inc_profit"] / 1e3, "o-",
        color="darkorange", linewidth=2, markersize=8)
ax.set_xlabel("Discount (%)")
ax.set_ylabel("Incremental Profit ($K)")
ax.set_title("Incremental Profit vs Discount Level")
ax.grid(True, alpha=0.3)

# Overall ROI vs discount
ax = axes[2]
ax.plot(roi_summary["discount"] * 100, roi_summary["overall_roi"], "o-",
        color="seagreen", linewidth=2, markersize=8)
ax.axhline(y=0, color="gray", linestyle="--")
ax.set_xlabel("Discount (%)")
ax.set_ylabel("Overall ROI")
ax.set_title("Overall ROI vs Discount Level")
ax.grid(True, alpha=0.3)

fig.suptitle("Subsidy Simulation — Impact by Discount Level", fontsize=14)
fig.tight_layout()
plt.show()
"""),

        md("## 7. Prepare Matrices for Strategy Optimization"),
        code("""\
from src.strategy.subsidy_simulation import compute_roi_matrix, compute_subsidy_matrix, compute_profit_matrix

roi_matrix = compute_roi_matrix(sim_results)
subsidy_matrix = compute_subsidy_matrix(sim_results)
profit_matrix = compute_profit_matrix(sim_results)

print(f"ROI matrix:      {roi_matrix.shape}")
print(f"Subsidy matrix:  {subsidy_matrix.shape}")
print(f"Profit matrix:   {profit_matrix.shape}")

# Show a snippet of the ROI matrix
discount_cols = [c for c in roi_matrix.columns if isinstance(c, (float, np.floating))]
print(f"\\nROI matrix for first 5 items:")
display(roi_matrix[["item_id", "cat_id"] + discount_cols].head())
"""),

        md("## 8. Run All Six Strategies"),
        code("""\
from src.strategy.policy_optimizer import (
    strategy_no_subsidy,
    strategy_uniform_discount,
    strategy_random_subsidy,
    strategy_demand_based,
    strategy_elasticity_based,
    strategy_roi_optimized,
    compare_strategies,
)

baseline_gmv = baseline["baseline_gmv"].sum()
baseline_profit = baseline["baseline_profit"].sum()
budget = budget_fraction * baseline_gmv

print(f"Baseline GMV:    ${baseline_gmv:,.0f}")
print(f"Baseline Profit: ${baseline_profit:,.0f}")
print(f"Budget:          ${budget:,.0f} ({budget_fraction*100:.1f}% of GMV)")
print(f"Items:           {len(baseline)}")

# Run strategies
strategies = {}

print("\\n[1/6] Strategy: No Subsidy")
strategies["No Subsidy"] = strategy_no_subsidy(roi_matrix, subsidy_matrix, profit_matrix, budget)

print("\\n[2/6] Strategy: Uniform Discount")
strategies["Uniform Discount"] = strategy_uniform_discount(
    roi_matrix, subsidy_matrix, profit_matrix, budget,
    uniform_discount=subsidy_cfg.get("uniform_discount", 0.15),
)

print("\\n[3/6] Strategy: Random Subsidy")
strategies["Random Subsidy"] = strategy_random_subsidy(
    roi_matrix, subsidy_matrix, profit_matrix, budget, seed=42,
)

print("\\n[4/6] Strategy: Demand-based")
strategies["Demand-based"] = strategy_demand_based(
    roi_matrix, subsidy_matrix, profit_matrix, baseline, budget,
)

print("\\n[5/6] Strategy: Elasticity-based")
strategies["Elasticity-based"] = strategy_elasticity_based(
    roi_matrix, subsidy_matrix, profit_matrix, elasticity_df, budget,
)

print("\\n[6/6] Strategy: ROI-optimized")
strategies["ROI-optimized"] = strategy_roi_optimized(
    roi_matrix, subsidy_matrix, profit_matrix, budget,
)

print("\\nAll strategies complete!")
"""),

        md("## 9. Strategy Comparison"),
        code("""\
comparison = compare_strategies(strategies, baseline_gmv, baseline_profit)

# Format for display
display_cols = [
    "strategy", "total_subsidy_cost", "total_incremental_profit",
    "overall_roi", "n_items_subsidized", "n_items_total",
    "profit_change_pct", "avg_discount",
]

print("=" * 70)
print("STRATEGY COMPARISON")
print("=" * 70)
print(f"Budget: ${budget:,.0f} | Baseline Profit: ${baseline_profit:,.0f}\\n")

display(comparison[display_cols].style
    .format({
        "total_subsidy_cost": "${:,.0f}",
        "total_incremental_profit": "${:,.0f}",
        "overall_roi": "{:.4f}",
        "profit_change_pct": "{:.2f}%",
        "avg_discount": "{:.1%}",
    })
    .background_gradient(subset=["total_incremental_profit", "overall_roi"], cmap="YlGn")
    .background_gradient(subset=["total_subsidy_cost"], cmap="YlOrRd"))
"""),

        md("## 10. Strategy Comparison Visualization"),
        code("""\
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
strategy_names = comparison["strategy"].tolist()
colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(strategy_names)))

# Bar 1: Incremental Profit
ax = axes[0, 0]
bars = ax.barh(strategy_names, comparison["total_incremental_profit"], color=colors, edgecolor="white")
ax.set_xlabel("Incremental Profit ($)")
ax.set_title("Incremental Profit by Strategy")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
for bar, val in zip(bars, comparison["total_incremental_profit"]):
    ax.text(bar.get_width() + bar.get_width() * 0.01, bar.get_y() + bar.get_height() / 2,
            f"${val:,.0f}", va="center", fontsize=9)

# Bar 2: Overall ROI
ax = axes[0, 1]
roi_vals = comparison["overall_roi"].fillna(0).values
bars = ax.barh(strategy_names, roi_vals, color=colors, edgecolor="white")
ax.set_xlabel("Overall ROI")
ax.set_title("ROI (Incremental Profit / Subsidy Cost)")
for bar, val in zip(bars, roi_vals):
    if val != 0:
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

# Bar 3: Profit Change %
ax = axes[1, 0]
bars = ax.barh(strategy_names, comparison["profit_change_pct"], color=colors, edgecolor="white")
ax.set_xlabel("Profit Change vs Baseline (%)")
ax.set_title("Profit Impact")
for bar, val in zip(bars, comparison["profit_change_pct"]):
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%", va="center", fontsize=9)

# Bar 4: Items Subsidized
ax = axes[1, 1]
bars = ax.barh(strategy_names, comparison["n_items_subsidized"], color=colors, edgecolor="white")
ax.set_xlabel("Number of Items")
ax.set_title("Items Receiving Subsidy")
for bar, val in zip(bars, comparison["n_items_subsidized"]):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{int(val)}", va="center", fontsize=9)

fig.suptitle("Strategy Comparison — Subsidy ROI Optimization", fontsize=14, y=1.01)
fig.tight_layout()
plt.show()
"""),

        md("## 11. Budget-Profit Efficient Frontier"),
        code("""\
# Build the efficient frontier using ROI-optimized allocation at varying budgets
discount_cols = [c for c in roi_matrix.columns if isinstance(c, (float, np.floating))]

# Collect best discount per item (highest ROI)
all_opps = []
for i in range(len(roi_matrix)):
    for d in discount_cols:
        cost = subsidy_matrix.iloc[i][d]
        if cost > 0:
            all_opps.append({
                "cost": cost,
                "profit": profit_matrix.iloc[i][d],
                "roi": roi_matrix.iloc[i][d],
                "idx": i,
            })

# Best per item by ROI
all_opps.sort(key=lambda x: x["roi"], reverse=True)
seen = set()
best_per_item = []
for opp in all_opps:
    if opp["idx"] not in seen:
        best_per_item.append(opp)
        seen.add(opp["idx"])
best_per_item.sort(key=lambda x: x["roi"], reverse=True)

# Efficient frontier
max_budget = baseline_gmv * 0.15
budget_levels = np.linspace(0, max_budget, 80)
frontier_profits = []
for b in budget_levels:
    cum_cost, cum_profit = 0.0, 0.0
    for opp in best_per_item:
        if cum_cost + opp["cost"] <= b:
            cum_cost += opp["cost"]
            cum_profit += opp["profit"]
    frontier_profits.append(cum_profit)

fig, ax = plt.subplots(figsize=(12, 7))
ax.plot(budget_levels, frontier_profits, color="steelblue", linewidth=2.5, marker="o", markersize=2)
ax.fill_between(budget_levels, 0, frontier_profits, alpha=0.12, color="steelblue")

# Mark the configured budget
config_budget = budget
idx_config = np.argmin(np.abs(budget_levels - config_budget))
config_profit = frontier_profits[idx_config]
ax.axvline(x=config_budget, color="red", linestyle="--", linewidth=1.5,
           label=f"Config Budget ({budget_fraction*100:.0f}% GMV): ${config_budget:,.0f}")
ax.scatter([config_budget], [config_profit], color="red", s=120, zorder=5)
ax.annotate(f"Profit: ${config_profit:,.0f}",
            (config_budget, config_profit),
            textcoords="offset points", xytext=(10, 10), fontsize=10)

# Mark strategy points
strategy_style = {
    "No Subsidy": ("gray", "s"),
    "Uniform Discount": ("darkorange", "D"),
    "Random Subsidy": ("purple", "P"),
    "Demand-based": ("green", "^"),
    "Elasticity-based": ("brown", "v"),
    "ROI-optimized": ("red", "*"),
}
for name, result in strategies.items():
    total_s = result["subsidy_cost"].sum()
    total_p = result["incremental_profit"].sum()
    color, marker = strategy_style.get(name, ("black", "o"))
    ax.scatter([total_s], [total_p], c=color, s=150, marker=marker, zorder=6,
               edgecolors="white", linewidths=1, label=name)

ax.set_xlabel("Subsidy Budget ($)")
ax.set_ylabel("Incremental Profit ($)")
ax.set_title("Efficient Frontier: Budget vs Incremental Profit")
ax.legend(loc="lower right", fontsize=9)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
ax.grid(True, alpha=0.3)

fig.tight_layout()
plt.show()
"""),

        md("## 12. ROI-Optimized Strategy: Detailed Breakdown"),
        code("""\
# Analyze the ROI-optimized strategy in detail
roi_strategy = strategies["ROI-optimized"]
subsidized = roi_strategy[roi_strategy["discount"] > 0]

print(f"ROI-Optimized Strategy Details:")
print(f"  Items subsidized: {len(subsidized)} / {len(roi_strategy)}")
print(f"  Total subsidy:    ${roi_strategy['subsidy_cost'].sum():,.0f}")
print(f"  Avg discount:     {subsidized['discount'].mean():.1%}")
print(f"  Avg ROI:          {subsidized['roi'].mean():.4f}")
print(f"  Median ROI:       {subsidized['roi'].median():.4f}")

# Discount distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
discount_counts = subsidized["discount"].value_counts().sort_index()
ax.bar([f"{d*100:.0f}%" for d in discount_counts.index],
       discount_counts.values, color="steelblue", edgecolor="white")
ax.set_xlabel("Discount Level")
ax.set_ylabel("Number of Items")
ax.set_title("Discount Distribution (ROI-Optimized)")

ax = axes[1]
ax.hist(subsidized["roi"], bins=30, color="seagreen", edgecolor="white", alpha=0.8)
ax.axvline(subsidized["roi"].mean(), color="red", linestyle="--", label=f"Mean: {subsidized['roi'].mean():.4f}")
ax.axvline(subsidized["roi"].median(), color="orange", linestyle="--", label=f"Median: {subsidized['roi'].median():.4f}")
ax.set_xlabel("ROI")
ax.set_ylabel("Number of Items")
ax.set_title("ROI Distribution of Subsidized Items")
ax.legend()

fig.tight_layout()
plt.show()

# Top items by ROI
print("\\nTop 10 Items by ROI:")
display(subsidized.nlargest(10, "roi")[["item_id", "cat_id", "discount", "subsidy_cost", "incremental_profit", "roi"]])
"""),

        md("## 13. Category-Level Strategy Analysis"),
        code("""\
# Analyze which categories benefit most from each strategy
cat_impact = roi_strategy.merge(baseline[["item_id", "cat_id"]], on="item_id", how="left")
cat_summary = cat_impact.groupby("cat_id").agg(
    n_items=("item_id", "nunique"),
    n_subsidized=("discount", lambda x: (x > 0).sum()),
    total_subsidy=("subsidy_cost", "sum"),
    total_inc_profit=("incremental_profit", "sum"),
    avg_roi=("roi", "mean"),
).reset_index()
cat_summary["subsidy_pct"] = 100 * cat_summary["n_subsidized"] / cat_summary["n_items"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
x = range(len(cat_summary))
width = 0.35
ax.bar([i - width/2 for i in x], cat_summary["n_items"], width, label="Total Items", color="steelblue")
ax.bar([i + width/2 for i in x], cat_summary["n_subsidized"], width, label="Subsidized", color="darkorange")
ax.set_xlabel("Category")
ax.set_xticks(x)
ax.set_xticklabels(cat_summary["cat_id"], rotation=45)
ax.set_title("Items Subsidized by Category (ROI-Optimized)")
ax.legend()

ax = axes[1]
ax.bar(cat_summary["cat_id"], cat_summary["total_inc_profit"], color="seagreen", edgecolor="white")
ax.set_xlabel("Category")
ax.set_ylabel("Incremental Profit ($)")
ax.set_title("Incremental Profit by Category (ROI-Optimized)")
ax.tick_params(axis="x", rotation=45)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, p: f"${y:,.0f}"))

fig.tight_layout()
plt.show()

display(cat_summary)
"""),

        md("## 14. Business Recommendations"),
        md("""
### Key Findings

1. **ROI-optimized strategy dominates**: The ROI-optimized greedy allocation consistently produces the highest incremental profit per dollar of subsidy. This strategy targets items where discounts generate the largest demand response relative to cost.

2. **Uniform discounts are inefficient**: Applying the same discount to all items wastes budget on inelastic items where the demand response is small. The uniform strategy has the worst ROI among active strategies.

3. **Elasticity-based targeting works**: The elasticity-based strategy performs well because it channels subsidies toward items most responsive to price changes. It is a simpler heuristic than full ROI optimization but captures much of the benefit.

4. **Demand-based targeting is mediocre**: High-demand items are not necessarily the most elastic, so this strategy sometimes subsidizes items with weak price response.

5. **Random allocation is worse than nothing**: Random subsidy allocation can actually destroy value if many subsidized items have negative ROI.

6. **Diminishing returns**: The efficient frontier shows clear diminishing returns — the first dollars of subsidy generate the highest ROI, and marginal returns decline as the budget increases.

### Recommended Actions

1. **Implement ROI-based targeting**: Use the ROI matrix to identify high-ROI item-discount combinations
2. **Start conservative**: Begin with a small budget (1-2% of GMV) targeting only the highest-ROI items
3. **Monitor and iterate**: Track actual ROI post-implementation and re-estimate elasticities monthly
4. **Category-aware caps**: Set per-category limits to maintain category balance and avoid over-concentration
5. **A/B test**: Validate the DML elasticity estimates with a controlled experiment before full rollout

### Caveats

- DML estimates assume no interference between items (one item's discount doesn't affect another's demand)
- The model uses historical data and assumes elasticities are stable over time
- Competitive response and strategic behavior are not modeled
- Long-term effects (habit formation, reference price effects) are not captured
"""),

        md("## 15. Save Results"),
        code("""\
# Save strategy assignments
for name, result in strategies.items():
    fname = name.lower().replace(" ", "_")
    out_path = processed_dir / f"strategy_{fname}.parquet"
    result.to_parquet(out_path, index=False)
    print(f"  Saved: {out_path}")

# Save comparison
comp_path = PROJECT_ROOT / "reports" / "policy_comparison.csv"
comp_path.parent.mkdir(parents=True, exist_ok=True)
comparison.to_csv(comp_path, index=False)
print(f"  Saved: {comp_path}")

# Save simulation results
sim_path = processed_dir / "simulation_results.parquet"
sim_results.to_parquet(sim_path, index=False)
print(f"  Saved: {sim_path}")

print("\\nAll strategy results saved!")
"""),
    ]

    return n


# ============================================================================
# Write all notebooks
# ============================================================================

def main():
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    builders = {
        "01_eda": ("01_eda.ipynb", build_01_eda),
        "02_feature_engineering": ("02_feature_engineering.ipynb", build_02_feature_engineering),
        "03_demand_forecasting": ("03_demand_forecasting.ipynb", build_03_demand_forecasting),
        "04_price_elasticity_dml": ("04_price_elasticity_dml.ipynb", build_04_price_elasticity_dml),
        "05_subsidy_optimization": ("05_subsidy_optimization.ipynb", build_05_subsidy_optimization),
    }

    for name, (filename, builder) in builders.items():
        path = NOTEBOOKS_DIR / filename
        nb_node = builder()
        nbf.write(nb_node, str(path))
        n_cells = len(nb_node.cells)
        n_md = sum(1 for c in nb_node.cells if c.cell_type == "markdown")
        n_code = sum(1 for c in nb_node.cells if c.cell_type == "code")
        print(f"Created {path} ({n_cells} cells: {n_md} markdown, {n_code} code)")

    print(f"\nAll 5 notebooks created successfully in {NOTEBOOKS_DIR}/")
    print("You can now open them with: jupyter notebook notebooks/")


if __name__ == "__main__":
    main()
