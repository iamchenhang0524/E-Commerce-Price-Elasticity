"""
Visualization module for the price elasticity & subsidy ROI project.

Generates at least 5 key figures:
1. Sales trend over time with promo markers
2. Actual vs predicted sales scatter (test set)
3. Price elasticity distribution (histogram by category)
4. Strategy comparison bar chart
5. Budget vs incremental profit curve
"""

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_style(config: Optional[dict] = None):
    """Set up matplotlib style."""
    if config is None:
        config = load_config()
    style = config["viz"].get("style", "seaborn-v0_8-whitegrid")
    try:
        plt.style.use(style)
    except Exception:
        plt.style.use("ggplot")
    sns.set_palette(config["viz"].get("palette", "viridis"))


def get_figures_dir(config: Optional[dict] = None) -> Path:
    """Get and create figures directory."""
    if config is None:
        config = load_config()
    fig_dir = Path(config["viz"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


# ============================================================
# Figure 1: Sales Trend with Promo Markers
# ============================================================

def plot_sales_trend(
    df: pd.DataFrame,
    item_ids: Optional[List[str]] = None,
    n_items: int = 3,
    config: Optional[dict] = None,
    save: bool = True,
):
    """
    Plot sales trend over time with promotion markers for sample items.

    Args:
        df: Feature-engineered DataFrame
        item_ids: Specific items to plot (random if None)
        n_items: Number of items to sample
    """
    if config is None:
        config = load_config()
    setup_style(config)

    # Sample items
    if item_ids is None:
        all_items = df["item_id"].unique()
        item_ids = np.random.default_rng(42).choice(all_items, size=min(n_items, len(all_items)), replace=False)

    df["date"] = pd.to_datetime(df["date"])

    fig, axes = plt.subplots(len(item_ids), 1, figsize=(14, 3.5 * len(item_ids)), sharex=True)
    if len(item_ids) == 1:
        axes = [axes]

    for ax, item_id in zip(axes, item_ids):
        item_df = df[df["item_id"] == item_id].sort_values("date")

        ax.plot(item_df["date"], item_df["sales"], color="steelblue", alpha=0.7, linewidth=0.8, label="Daily Sales")

        # 7-day rolling mean
        ax.plot(item_df["date"], item_df["sales"].rolling(7).mean(),
                color="darkorange", linewidth=1.5, label="7-day MA")

        # Mark promo periods
        promo_mask = item_df["is_promo"] > 0
        promo_dates = item_df.loc[promo_mask, "date"]
        promo_sales = item_df.loc[promo_mask, "sales"]
        ax.scatter(promo_dates, promo_sales, color="red", s=10, alpha=0.6, label="Promo Day")

        ax.set_ylabel("Sales (units)")
        ax.set_title(f"Sales Trend — {item_id}")
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Date")
    fig.tight_layout()

    if save:
        fig_dir = get_figures_dir(config)
        fig.savefig(fig_dir / "01_sales_trend.png", dpi=config["viz"]["dpi"], bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: 01_sales_trend.png")
    else:
        return fig


# ============================================================
# Figure 2: Actual vs Predicted Sales
# ============================================================

def plot_actual_vs_predicted(
    pred_df: pd.DataFrame,
    config: Optional[dict] = None,
    save: bool = True,
):
    """
    Scatter plot of actual vs predicted sales.

    Args:
        pred_df: DataFrame with 'sales' (actual) and 'sales_pred' columns
    """
    if config is None:
        config = load_config()
    setup_style(config)

    # Handle different column naming conventions
    if "sales" in pred_df.columns and "sales_pred" in pred_df.columns:
        y_true_col, y_pred_col = "sales", "sales_pred"
    elif "actual_sales" in pred_df.columns and "pred_sales" in pred_df.columns:
        y_true_col, y_pred_col = "actual_sales", "pred_sales"
    else:
        # Try to find matching columns
        y_cols = [c for c in pred_df.columns if "actual" in c.lower() or c == "sales"]
        p_cols = [c for c in pred_df.columns if "pred" in c.lower() or c == "sales_pred"]
        if y_cols and p_cols:
            y_true_col, y_pred_col = y_cols[0], p_cols[0]
        else:
            print("  ⚠ Could not identify actual/predicted columns, skipping Figure 2")
            return

    # Sample for scatter (too many points is slow)
    n_sample = min(5000, len(pred_df))
    sample = pred_df.sample(n=n_sample, random_state=42)

    y_true = sample[y_true_col].values
    y_pred = sample[y_pred_col].values

    # Compute metrics
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Scatter
    ax = axes[0]
    max_val = max(y_true.max(), y_pred.max())
    ax.scatter(y_true, y_pred, alpha=0.3, s=8, color="steelblue", edgecolors="none")
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Perfect Prediction")
    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")
    ax.set_title("Actual vs Predicted Sales (Test Set)")
    ax.legend()
    ax.set_xlim(0, max_val * 1.05)
    ax.set_ylim(0, max_val * 1.05)

    # Add metrics text
    textstr = f"MAE = {mae:.2f}\nRMSE = {rmse:.2f}\n$R^2$ = {r2:.3f}"
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    # Residuals
    ax = axes[1]
    residuals = y_true - y_pred
    ax.scatter(y_pred, residuals, alpha=0.3, s=8, color="darkorange", edgecolors="none")
    ax.axhline(y=0, color="red", linestyle="--", linewidth=2)
    ax.set_xlabel("Predicted Sales")
    ax.set_ylabel("Residuals (Actual - Predicted)")
    ax.set_title("Residual Plot")

    fig.tight_layout()

    if save:
        fig_dir = get_figures_dir(config)
        fig.savefig(fig_dir / "02_actual_vs_predicted.png", dpi=config["viz"]["dpi"], bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: 02_actual_vs_predicted.png")
    else:
        return fig


# ============================================================
# Figure 3: Price Elasticity Distribution by Category
# ============================================================

def plot_elasticity_distribution(
    elasticity_df: pd.DataFrame,
    config: Optional[dict] = None,
    save: bool = True,
):
    """
    Histogram of price elasticity by category.

    Args:
        elasticity_df: DataFrame with 'cat_id' and 'elasticity' columns
    """
    if config is None:
        config = load_config()
    setup_style(config)

    # Filter to item-level only
    df = elasticity_df[elasticity_df["level"].isin(["item", "imputed_from_category"])].copy()

    if len(df) == 0:
        df = elasticity_df[~elasticity_df["item_id"].str.startswith("GLOBAL")].copy()

    categories = sorted(df["cat_id"].unique())
    n_cats = len(categories)

    n_cols = min(3, n_cats)
    n_rows = (n_cats + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    if n_rows * n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    colors = sns.color_palette("viridis", n_cats)

    for idx, cat_id in enumerate(categories):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]

        cat_data = df[df["cat_id"] == cat_id]["elasticity"]
        ax.hist(cat_data, bins=30, color=colors[idx], edgecolor="white", alpha=0.8)
        ax.axvline(x=cat_data.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean: {cat_data.mean():.3f}")
        ax.axvline(x=cat_data.median(), color="orange", linestyle="--", linewidth=2, label=f"Median: {cat_data.median():.3f}")
        ax.set_xlabel("Price Elasticity")
        ax.set_ylabel("Count")
        ax.set_title(f"{cat_id} (n={len(cat_data)})")
        ax.legend(fontsize=7)

    # Hide empty subplots
    for idx in range(n_cats, n_rows * n_cols):
        row, col = idx // n_cols, idx % n_cols
        axes[row, col].set_visible(False)

    fig.suptitle("Price Elasticity Distribution by Category", fontsize=14, y=1.01)
    fig.tight_layout()

    if save:
        fig_dir = get_figures_dir(config)
        fig.savefig(fig_dir / "03_elasticity_distribution.png", dpi=config["viz"]["dpi"], bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: 03_elasticity_distribution.png")
    else:
        return fig


# ============================================================
# Figure 4: Strategy Comparison Bar Chart
# ============================================================

def plot_strategy_comparison(
    comparison_df: pd.DataFrame,
    config: Optional[dict] = None,
    save: bool = True,
):
    """
    Bar chart comparing strategies across key metrics.

    Args:
        comparison_df: DataFrame from policy_optimizer.compare_strategies()
    """
    if config is None:
        config = load_config()
    setup_style(config)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    strategies = comparison_df["strategy"].tolist()
    colors = sns.color_palette("viridis", len(strategies))

    # Bar 1: Incremental Profit
    ax = axes[0, 0]
    bars = ax.barh(strategies, comparison_df["total_incremental_profit"], color=colors, edgecolor="white")
    ax.set_xlabel("Incremental Profit ($)")
    ax.set_title("Incremental Profit by Strategy")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    # Add value labels
    for bar, val in zip(bars, comparison_df["total_incremental_profit"]):
        ax.text(bar.get_width() + bar.get_width() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"${val:,.0f}", va="center", fontsize=9)

    # Bar 2: Overall ROI
    ax = axes[0, 1]
    roi_vals = comparison_df["overall_roi"].fillna(0).values
    bars = ax.barh(strategies, roi_vals, color=colors, edgecolor="white")
    ax.set_xlabel("Overall ROI")
    ax.set_title("ROI by Strategy (Incremental Profit / Subsidy Cost)")
    for bar, val in zip(bars, roi_vals):
        if val != 0:
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=9)

    # Bar 3: Profit Change %
    ax = axes[1, 0]
    bars = ax.barh(strategies, comparison_df["profit_change_pct"], color=colors, edgecolor="white")
    ax.set_xlabel("Profit Change (%)")
    ax.set_title("Profit Change vs Baseline (%)")
    for bar, val in zip(bars, comparison_df["profit_change_pct"]):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}%", va="center", fontsize=9)

    # Bar 4: Items Subsidized
    ax = axes[1, 1]
    bars = ax.barh(strategies, comparison_df["n_items_subsidized"], color=colors, edgecolor="white")
    ax.set_xlabel("Number of Items Subsidized")
    ax.set_title("Items Receiving Subsidy")
    for bar, val in zip(bars, comparison_df["n_items_subsidized"]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{int(val)}", va="center", fontsize=9)

    fig.suptitle("Strategy Comparison — Subsidy ROI Optimization", fontsize=14, y=1.02)
    fig.tight_layout()

    if save:
        fig_dir = get_figures_dir(config)
        fig.savefig(fig_dir / "04_strategy_comparison.png", dpi=config["viz"]["dpi"], bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: 04_strategy_comparison.png")
    else:
        return fig


# ============================================================
# Figure 5: Budget vs Incremental Profit Curve
# ============================================================

def plot_budget_profit_curve(
    roi_matrix: pd.DataFrame,
    subsidy_matrix: pd.DataFrame,
    profit_matrix: pd.DataFrame,
    baseline_gmv: float,
    config: Optional[dict] = None,
    save: bool = True,
):
    """
    Plot the efficient frontier: budget vs incremental profit.

    Uses the ROI-optimized allocation at different budget levels.
    """
    if config is None:
        config = load_config()
    setup_style(config)

    discount_cols = [c for c in roi_matrix.columns if isinstance(c, (float, np.floating))]

    # For each item, sort discounts by descending ROI
    all_opportunities = []

    n_items = len(roi_matrix)
    for i in range(n_items):
        for d in discount_cols:
            roi_val = roi_matrix.iloc[i][d]
            cost_val = subsidy_matrix.iloc[i][d]
            profit_val = profit_matrix.iloc[i][d]
            if cost_val > 0:  # only consider non-zero cost entries
                all_opportunities.append({
                    "cost": cost_val,
                    "profit": profit_val,
                    "roi": roi_val,
                    "item_idx": i,
                    "discount": d,
                })

    # Sort by ROI descending
    all_opportunities.sort(key=lambda x: x["roi"], reverse=True)

    # Filter to best discount per item
    seen_items = set()
    best_per_item = []
    for opp in all_opportunities:
        if opp["item_idx"] not in seen_items:
            best_per_item.append(opp)
            seen_items.add(opp["item_idx"])

    # Sort again by ROI
    best_per_item.sort(key=lambda x: x["roi"], reverse=True)

    # Generate efficient frontier
    budget_levels = np.linspace(0, baseline_gmv * 0.15, 50)
    profits = []

    for b in budget_levels:
        cum_cost = 0.0
        cum_profit = 0.0
        for opp in best_per_item:
            if cum_cost + opp["cost"] <= b:
                cum_cost += opp["cost"]
                cum_profit += opp["profit"]
        profits.append(cum_profit)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(budget_levels, profits, color="steelblue", linewidth=2.5, marker="o", markersize=3)
    ax.fill_between(budget_levels, 0, profits, alpha=0.15, color="steelblue")

    # Mark the configured budget
    budget_fraction = config["subsidy"]["budget_fraction"]
    config_budget = budget_fraction * baseline_gmv
    config_profit = profits[np.argmin(np.abs(budget_levels - config_budget))]
    ax.axvline(x=config_budget, color="red", linestyle="--", linewidth=1.5,
               label=f"Config Budget ({budget_fraction*100:.1f}% GMV): ${config_budget:,.0f}")
    ax.scatter([config_budget], [config_profit], color="red", s=80, zorder=5)

    ax.set_xlabel("Subsidy Budget ($)")
    ax.set_ylabel("Incremental Profit ($)")
    ax.set_title("Efficient Frontier: Budget vs Incremental Profit (ROI-Optimized)")
    ax.legend()
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    if save:
        fig_dir = get_figures_dir(config)
        fig.savefig(fig_dir / "05_budget_profit_curve.png", dpi=config["viz"]["dpi"], bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: 05_budget_profit_curve.png")
    else:
        return fig


# ============================================================
# Bonus Figure: Feature Importance
# ============================================================

def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 20,
    config: Optional[dict] = None,
    save: bool = True,
):
    """
    Plot top N feature importances from LightGBM.

    Args:
        importance_df: DataFrame with 'feature' and 'importance' columns
    """
    if config is None:
        config = load_config()
    setup_style(config)

    df = importance_df.head(top_n).copy()
    df = df.sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = sns.color_palette("viridis", len(df))
    ax.barh(df["feature"], df["importance"], color=colors, edgecolor="white")
    ax.set_xlabel("Importance (gain)")
    ax.set_title(f"Top {top_n} Feature Importances — LightGBM Demand Model")

    fig.tight_layout()

    if save:
        fig_dir = get_figures_dir(config)
        fig.savefig(fig_dir / "06_feature_importance.png", dpi=config["viz"]["dpi"], bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: 06_feature_importance.png")
    else:
        return fig


# ============================================================
# Main: Generate all figures
# ============================================================

def main():
    """Generate all visualization figures."""
    config = load_config()
    setup_style(config)

    processed_dir = Path(config["data"]["processed_dir"])
    models_dir = Path(config["output"]["models_dir"])
    reports_dir = Path(config["output"]["reports_dir"])

    print("=" * 60)
    print("Generating Visualizations")
    print("=" * 60)

    # Load data
    test_df = pd.read_parquet(processed_dir / "test_features.parquet")
    test_df["date"] = pd.to_datetime(test_df["date"])

    try:
        pred_df = pd.read_parquet(processed_dir / "test_predictions.parquet")
    except Exception:
        pred_df = None
        print("  ⚠ No predictions file found, skipping Figure 2")

    try:
        elasticity_df = pd.read_parquet(models_dir / "elasticity_estimates.parquet")
    except Exception:
        elasticity_df = None
        print("  ⚠ No elasticity file found, skipping Figure 3")

    try:
        comparison_df = pd.read_csv(reports_dir / "policy_comparison.csv")
    except Exception:
        comparison_df = None
        print("  ⚠ No policy comparison file found, skipping Figure 4")

    try:
        importance_df = pd.read_csv(reports_dir / "feature_importance.csv")
    except Exception:
        # Try alternative location
        try:
            importance_df = pd.read_csv(processed_dir / "feature_importance.csv")
        except Exception:
            importance_df = None

    # Generate figures
    print("\n--- Figure 1: Sales Trend ---")
    plot_sales_trend(test_df, config=config)

    if pred_df is not None:
        print("\n--- Figure 2: Actual vs Predicted ---")
        plot_actual_vs_predicted(pred_df, config=config)

    if elasticity_df is not None:
        print("\n--- Figure 3: Elasticity Distribution ---")
        plot_elasticity_distribution(elasticity_df, config=config)

    if comparison_df is not None:
        print("\n--- Figure 4: Strategy Comparison ---")
        plot_strategy_comparison(comparison_df, config=config)

    # Figure 5 needs matrices
    try:
        roi_matrix = pd.read_parquet(processed_dir / "roi_matrix.parquet")
        subsidy_matrix = pd.read_parquet(processed_dir / "subsidy_matrix.parquet")
        profit_matrix = pd.read_parquet(processed_dir / "profit_matrix.parquet")

        from src.strategy.subsidy_simulation import load_elasticities, build_baseline
        elas_df = load_elasticities(str(models_dir / "elasticity_estimates.parquet"), level="item")
        baseline = build_baseline(test_df, elas_df)
        baseline_gmv = baseline["baseline_gmv"].sum()

        print("\n--- Figure 5: Budget-Profit Curve ---")
        plot_budget_profit_curve(roi_matrix, subsidy_matrix, profit_matrix, baseline_gmv, config=config)
    except Exception as e:
        print(f"  ⚠ Skipping Figure 5: {e}")

    if importance_df is not None:
        print("\n--- Bonus: Feature Importance ---")
        plot_feature_importance(importance_df, config=config)

    print(f"\nAll figures saved to: {config['viz']['figures_dir']}/")


if __name__ == "__main__":
    main()
