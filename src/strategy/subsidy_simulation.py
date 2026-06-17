"""
Subsidy simulation and ROI calculation.

For each item and each discount candidate, simulates:
- New price, new sales (via elasticity), new GMV
- Subsidy cost, incremental profit, ROI

Business definitions:
- Subsidy cost = discount_pct × original_price × new_sales
  (Platform pays d% of the original price per unit sold)
- Incremental profit = (new_price - cost) × new_sales - (original_price - cost) × original_sales
- ROI = incremental_profit / subsidy_cost
  (How much profit is generated per $1 of subsidy)
- Gross margin = (price - cost) / price
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_elasticities(
    elasticity_path: str = "models/elasticity_estimates.parquet",
    level: str = "item",
) -> pd.DataFrame:
    """
    Load elasticity estimates.

    Args:
        elasticity_path: Path to parquet file
        level: 'global', 'category', or 'item' (default: item for most granular)

    Returns:
        DataFrame with item-level elasticities (item_id, cat_id, elasticity)
    """
    df = pd.read_parquet(elasticity_path)

    if level == "item":
        # Filter to item-level rows only (exclude global and category rows)
        item_rows = df[df["level"] == "item"].copy()
        if len(item_rows) == 0:
            # Fall back to all non-global rows
            item_rows = df[~df["item_id"].str.startswith("GLOBAL")].copy()
        return item_rows

    elif level == "category":
        cat_rows = df[df["level"] == "category"].copy()
        return cat_rows

    else:
        return df


def build_baseline(
    df: pd.DataFrame,
    elasticity_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build baseline sales/price/profit per item using recent data (test period).

    Returns DataFrame with one row per item:
        item_id, cat_id, avg_price, avg_sales, avg_cost, margin,
        baseline_gmv, baseline_profit, elasticity
    """
    # Use the most recent period as baseline
    baseline = df.groupby(["item_id", "cat_id"]).agg(
        avg_price=("price", "mean"),
        avg_sales=("sales", "mean"),
        avg_cost=("cost", "mean"),
        margin=("margin", "first"),
    ).reset_index()

    baseline["baseline_gmv"] = baseline["avg_price"] * baseline["avg_sales"]
    baseline["baseline_profit"] = (baseline["avg_price"] - baseline["avg_cost"]) * baseline["avg_sales"]

    # Merge elasticity
    baseline = baseline.merge(
        elasticity_df[["item_id", "elasticity"]],
        on="item_id",
        how="left",
    )

    # If any items missing elasticity, use median
    median_elas = baseline["elasticity"].median()
    baseline["elasticity"] = baseline["elasticity"].fillna(median_elas)

    return baseline


def simulate_discount(
    baseline: pd.DataFrame,
    discount: float,
) -> pd.DataFrame:
    """
    Simulate the effect of a single discount rate on all items.

    Physics:
        Δp% = -discount  (price decreases by discount%)
        Δq% ≈ elasticity × Δp%  (quantity changes proportionally to elasticity)
        new_price = original_price × (1 - discount)
        new_sales = original_sales × (1 + Δq%)

    Args:
        baseline: Item baseline data
        discount: Discount rate (0.0 to 1.0)

    Returns:
        DataFrame with simulation results
    """
    df = baseline.copy()

    discount_rate = discount

    # Price effect
    df["new_price"] = df["avg_price"] * (1 - discount_rate)

    # Demand effect via elasticity
    delta_p_pct = -discount_rate  # % change in price
    delta_q_pct = df["elasticity"] * delta_p_pct  # % change in quantity
    df["new_sales"] = df["avg_sales"] * (1 + delta_q_pct)
    df["new_sales"] = df["new_sales"].clip(lower=0)  # sales can't be negative

    # GMV
    df["new_gmv"] = df["new_price"] * df["new_sales"]
    df["incremental_gmv"] = df["new_gmv"] - df["baseline_gmv"]

    # Subsidy cost: platform pays discount × original_price per unit
    df["subsidy_per_unit"] = discount_rate * df["avg_price"]
    df["subsidy_cost"] = df["subsidy_per_unit"] * df["new_sales"]

    # Profit
    df["new_profit"] = (df["new_price"] - df["avg_cost"]) * df["new_sales"]
    df["incremental_profit"] = df["new_profit"] - df["baseline_profit"]

    # ROI
    df["roi"] = np.where(
        df["subsidy_cost"] > 0,
        df["incremental_profit"] / df["subsidy_cost"],
        0.0,
    )

    df["discount"] = discount_rate

    return df


def simulate_all_discounts(
    baseline: pd.DataFrame,
    discount_candidates: List[float],
) -> pd.DataFrame:
    """
    Simulate all discount candidates for all items.

    Returns:
        Long-format DataFrame with one row per (item, discount) combination
    """
    all_results = []

    for discount in discount_candidates:
        sim = simulate_discount(baseline, discount)
        all_results.append(sim)

    return pd.concat(all_results, ignore_index=True)


def compute_roi_matrix(simulation_results: pd.DataFrame) -> pd.DataFrame:
    """
    Compute ROI matrix: items × discount candidates.

    Returns pivoted DataFrame: rows=items, columns=discounts, values=ROI
    """
    roi_pivot = simulation_results.pivot_table(
        index=["item_id", "cat_id"],
        columns="discount",
        values="roi",
        aggfunc="first",
    ).reset_index()

    return roi_pivot


def compute_subsidy_matrix(simulation_results: pd.DataFrame) -> pd.DataFrame:
    """
    Compute subsidy cost matrix: items × discount candidates.
    """
    cost_pivot = simulation_results.pivot_table(
        index=["item_id", "cat_id"],
        columns="discount",
        values="subsidy_cost",
        aggfunc="first",
    ).reset_index()

    return cost_pivot


def compute_profit_matrix(simulation_results: pd.DataFrame) -> pd.DataFrame:
    """
    Compute incremental profit matrix: items × discount candidates.
    """
    profit_pivot = simulation_results.pivot_table(
        index=["item_id", "cat_id"],
        columns="discount",
        values="incremental_profit",
        aggfunc="first",
    ).reset_index()

    return profit_pivot


def main():
    """Run subsidy simulation."""
    config = load_config()

    processed_dir = Path(config["data"]["processed_dir"])
    models_dir = Path(config["output"]["models_dir"])

    print("=" * 60)
    print("Subsidy Simulation & ROI Calculation")
    print("=" * 60)

    # Load data
    print("\nLoading test data for baseline...")
    test_df = pd.read_parquet(processed_dir / "test_features.parquet")
    test_df["date"] = pd.to_datetime(test_df["date"])

    print("Loading elasticity estimates...")
    elasticity_df = load_elasticities(
        str(models_dir / "elasticity_estimates.parquet"),
        level="item",
    )
    print(f"  Loaded {len(elasticity_df)} item elasticities")

    # Build baseline
    print("\nBuilding item baselines...")
    baseline = build_baseline(test_df, elasticity_df)
    print(f"  {len(baseline)} items in baseline")

    # Summary stats
    print(f"\nBaseline Summary:")
    print(f"  Total daily GMV:     ${baseline['baseline_gmv'].sum():,.0f}")
    print(f"  Total daily profit:  ${baseline['baseline_profit'].sum():,.0f}")
    print(f"  Avg elasticity:       {baseline['elasticity'].mean():.3f}")
    print(f"  Median elasticity:    {baseline['elasticity'].median():.3f}")

    # Simulate all discounts
    discounts = config["subsidy"]["discount_candidates"]
    print(f"\nSimulating {len(discounts)} discount levels: {[f'{d*100:.0f}%' for d in discounts]}...")

    sim_results = simulate_all_discounts(baseline, discounts)

    # Save simulation results
    sim_path = processed_dir / "simulation_results.parquet"
    sim_results.to_parquet(sim_path, index=False)
    print(f"  Simulation results saved to: {sim_path}")

    # Print ROI summary by discount
    print(f"\nROI Summary by Discount Level:")
    roi_summary = sim_results.groupby("discount").agg(
        total_subsidy=("subsidy_cost", "sum"),
        total_incremental_profit=("incremental_profit", "sum"),
        avg_roi=("roi", "mean"),
        median_roi=("roi", "median"),
        n_positive_roi=("roi", lambda x: (x > 0).sum()),
    ).reset_index()

    for _, row in roi_summary.iterrows():
        print(f"  {row['discount']*100:3.0f}%: "
              f"subsidy=${row['total_subsidy']:,.0f}, "
              f"inc_profit=${row['total_incremental_profit']:,.0f}, "
              f"avg_roi={row['avg_roi']:.3f}, "
              f"positive_items={row['n_positive_roi']}")

    # Save matrices for optimization
    roi_matrix = compute_roi_matrix(sim_results)
    subsidy_matrix = compute_subsidy_matrix(sim_results)
    profit_matrix = compute_profit_matrix(sim_results)

    roi_matrix.to_parquet(processed_dir / "roi_matrix.parquet", index=False)
    subsidy_matrix.to_parquet(processed_dir / "subsidy_matrix.parquet", index=False)
    profit_matrix.to_parquet(processed_dir / "profit_matrix.parquet", index=False)

    print(f"\nMatrices saved to {processed_dir}/")
    print("Subsidy simulation complete!")

    return sim_results


if __name__ == "__main__":
    main()
