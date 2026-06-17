"""
Strategy optimization under budget constraint.

Compares 6 strategies:
1. No Subsidy — baseline
2. Uniform Discount — same discount for all items
3. Random Subsidy — random discount per item
4. Demand-based — higher discount for high-demand items
5. Elasticity-based — higher discount for more elastic items
6. ROI-optimized — greedy allocation by ROI under budget constraint

Constraint: Each item gets at most 1 discount action.
Budget: Configurable fraction of total baseline GMV.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import yaml
import warnings


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_matrices(processed_dir: str = "data/processed") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load ROI, subsidy cost, and profit matrices.

    Normalizes discount column names to float for consistent access.

    Returns:
        roi_matrix, subsidy_matrix, profit_matrix
    """
    pdir = Path(processed_dir)

    def _normalize_cols(df):
        """Convert discount column names to float."""
        new_cols = {}
        for c in df.columns:
            if c not in ("item_id", "cat_id", "dept_id"):
                try:
                    new_cols[c] = float(c)
                except (ValueError, TypeError):
                    pass
        if new_cols:
            df = df.rename(columns=new_cols)
        return df

    roi = _normalize_cols(pd.read_parquet(pdir / "roi_matrix.parquet"))
    subsidy = _normalize_cols(pd.read_parquet(pdir / "subsidy_matrix.parquet"))
    profit = _normalize_cols(pd.read_parquet(pdir / "profit_matrix.parquet"))
    return roi, subsidy, profit


def get_discount_cols(df: pd.DataFrame) -> List[float]:
    """Extract discount column names from pivot table."""
    exclude = {"item_id", "cat_id", "dept_id", "index", "level_0"}
    return sorted([c for c in df.columns if c not in exclude and isinstance(c, (int, float, np.floating, np.integer))])


# ============================================================
# Strategy Implementations
# ============================================================

def strategy_no_subsidy(
    roi_matrix: pd.DataFrame,
    subsidy_matrix: pd.DataFrame,
    profit_matrix: pd.DataFrame,
    budget: float,
) -> pd.DataFrame:
    """
    Strategy 1: No subsidy — all items keep original price (0% discount).
    """
    result = roi_matrix[["item_id", "cat_id"]].copy()
    result["discount"] = 0.0
    result["subsidy_cost"] = 0.0
    result["incremental_profit"] = 0.0
    result["roi"] = 0.0

    total_subsidy = 0.0
    total_inc_profit = 0.0
    print(f"  [No Subsidy] Total subsidy: ${total_subsidy:,.0f}, "
          f"Incremental profit: ${total_inc_profit:,.0f}")

    return result


def strategy_uniform_discount(
    roi_matrix: pd.DataFrame,
    subsidy_matrix: pd.DataFrame,
    profit_matrix: pd.DataFrame,
    budget: float,
    uniform_discount: float = 0.15,
) -> pd.DataFrame:
    """
    Strategy 2: Apply the same discount to all items.
    """
    discount_cols = get_discount_cols(roi_matrix)

    # Find closest available discount
    closest = min(discount_cols, key=lambda x: abs(x - uniform_discount))

    result = roi_matrix[["item_id", "cat_id"]].copy()
    result["discount"] = closest
    result["subsidy_cost"] = subsidy_matrix[closest]
    result["incremental_profit"] = profit_matrix[closest]
    result["roi"] = roi_matrix[closest]

    total_subsidy = result["subsidy_cost"].sum()
    total_inc_profit = result["incremental_profit"].sum()
    print(f"  [Uniform {closest*100:.0f}%] Total subsidy: ${total_subsidy:,.0f}, "
          f"Incremental profit: ${total_inc_profit:,.0f}")

    return result


def strategy_random_subsidy(
    roi_matrix: pd.DataFrame,
    subsidy_matrix: pd.DataFrame,
    profit_matrix: pd.DataFrame,
    budget: float,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Strategy 3: Randomly assign discounts to items within budget.
    """
    rng = np.random.default_rng(seed)
    discount_cols = get_discount_cols(roi_matrix)
    n_items = len(roi_matrix)

    result = roi_matrix[["item_id", "cat_id"]].copy()

    # Randomly assign discounts, tracking budget
    assigned_discounts = []
    assigned_subsidies = []
    assigned_profits = []
    assigned_rois = []

    total_subsidy = 0.0

    for i in range(n_items):
        # Pick a random discount
        d = rng.choice(discount_cols)
        cost = subsidy_matrix.iloc[i][d]

        if total_subsidy + cost > budget and d > 0:
            # Can't afford — use 0% discount
            d = 0.0
            cost = 0.0
            inc_profit = 0.0
            item_roi = 0.0
        else:
            inc_profit = profit_matrix.iloc[i][d]
            item_roi = roi_matrix.iloc[i][d]

        assigned_discounts.append(d)
        assigned_subsidies.append(cost)
        assigned_profits.append(inc_profit)
        assigned_rois.append(item_roi)
        total_subsidy += cost

    result["discount"] = assigned_discounts
    result["subsidy_cost"] = assigned_subsidies
    result["incremental_profit"] = assigned_profits
    result["roi"] = assigned_rois

    total_inc_profit = result["incremental_profit"].sum()
    print(f"  [Random] Total subsidy: ${total_subsidy:,.0f}, "
          f"Incremental profit: ${total_inc_profit:,.0f}")

    return result


def strategy_demand_based(
    roi_matrix: pd.DataFrame,
    subsidy_matrix: pd.DataFrame,
    profit_matrix: pd.DataFrame,
    baseline: pd.DataFrame,
    budget: float,
) -> pd.DataFrame:
    """
    Strategy 4: Higher demand items get higher discounts.

    Items sorted by baseline sales. Top items get largest discount,
    descending down the demand rank.
    """
    discount_cols = sorted(get_discount_cols(roi_matrix), reverse=True)
    n_items = len(roi_matrix)

    # Merge with baseline to get demand info
    result = roi_matrix[["item_id", "cat_id"]].copy()
    result = result.merge(baseline[["item_id", "avg_sales"]], on="item_id", how="left")
    result["avg_sales"] = result["avg_sales"].fillna(0)

    # Sort by demand (descending) — high demand gets high discount
    result = result.sort_values("avg_sales", ascending=False).reset_index(drop=True)

    # Assign discounts in tiers
    n_tiers = len(discount_cols)
    tier_size = max(1, n_items // n_tiers)

    assigned_discounts = [0.0] * n_items
    assigned_subsidies = [0.0] * n_items
    assigned_profits = [0.0] * n_items
    assigned_rois = [0.0] * n_items

    total_subsidy = 0.0

    for i in range(n_items):
        tier = min(i // tier_size, n_tiers - 1)
        d = discount_cols[tier]
        cost = subsidy_matrix.loc[subsidy_matrix["item_id"] == result.iloc[i]["item_id"], d]

        if len(cost) > 0:
            cost_val = cost.values[0]
        else:
            cost_val = 0.0

        if total_subsidy + cost_val > budget and d > 0:
            d = 0.0
            cost_val = 0.0

        if d > 0:
            profit_val = profit_matrix.loc[profit_matrix["item_id"] == result.iloc[i]["item_id"], d]
            roi_val = roi_matrix.loc[roi_matrix["item_id"] == result.iloc[i]["item_id"], d]
            profit_val = profit_val.values[0] if len(profit_val) > 0 else 0.0
            roi_val = roi_val.values[0] if len(roi_val) > 0 else 0.0
        else:
            profit_val = 0.0
            roi_val = 0.0

        assigned_discounts[i] = d
        assigned_subsidies[i] = cost_val
        assigned_profits[i] = profit_val
        assigned_rois[i] = roi_val
        total_subsidy += cost_val

    result["discount"] = assigned_discounts
    result["subsidy_cost"] = assigned_subsidies
    result["incremental_profit"] = assigned_profits
    result["roi"] = assigned_rois

    total_inc_profit = result["incremental_profit"].sum()
    print(f"  [Demand-based] Total subsidy: ${total_subsidy:,.0f}, "
          f"Incremental profit: ${total_inc_profit:,.0f}")

    return result


def strategy_elasticity_based(
    roi_matrix: pd.DataFrame,
    subsidy_matrix: pd.DataFrame,
    profit_matrix: pd.DataFrame,
    elasticity_df: pd.DataFrame,
    budget: float,
) -> pd.DataFrame:
    """
    Strategy 5: More elastic items get higher discounts.

    Items sorted by |elasticity| (descending). Most elastic gets largest discount.
    """
    discount_cols = sorted(get_discount_cols(roi_matrix), reverse=True)
    n_items = len(roi_matrix)

    result = roi_matrix[["item_id", "cat_id"]].copy()
    result = result.merge(elasticity_df[["item_id", "elasticity"]], on="item_id", how="left")
    result["abs_elasticity"] = result["elasticity"].abs()
    result["abs_elasticity"] = result["abs_elasticity"].fillna(0)

    # Sort by |elasticity| (descending)
    result = result.sort_values("abs_elasticity", ascending=False).reset_index(drop=True)

    n_tiers = len(discount_cols)
    tier_size = max(1, n_items // n_tiers)

    assigned_discounts = [0.0] * n_items
    assigned_subsidies = [0.0] * n_items
    assigned_profits = [0.0] * n_items
    assigned_rois = [0.0] * n_items

    total_subsidy = 0.0

    for i in range(n_items):
        tier = min(i // tier_size, n_tiers - 1)
        d = discount_cols[tier]
        item_id = result.iloc[i]["item_id"]
        cost = subsidy_matrix.loc[subsidy_matrix["item_id"] == item_id, d]

        if len(cost) > 0:
            cost_val = cost.values[0]
        else:
            cost_val = 0.0

        if total_subsidy + cost_val > budget and d > 0:
            d = 0.0
            cost_val = 0.0

        if d > 0:
            profit_val = profit_matrix.loc[profit_matrix["item_id"] == item_id, d]
            roi_val = roi_matrix.loc[roi_matrix["item_id"] == item_id, d]
            profit_val = profit_val.values[0] if len(profit_val) > 0 else 0.0
            roi_val = roi_val.values[0] if len(roi_val) > 0 else 0.0
        else:
            profit_val = 0.0
            roi_val = 0.0

        assigned_discounts[i] = d
        assigned_subsidies[i] = cost_val
        assigned_profits[i] = profit_val
        assigned_rois[i] = roi_val
        total_subsidy += cost_val

    result["discount"] = assigned_discounts
    result["subsidy_cost"] = assigned_subsidies
    result["incremental_profit"] = assigned_profits
    result["roi"] = assigned_rois

    total_inc_profit = result["incremental_profit"].sum()
    print(f"  [Elasticity-based] Total subsidy: ${total_subsidy:,.0f}, "
          f"Incremental profit: ${total_inc_profit:,.0f}")

    return result


def strategy_roi_optimized(
    roi_matrix: pd.DataFrame,
    subsidy_matrix: pd.DataFrame,
    profit_matrix: pd.DataFrame,
    budget: float,
) -> pd.DataFrame:
    """
    Strategy 6: ROI-optimized greedy allocation.

    For each item, find the discount that maximizes (incremental_profit - subsidy_cost)
    per unit of subsidy. Then greedily allocate budget to items with highest ROI
    until budget is exhausted.

    This is effectively a fractional knapsack where each item gets its best discount
    (the one with highest ROI among options that fit the budget).
    """
    discount_cols = get_discount_cols(roi_matrix)
    n_items = len(roi_matrix)

    # For each item, find the best discount (highest ROI)
    result = roi_matrix[["item_id", "cat_id"]].copy()

    best_discounts = []
    best_subsidies = []
    best_profits = []
    best_rois = []

    for i in range(n_items):
        item_id = result.iloc[i]["item_id"]
        item_id_match = roi_matrix.iloc[i]["item_id"]

        best_d = 0.0
        best_roi = -np.inf
        best_cost = 0.0
        best_profit = 0.0

        for d in discount_cols:
            roi_val = roi_matrix.iloc[i][d]
            cost_val = subsidy_matrix.iloc[i][d]
            profit_val = profit_matrix.iloc[i][d]

            # Pick the discount with highest ROI (could also use profit - cost)
            if roi_val > best_roi:
                best_roi = roi_val
                best_d = d
                best_cost = cost_val
                best_profit = profit_val

        best_discounts.append(best_d)
        best_subsidies.append(best_cost)
        best_profits.append(best_profit)
        best_rois.append(best_roi)

    result["best_discount"] = best_discounts
    result["best_subsidy_cost"] = best_subsidies
    result["best_incremental_profit"] = best_profits
    result["best_roi"] = best_rois

    # Sort items by ROI (descending) — greedy allocation
    result = result.sort_values("best_roi", ascending=False).reset_index(drop=True)

    assigned_discounts = []
    assigned_subsidies = []
    assigned_profits = []
    assigned_rois = []

    total_subsidy = 0.0

    for i in range(n_items):
        d = result.iloc[i]["best_discount"]
        cost = result.iloc[i]["best_subsidy_cost"]
        profit = result.iloc[i]["best_incremental_profit"]
        roi = result.iloc[i]["best_roi"]

        if d <= 0 or cost <= 0:
            # Not worth subsidizing
            assigned_discounts.append(0.0)
            assigned_subsidies.append(0.0)
            assigned_profits.append(0.0)
            assigned_rois.append(0.0)
        elif total_subsidy + cost <= budget:
            assigned_discounts.append(d)
            assigned_subsidies.append(cost)
            assigned_profits.append(profit)
            assigned_rois.append(roi)
            total_subsidy += cost
        else:
            # Budget exhausted, no subsidy for remaining items
            assigned_discounts.append(0.0)
            assigned_subsidies.append(0.0)
            assigned_profits.append(0.0)
            assigned_rois.append(0.0)

    result["discount"] = assigned_discounts
    result["subsidy_cost"] = assigned_subsidies
    result["incremental_profit"] = assigned_profits
    result["roi"] = assigned_rois

    n_subsidized = sum(1 for d in assigned_discounts if d > 0)
    total_inc_profit = result["incremental_profit"].sum()
    avg_roi = result[result["roi"] != 0]["roi"].mean() if n_subsidized > 0 else 0

    print(f"  [ROI-optimized] Items subsidized: {n_subsidized}/{n_items}, "
          f"Total subsidy: ${total_subsidy:,.0f}, "
          f"Incremental profit: ${total_inc_profit:,.0f}, "
          f"Avg ROI: {avg_roi:.3f}")

    return result


# ============================================================
# Strategy Comparison
# ============================================================

def compare_strategies(
    strategies: Dict[str, pd.DataFrame],
    baseline_gmv: float,
    baseline_profit: float,
) -> pd.DataFrame:
    """
    Compare all strategies side by side.

    Args:
        strategies: dict mapping strategy name to result DataFrame
        baseline_gmv: Total baseline GMV
        baseline_profit: Total baseline profit

    Returns:
        Comparison DataFrame
    """
    comparison = []

    for name, result in strategies.items():
        total_subsidy = result["subsidy_cost"].sum()
        total_inc_profit = result["incremental_profit"].sum()
        total_inc_gmv = total_subsidy + total_inc_profit  # approximate
        n_subsidized = (result["discount"] > 0).sum()
        avg_discount = result.loc[result["discount"] > 0, "discount"].mean()
        if pd.isna(avg_discount):
            avg_discount = 0.0

        # Overall ROI
        overall_roi = total_inc_profit / total_subsidy if total_subsidy > 0 else 0.0

        comparison.append({
            "strategy": name,
            "total_subsidy_cost": total_subsidy,
            "total_incremental_profit": total_inc_profit,
            "total_incremental_gmv": total_inc_gmv,
            "budget_utilization_pct": 100 * total_subsidy / (total_subsidy + max(baseline_gmv * 0.001, 0.01)),
            "overall_roi": overall_roi,
            "n_items_subsidized": int(n_subsidized),
            "n_items_total": len(result),
            "avg_discount": avg_discount,
            "profit_change_pct": 100 * total_inc_profit / max(baseline_profit, 1),
        })

    return pd.DataFrame(comparison)


def main():
    """Run strategy optimization and comparison."""
    config = load_config()
    processed_dir = Path(config["data"]["processed_dir"])
    reports_dir = Path(config["output"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Strategy Optimization & Policy Comparison")
    print("=" * 60)

    # Load matrices
    print("\nLoading simulation matrices...")
    roi_matrix, subsidy_matrix, profit_matrix = load_matrices(str(processed_dir))

    # Load baseline data and elasticities
    test_df = pd.read_parquet(processed_dir / "test_features.parquet")
    test_df["date"] = pd.to_datetime(test_df["date"])
    elasticity_df = pd.read_parquet(Path(config["output"]["models_dir"]) / "elasticity_estimates.parquet")
    elasticity_df = elasticity_df[elasticity_df["level"] == "item"].copy()

    # Build baseline
    from src.strategy.subsidy_simulation import build_baseline
    baseline = build_baseline(test_df, elasticity_df)

    baseline_gmv = baseline["baseline_gmv"].sum()
    baseline_profit = baseline["baseline_profit"].sum()

    # Budget
    budget_fraction = config["subsidy"]["budget_fraction"]
    budget = budget_fraction * baseline_gmv

    print(f"\nBaseline GMV:      ${baseline_gmv:,.0f}")
    print(f"Baseline Profit:   ${baseline_profit:,.0f}")
    print(f"Budget ({budget_fraction*100:.1f}% GMV): ${budget:,.0f}")
    print(f"Items:             {len(baseline)}")

    # Run all strategies
    print("\n--- Running Strategies ---")
    strategies = {}

    print("\n[1/6] No Subsidy")
    strategies["No Subsidy"] = strategy_no_subsidy(
        roi_matrix, subsidy_matrix, profit_matrix, budget
    )

    print("\n[2/6] Uniform Discount")
    strategies["Uniform Discount"] = strategy_uniform_discount(
        roi_matrix, subsidy_matrix, profit_matrix, budget,
        uniform_discount=config["subsidy"]["uniform_discount"],
    )

    print("\n[3/6] Random Subsidy")
    strategies["Random Subsidy"] = strategy_random_subsidy(
        roi_matrix, subsidy_matrix, profit_matrix, budget,
        seed=42,
    )

    print("\n[4/6] Demand-based")
    strategies["Demand-based"] = strategy_demand_based(
        roi_matrix, subsidy_matrix, profit_matrix, baseline, budget,
    )

    print("\n[5/6] Elasticity-based")
    strategies["Elasticity-based"] = strategy_elasticity_based(
        roi_matrix, subsidy_matrix, profit_matrix, elasticity_df, budget,
    )

    print("\n[6/6] ROI-optimized")
    strategies["ROI-optimized"] = strategy_roi_optimized(
        roi_matrix, subsidy_matrix, profit_matrix, budget,
    )

    # Compare
    print("\n" + "=" * 60)
    print("STRATEGY COMPARISON")
    print("=" * 60)

    comparison = compare_strategies(strategies, baseline_gmv, baseline_profit)

    # Format for display
    display_cols = {
        "strategy": "Strategy",
        "total_subsidy_cost": "Total Subsidy ($)",
        "total_incremental_profit": "Incremental Profit ($)",
        "overall_roi": "Overall ROI",
        "n_items_subsidized": "Items Subsidized",
        "profit_change_pct": "Profit Change (%)",
        "avg_discount": "Avg Discount",
    }

    print("\n" + comparison[list(display_cols.keys())].to_string(
        index=False,
        formatters={
            "total_subsidy_cost": "${:,.0f}".format,
            "total_incremental_profit": "${:,.0f}".format,
            "overall_roi": "{:.3f}".format,
            "profit_change_pct": "{:.2f}%".format,
            "avg_discount": "{:.1%}".format,
        }
    ))

    # Save
    output_path = reports_dir / "policy_comparison.csv"
    comparison.to_csv(output_path, index=False)
    print(f"\nPolicy comparison saved to: {output_path}")

    # Save detailed strategy assignments
    for name, result in strategies.items():
        fname = name.lower().replace(" ", "_")
        result.to_parquet(processed_dir / f"strategy_{fname}.parquet", index=False)

    return comparison, strategies


if __name__ == "__main__":
    main()
