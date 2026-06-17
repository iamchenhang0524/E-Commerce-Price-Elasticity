"""
Generate synthetic e-commerce sales data with realistic patterns.

Generates hierarchical data mimicking the M5 competition format with:
- 10 categories × 30 items = 300 items total
- Daily data from 2018-2022 (~4 years)
- Embedded price elasticity, seasonality, trend, and promotion effects
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def generate_item_metadata(
    n_categories: int = 10,
    n_items_per_category: int = 30,
    base_elasticity_range: Tuple[float, float] = (-1.5, -0.3),
    super_elastic_share: float = 0.25,
    super_elasticity_range: Tuple[float, float] = (-3.5, -2.0),
    seed: int = 42,
    category_margins: dict = None,
) -> pd.DataFrame:
    """
    Generate item metadata with true price elasticities and base prices.

    Creates a mix of:
    - Regular items: moderate elasticity (e.g., -1.5 to -0.3)
    - Super-elastic items: high elasticity (e.g., -3.5 to -2.0) — these can yield +ROI

    Returns DataFrame with columns:
        item_id, cat_id, dept_id, base_price, true_elasticity, margin
    """
    rng = np.random.default_rng(seed)
    n_items = n_categories * n_items_per_category

    items = []
    for cat_id in range(n_categories):
        # Category-level base price range
        cat_base_price = rng.uniform(10, 200)

        # Use configured margins if provided
        if category_margins and f"cat_{cat_id}" in category_margins:
            cat_margin = category_margins[f"cat_{cat_id}"]
        elif category_margins and f"CAT_{cat_id:02d}" in category_margins:
            cat_margin = category_margins[f"CAT_{cat_id:02d}"]
        else:
            cat_margin = rng.uniform(0.30, 0.55)

        for j in range(n_items_per_category):
            item_idx = cat_id * n_items_per_category + j
            item_id = f"ITEM_{item_idx:04d}"

            # Each item has a base price around the category average
            base_price = cat_base_price * rng.uniform(0.5, 2.0)
            base_price = np.round(base_price, 2)

            # True price elasticity: mix of regular and super-elastic items
            if rng.random() < super_elastic_share:
                true_elasticity = rng.uniform(*super_elasticity_range)
            else:
                true_elasticity = rng.uniform(*base_elasticity_range)

            items.append({
                "item_id": item_id,
                "cat_id": f"CAT_{cat_id:02d}",
                "dept_id": f"DEPT_{cat_id // 3:02d}",
                "base_price": base_price,
                "true_elasticity": true_elasticity,
                "margin": cat_margin,
                "cost": np.round(base_price * (1 - cat_margin), 2),
            })

    return pd.DataFrame(items)


def generate_sales_data(
    metadata: pd.DataFrame,
    start_date: str = "2018-01-01",
    end_date: str = "2022-12-31",
    promo_lift_mean: float = 0.15,
    promo_lift_std: float = 0.08,
    trend_annual_growth: float = 0.03,
    seasonality_amplitude: float = 0.20,
    noise_std: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate daily sales data with embedded causal structure.

    Sales generation model:
        log(base_sales) = log(base_demand) + trend + seasonality
        log(sales) = log(base_sales) + elasticity * log(price / base_price)
                     + promo_effect + noise

    Where promo_effect creates a temporary price reduction and demand lift.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, end_date, freq="D")
    n_days = len(dates)

    records = []

    # Global trend and seasonality
    t = np.arange(n_days)
    trend = trend_annual_growth * (t / 365.25)
    # Multiple seasonal components: yearly + weekly
    yearly_seasonal = seasonality_amplitude * np.sin(2 * np.pi * t / 365.25)
    weekly_seasonal = 0.08 * np.sin(2 * np.pi * t / 7)

    # Promo calendar: special events
    promo_calendar = _generate_promo_calendar(dates, seed=seed + 1)

    for _, item in metadata.iterrows():
        item_id = item["item_id"]
        base_price = item["base_price"]
        true_elasticity = item["true_elasticity"]

        # Base daily demand (log scale) — varies by item
        base_demand = rng.uniform(3.0, 7.0)  # log scale: ~20 to ~1100 units

        # Generate base sales on log scale
        log_base_demand = base_demand + trend + yearly_seasonal + weekly_seasonal

        # Add item-specific weekly pattern
        item_weekly_shift = rng.uniform(-0.05, 0.05)
        log_base_demand = log_base_demand + item_weekly_shift * np.sin(2 * np.pi * t / 7 + rng.uniform(0, np.pi))

        # Price variation around base price
        price_variation = rng.normal(0, 0.08, n_days)
        # Occasionally larger price changes
        large_changes = rng.random(n_days) < 0.02
        price_variation[large_changes] = rng.normal(0, 0.20, large_changes.sum())
        daily_price = base_price * np.exp(price_variation)
        daily_price = np.clip(daily_price, base_price * 0.5, base_price * 2.0)

        # Promo effects
        is_promo = np.zeros(n_days, dtype=bool)
        promo_discount = np.zeros(n_days)
        promo_type = np.full(n_days, "none", dtype=object)

        # Apply promo calendar events
        for promo_day, promo_info in promo_calendar.items():
            if rng.random() < promo_info["coverage"]:  # item participates
                is_promo[promo_day] = True
                promo_discount[promo_day] = promo_info["discount"]
                promo_type[promo_day] = promo_info["type"]

        # Additional random promos
        random_promo_days = rng.random(n_days) < 0.03
        for d in np.where(random_promo_days)[0]:
            if not is_promo[d]:
                is_promo[d] = True
                promo_discount[d] = rng.choice([0.05, 0.10, 0.15, 0.20])
                promo_type[d] = "flash_sale"

        # Apply promo to price
        effective_price = daily_price.copy()
        effective_price[is_promo] = daily_price[is_promo] * (1 - promo_discount[is_promo])

        # Price elasticity effect
        log_price_ratio = np.log(effective_price / base_price)
        elasticity_effect = true_elasticity * log_price_ratio

        # Promo lift (beyond price effect — visibility, placement)
        promo_lift = np.zeros(n_days)
        for d in np.where(is_promo)[0]:
            promo_lift[d] = max(0, rng.normal(promo_lift_mean, promo_lift_std))

        # Add AR(1) noise for demand persistence
        ar_noise = np.zeros(n_days)
        ar_noise[0] = rng.normal(0, noise_std)
        ar_coef = 0.5
        for d in range(1, n_days):
            ar_noise[d] = ar_coef * ar_noise[d-1] + rng.normal(0, noise_std * np.sqrt(1 - ar_coef**2))

        # Final log sales
        log_sales = log_base_demand + elasticity_effect + promo_lift + ar_noise
        sales = np.round(np.exp(log_sales)).astype(int)
        sales = np.maximum(sales, 0)

        # Build records
        for d_idx in range(n_days):
            records.append({
                "item_id": item_id,
                "cat_id": item["cat_id"],
                "dept_id": item["dept_id"],
                "date": dates[d_idx],
                "price": np.round(effective_price[d_idx], 2),
                "base_price": base_price,
                "sales": sales[d_idx],
                "cost": np.round(item["cost"] * (effective_price[d_idx] / base_price), 2),
                "is_promo": is_promo[d_idx],
                "promo_discount": np.round(promo_discount[d_idx], 3),
                "promo_type": promo_type[d_idx],
                "margin": item["margin"],
            })

    return pd.DataFrame(records)


def _generate_promo_calendar(dates: pd.DatetimeIndex, seed: int = 42) -> Dict[int, dict]:
    """
    Generate promo calendar with major shopping events.
    Returns dict mapping day index to promo info.
    """
    rng = np.random.default_rng(seed)
    calendar = {}

    # Define major events for each year
    years = sorted(set(dates.year))

    for year in years:
        events = [
            # (month, day, type, discount, coverage)
            (6, 18, "mid_year_sale", 0.20, 0.7),
            (11, 11, "singles_day", 0.25, 0.8),
            (11, 25, "black_friday", 0.25, 0.75),
            (12, 12, "double_twelve", 0.20, 0.65),
            (1, 1, "new_year", 0.10, 0.3),
            (3, 8, "womens_day", 0.15, 0.4),
        ]

        for month, day, etype, discount, coverage in events:
            try:
                event_date = pd.Timestamp(year=year, month=month, day=day)
            except ValueError:
                continue
            if event_date in dates:
                d_idx = dates.get_loc(event_date)
                # Event spans +/- 2 days
                for offset in range(-2, 3):
                    promo_idx = d_idx + offset
                    if 0 <= promo_idx < len(dates):
                        decay = 1.0 - 0.1 * abs(offset)
                        calendar[promo_idx] = {
                            "type": etype,
                            "discount": discount * decay,
                            "coverage": coverage * decay,
                        }

    return calendar


def main():
    """Generate synthetic data and save to data/raw/."""
    config = load_config()
    cfg = config["data"]["synthetic"]

    raw_dir = Path(config["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("Generating item metadata...")
    metadata = generate_item_metadata(
        n_categories=cfg["n_categories"],
        n_items_per_category=cfg["n_items_per_category"],
        base_elasticity_range=tuple(cfg["base_elasticity_range"]),
        super_elastic_share=cfg.get("super_elastic_share", 0.25),
        super_elasticity_range=tuple(cfg.get("super_elasticity_range", [-3.5, -2.0])),
        seed=cfg["seed"],
        category_margins=config["subsidy"].get("category_margins", None),
    )
    metadata.to_parquet(raw_dir / "item_metadata.parquet", index=False)
    print(f"  Saved {len(metadata)} items to item_metadata.parquet")

    print("Generating daily sales data (this may take a minute)...")
    sales = generate_sales_data(
        metadata=metadata,
        start_date=cfg["start_date"],
        end_date=cfg["end_date"],
        promo_lift_mean=cfg["promo_lift_mean"],
        promo_lift_std=cfg["promo_lift_std"],
        trend_annual_growth=cfg["trend_annual_growth"],
        seasonality_amplitude=cfg["seasonality_amplitude"],
        noise_std=cfg["noise_std"],
        seed=cfg["seed"],
    )
    sales.to_parquet(raw_dir / "synthetic_sales.parquet", index=False)
    print(f"  Saved {len(sales):,} records to synthetic_sales.parquet")

    print("Data generation complete!")


if __name__ == "__main__":
    main()
