"""
Double Machine Learning (DML) for price elasticity estimation.

Estimates the causal effect of log(price) on log1p(sales), i.e.,
the price elasticity of demand.

Supports two backends:
1. econml (LinearDML) — if installed
2. Hand-rolled cross-fitting DML with LightGBM — fallback

Outputs:
- Global elasticity
- Category-level elasticities
- Item-level elasticities
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Optional, List
import warnings
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def prepare_causal_data(
    df: pd.DataFrame,
    feature_cols: List[str],
    treatment_col: str = "log_price",
    outcome_col: str = "log1p_sales",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare data for causal estimation.

    T (treatment): log(price)
    Y (outcome): log1p(sales)
    W (confounders): all features EXCEPT current price features
        (keep lag prices, rolling prices, promo features, time features)

    Args:
        df: Feature-engineered DataFrame
        feature_cols: List of all feature column names
        treatment_col: Treatment variable name
        outcome_col: Outcome variable name

    Returns:
        T, Y, W arrays
    """
    # Exclude current price features to avoid simultaneity bias
    exclude_from_confounders = {
        treatment_col,  # log_price
        outcome_col,    # log1p_sales
        "price",        # current price (raw)
        "price_ratio",  # current price / base_price
        "log_price_ratio",  # log(price / base_price)
        "price_change_pct",  # contains current price info
        "price_volatility",  # derived from current price window
        "sales",        # raw target
        "item_id",
        "cat_id",
        "dept_id",
        "date",
        "base_price",
        "cost",
        "margin",
        "promo_type",
        "promo_discount",
    }

    confounders = [c for c in feature_cols if c not in exclude_from_confounders]

    # Remove any columns not in df
    confounders = [c for c in confounders if c in df.columns]

    T = df[treatment_col].values
    Y = df[outcome_col].values
    W = df[confounders].values.astype(float)

    # Handle any remaining NaN/Inf
    W = np.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
    T = np.nan_to_num(T, nan=np.log(df["price"].median()), posinf=0.0, neginf=0.0)
    Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)

    return T, Y, W, confounders


def dml_crossfitting_manual(
    T: np.ndarray,
    Y: np.ndarray,
    W: np.ndarray,
    n_folds: int = 5,
    model_t_params: Optional[dict] = None,
    model_y_params: Optional[dict] = None,
    random_state: int = 42,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Hand-rolled Double Machine Learning with cross-fitting.

    Algorithm:
    1. Split data into K folds
    2. For each fold k:
       a. Train Y_model on other folds to predict Y from W → get residuals Y_resid
       b. Train T_model on other folds to predict T from W → get residuals T_resid
       c. On fold k, regress Y_resid ~ θ * T_resid (OLS, no intercept)
    3. Average θ across folds for final estimate
    4. Compute standard error from the variance of θ across folds

    Args:
        T: Treatment array (log_price), shape (n,)
        Y: Outcome array (log1p_sales), shape (n,)
        W: Confounder matrix, shape (n, p)
        n_folds: Number of cross-fitting folds
        model_t_params: LightGBM params for T model
        model_y_params: LightGBM params for Y model
        random_state: Random seed

    Returns:
        theta: Average treatment effect (price elasticity)
        theta_se: Standard error
        theta_folds: Elasticity per fold
        y_resid: Residualized outcome
        t_resid: Residualized treatment
    """
    import lightgbm as lgb
    from sklearn.model_selection import KFold

    if model_t_params is None:
        model_t_params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "verbose": -1,
            "n_estimators": 300,
            "random_state": random_state,
        }
    if model_y_params is None:
        model_y_params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "num_leaves": 63,
            "learning_rate": 0.05,
            "verbose": -1,
            "n_estimators": 500,
            "random_state": random_state,
        }

    n = len(T)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    theta_folds = []
    y_resid = np.zeros(n)
    t_resid = np.zeros(n)
    residuals_T = np.zeros(n)

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(T)):
        T_train, T_test = T[train_idx], T[test_idx]
        Y_train, Y_test = Y[train_idx], Y[test_idx]
        W_train, W_test = W[train_idx], W[test_idx]

        # Model for Y ~ W
        y_model = lgb.LGBMRegressor(**model_y_params)
        y_model.fit(W_train, Y_train)
        Y_pred_test = y_model.predict(W_test)
        y_resid[test_idx] = Y_test - Y_pred_test

        # Model for T ~ W
        t_model = lgb.LGBMRegressor(**model_t_params)
        t_model.fit(W_train, T_train)
        T_pred_test = t_model.predict(W_test)
        t_resid[test_idx] = T_test - T_pred_test

        # Residual-on-residual regression: Y_resid = theta * T_resid
        # OLS without intercept: theta = (T_resid' Y_resid) / (T_resid' T_resid)
        theta_k = np.dot(t_resid[test_idx], y_resid[test_idx]) / max(
            np.dot(t_resid[test_idx], t_resid[test_idx]), 1e-10
        )
        theta_folds.append(theta_k)

    theta = np.mean(theta_folds)
    theta_se = np.std(theta_folds) / np.sqrt(n_folds)

    return theta, theta_se, np.array(theta_folds), y_resid, t_resid


def dml_with_econml(
    T: np.ndarray,
    Y: np.ndarray,
    W: np.ndarray,
    n_folds: int = 5,
    model_t_params: Optional[dict] = None,
    model_y_params: Optional[dict] = None,
    random_state: int = 42,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    DML using econml's LinearDML.

    Returns same structure as dml_crossfitting_manual.
    """
    from econml.dml import LinearDML
    from lightgbm import LGBMRegressor

    if model_t_params is None:
        model_t_params = {"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.05, "verbose": -1}
    if model_y_params is None:
        model_y_params = {"n_estimators": 500, "num_leaves": 63, "learning_rate": 0.05, "verbose": -1}

    model_t = LGBMRegressor(**model_t_params, random_state=random_state)
    model_y = LGBMRegressor(**model_y_params, random_state=random_state)

    dml = LinearDML(
        model_y=model_y,
        model_t=model_t,
        discrete_treatment=False,
        cv=n_folds,
        random_state=random_state,
    )
    dml.fit(Y, T, W=W, inference="auto")

    theta = dml.coef_[0]
    theta_se = dml.coef__interval()[1][0] - theta  # approximate SE from CI half-width (~1.96 * SE)
    if theta_se < 0 or np.isnan(theta_se):
        theta_se = dml.coef__std()[0] if hasattr(dml, 'coef__std') else abs(theta) * 0.1

    # Get residuals for diagnostics
    y_resid = Y - dml.model_y.predict(W)
    t_resid = T - dml.model_t.predict(W)

    theta_folds = np.array([theta])  # econml doesn't expose per-fold; wrap

    return theta, theta_se, theta_folds, y_resid, t_resid


def estimate_elasticity(
    df: pd.DataFrame,
    feature_cols: List[str],
    use_econml: bool = True,
    n_folds: int = 5,
    clip_min: float = -5.0,
    clip_max: float = 0.1,
    random_state: int = 42,
    model_t_params: Optional[dict] = None,
    model_y_params: Optional[dict] = None,
) -> dict:
    """
    Estimate price elasticity for a dataset.

    Args:
        df: Feature-engineered DataFrame
        feature_cols: All feature column names
        use_econml: Whether to try econml first
        n_folds: Cross-fitting folds
        clip_min, clip_max: Elasticity clipping bounds
        random_state: Random seed
        model_t_params, model_y_params: Model parameters

    Returns:
        dict with keys: theta, theta_se, theta_folds, y_resid, t_resid,
                        n_samples, is_clipped, confounders_used
    """
    T, Y, W, confounders = prepare_causal_data(df, feature_cols)

    if len(W.shape) < 2 or W.shape[1] == 0:
        raise ValueError("No confounders available for DML estimation!")

    print(f"    Data: {len(T):,} samples, {W.shape[1]} confounders")

    if use_econml:
        try:
            theta, theta_se, theta_folds, y_resid, t_resid = dml_with_econml(
                T, Y, W, n_folds=n_folds,
                model_t_params=model_t_params,
                model_y_params=model_y_params,
                random_state=random_state,
            )
            print(f"    Used econml LinearDML")
        except Exception as e:
            print(f"    econml failed ({e}), falling back to manual DML")
            use_econml = False

    if not use_econml:
        theta, theta_se, theta_folds, y_resid, t_resid = dml_crossfitting_manual(
            T, Y, W, n_folds=n_folds,
            model_t_params=model_t_params,
            model_y_params=model_y_params,
            random_state=random_state,
        )
        print(f"    Used manual cross-fitting DML")

    # Clip elasticity
    is_clipped = False
    if theta < clip_min:
        print(f"    ⚠ Elasticity {theta:.3f} below min, clipping to {clip_min}")
        theta = clip_min
        is_clipped = True
    elif theta > clip_max:
        print(f"    ⚠ Elasticity {theta:.3f} above max, clipping to {clip_max}")
        theta = clip_max
        is_clipped = True

    return {
        "theta": theta,
        "theta_se": theta_se,
        "theta_folds": theta_folds,
        "y_resid": y_resid,
        "t_resid": t_resid,
        "n_samples": len(T),
        "is_clipped": is_clipped,
        "confounders_used": confounders,
    }


def estimate_item_level_elasticities(
    df: pd.DataFrame,
    feature_cols: List[str],
    use_econml: bool = True,
    n_folds: int = 5,
    clip_min: float = -5.0,
    clip_max: float = 0.1,
    random_state: int = 42,
    model_t_params: Optional[dict] = None,
    model_y_params: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Estimate item-level elasticities using a fast residual-based approach.

    Strategy:
    1. Fit global nuisance models (Y ~ W, T ~ W) with cross-fitting on all data
    2. Compute residuals for the entire dataset
    3. For each item, run OLS on the residuals: Y_resid ~ θ * T_resid

    This avoids fitting 300 separate DML models and is O(n_items * n_folds).
    """
    import lightgbm as lgb
    from sklearn.model_selection import KFold

    if model_t_params is None:
        model_t_params = {
            "objective": "regression", "metric": "rmse", "boosting_type": "gbdt",
            "num_leaves": 31, "learning_rate": 0.05, "verbose": -1,
            "n_estimators": 300, "random_state": random_state,
        }
    if model_y_params is None:
        model_y_params = {
            "objective": "regression", "metric": "rmse", "boosting_type": "gbdt",
            "num_leaves": 63, "learning_rate": 0.05, "verbose": -1,
            "n_estimators": 500, "random_state": random_state,
        }

    # Prepare global data
    T_all, Y_all, W_all, confounders = prepare_causal_data(df, feature_cols)
    items_all = df["item_id"].values
    cats_all = df["cat_id"].values
    depts_all = df["dept_id"].values

    print(f"\nEstimating item-level elasticities via residual-based DML...")
    print(f"  Data: {len(T_all):,} samples, {W_all.shape[1]} confounders")

    # Cross-fitting: compute residuals for all data
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    y_resid_all = np.zeros(len(Y_all))
    t_resid_all = np.zeros(len(T_all))

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(T_all)):
        W_train, W_test = W_all[train_idx], W_all[test_idx]
        Y_train, Y_test = Y_all[train_idx], Y_all[test_idx]
        T_train, T_test = T_all[train_idx], T_all[test_idx]

        # Fit Y model
        y_model = lgb.LGBMRegressor(**model_y_params)
        y_model.fit(W_train, Y_train)

        # Fit T model
        t_model = lgb.LGBMRegressor(**model_t_params)
        t_model.fit(W_train, T_train)

        # Residuals
        y_resid_all[test_idx] = Y_test - y_model.predict(W_test)
        t_resid_all[test_idx] = T_test - t_model.predict(W_test)

    print(f"  Global residuals computed. Now estimating per-item elasticities...")

    # Per-item OLS on residuals
    results = []
    min_samples = 50
    unique_items = np.unique(items_all)
    n_items_total = len(unique_items)

    for i, item_id in enumerate(unique_items):
        mask = items_all == item_id
        n = mask.sum()

        if n < min_samples:
            continue

        t_r = t_resid_all[mask]
        y_r = y_resid_all[mask]

        # OLS: theta = (T_resid' Y_resid) / (T_resid' T_resid)
        denom = np.dot(t_r, t_r)
        if denom < 1e-10:
            continue

        theta_i = np.dot(t_r, y_r) / denom

        # Standard error
        residuals = y_r - theta_i * t_r
        rss = np.sum(residuals ** 2)
        se_i = np.sqrt(rss / ((n - 1) * denom)) if n > 1 and denom > 0 else np.nan

        # Clip
        is_clipped = False
        if theta_i < clip_min:
            theta_i = clip_min
            is_clipped = True
        elif theta_i > clip_max:
            theta_i = clip_max
            is_clipped = True

        results.append({
            "item_id": item_id,
            "cat_id": cats_all[mask][0],
            "dept_id": depts_all[mask][0],
            "elasticity": theta_i,
            "elasticity_se": se_i,
            "n_samples": int(n),
            "is_clipped": is_clipped,
            "level": "item",
        })

        if (i + 1) % 100 == 0:
            print(f"    Processed {i+1}/{n_items_total} items...")

    print(f"    Completed {len(results)}/{n_items_total} items")
    return pd.DataFrame(results)


def estimate_category_level_elasticities(
    df: pd.DataFrame,
    feature_cols: List[str],
    use_econml: bool = True,
    n_folds: int = 5,
    clip_min: float = -5.0,
    clip_max: float = 0.1,
    random_state: int = 42,
    model_t_params: Optional[dict] = None,
    model_y_params: Optional[dict] = None,
) -> pd.DataFrame:
    """Estimate category-level elasticities."""
    results = []
    categories = df["cat_id"].unique()

    print(f"\nEstimating category-level elasticities for {len(categories)} categories...")

    for i, cat_id in enumerate(sorted(categories)):
        cat_df = df[df["cat_id"] == cat_id]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = estimate_elasticity(
                    cat_df, feature_cols,
                    use_econml=use_econml,
                    n_folds=n_folds,
                    clip_min=clip_min, clip_max=clip_max,
                    random_state=random_state + 100 + i,
                    model_t_params=model_t_params,
                    model_y_params=model_y_params,
                )
            results.append({
                "cat_id": cat_id,
                "elasticity": result["theta"],
                "elasticity_se": result["theta_se"],
                "n_samples": result["n_samples"],
                "is_clipped": result["is_clipped"],
                "level": "category",
            })
        except Exception as e:
            print(f"    ⚠ Category {cat_id} failed: {e}")
            continue

    return pd.DataFrame(results)


def impute_missing_item_elasticities(
    item_elasticities: pd.DataFrame,
    category_elasticities: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """
    Fill missing item elasticities with their category-level estimate.
    Also add items that had too few samples for estimation.
    """
    cat_map = category_elasticities.set_index("cat_id")["elasticity"].to_dict()

    # Merge category elasticity for items without estimates
    all_items = metadata[["item_id", "cat_id"]].copy()
    all_items = all_items.merge(item_elasticities, on=["item_id", "cat_id"], how="left")
    all_items["cat_elasticity"] = all_items["cat_id"].map(cat_map)

    # Fill missing
    missing_mask = all_items["elasticity"].isna()
    all_items.loc[missing_mask, "elasticity"] = all_items.loc[missing_mask, "cat_elasticity"]
    all_items.loc[missing_mask, "level"] = "imputed_from_category"

    # Drop items still missing (shouldn't happen)
    all_items = all_items.dropna(subset=["elasticity"])

    return all_items


def main():
    """Run DML price elasticity estimation pipeline."""
    config = load_config()
    dml_cfg = config["dml"]
    processed_dir = Path(config["data"]["processed_dir"])
    models_dir = Path(config["output"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("=" * 60)
    print("Price Elasticity Estimation via Double Machine Learning")
    print("=" * 60)

    print("\nLoading feature-engineered data...")
    train_df = pd.read_parquet(processed_dir / "train_features.parquet")
    feature_cols = pd.read_csv(processed_dir / "feature_columns.csv")["feature"].tolist()
    metadata = pd.read_parquet(processed_dir / "item_metadata.parquet")

    print(f"  Train samples: {len(train_df):,}")
    print(f"  Features available: {len(feature_cols)}")

    # Model params
    model_t_params = dml_cfg.get("model_t", {})
    model_y_params = dml_cfg.get("model_y", {})

    # ---- Global Elasticity ----
    print("\n--- Global Elasticity ---")
    # Use manual DML for speed (econml inference is slow for large datasets)
    global_result = estimate_elasticity(
        train_df, feature_cols,
        use_econml=False,  # Manual DML is faster for this data size
        n_folds=dml_cfg["n_folds"],
        clip_min=dml_cfg["elasticity_clip_min"],
        clip_max=dml_cfg["elasticity_clip_max"],
        random_state=dml_cfg["random_state"],
        model_t_params=model_t_params,
        model_y_params=model_y_params,
    )
    print(f"\n  Global Price Elasticity: {global_result['theta']:.4f} (±{global_result['theta_se']:.4f})")
    if len(global_result["theta_folds"]) > 1:
        print(f"  Fold elasticities: {[f'{t:.4f}' for t in global_result['theta_folds']]}")

    # ---- Category-Level Elasticities ----
    print("\n--- Category-Level Elasticities ---")
    category_elasticities = estimate_category_level_elasticities(
        train_df, feature_cols,
        use_econml=False,  # Manual DML for speed
        n_folds=dml_cfg["n_folds"],
        clip_min=dml_cfg["elasticity_clip_min"],
        clip_max=dml_cfg["elasticity_clip_max"],
        random_state=dml_cfg["random_state"],
        model_t_params=model_t_params,
        model_y_params=model_y_params,
    )
    for _, row in category_elasticities.iterrows():
        flag = " ⚠ (clipped)" if row["is_clipped"] else ""
        print(f"  {row['cat_id']}: {row['elasticity']:.4f} (±{row['elasticity_se']:.4f}){flag}")

    # ---- Item-Level Elasticities ----
    print("\n--- Item-Level Elasticities ---")
    item_elasticities = estimate_item_level_elasticities(
        train_df, feature_cols,
        use_econml=dml_cfg["use_econml"],
        n_folds=dml_cfg["n_folds"],
        clip_min=dml_cfg["elasticity_clip_min"],
        clip_max=dml_cfg["elasticity_clip_max"],
        random_state=dml_cfg["random_state"],
        model_t_params=model_t_params,
        model_y_params=model_y_params,
    )

    # Impute missing items
    full_elasticities = impute_missing_item_elasticities(
        item_elasticities, category_elasticities, metadata
    )
    print(f"  Items with direct estimates: {len(item_elasticities)}")
    print(f"  Total items (after imputation): {len(full_elasticities)}")
    print(f"  Imputed from category: {(full_elasticities['level'] == 'imputed_from_category').sum()}")

    # ---- Summary Statistics ----
    print("\n--- Elasticity Summary ---")
    elas = full_elasticities["elasticity"]
    print(f"  Mean:  {elas.mean():.4f}")
    print(f"  Median: {elas.median():.4f}")
    print(f"  Std:   {elas.std():.4f}")
    print(f"  Min:   {elas.min():.4f}")
    print(f"  Max:   {elas.max():.4f}")
    n_anomalous = ((elas > dml_cfg["elasticity_clip_max"]) | (elas < dml_cfg["elasticity_clip_min"])).sum()
    if n_anomalous > 0:
        print(f"  ⚠ Anomalous elasticities (outside bounds): {n_anomalous}")

    # ---- Save ----
    # Add global result as a special row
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

    # Combine all levels
    all_elasticities = pd.concat(
        [global_row, category_elasticities, full_elasticities],
        ignore_index=True,
    )

    output_path = models_dir / "elasticity_estimates.parquet"
    all_elasticities.to_parquet(output_path, index=False)
    print(f"\nElasticity estimates saved to: {output_path}")

    return all_elasticities


if __name__ == "__main__":
    main()
