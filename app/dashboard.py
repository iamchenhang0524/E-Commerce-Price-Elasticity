"""
Streamlit Dashboard for E-Commerce Price Elasticity & Subsidy ROI Optimization.

Interactive exploration of:
- Demand forecasting results
- Price elasticity estimates
- Subsidy simulation
- Strategy comparison
- Budget-profit frontier

Usage:
    streamlit run app/dashboard.py
"""

import sys
from pathlib import Path
import os

# Ensure project root in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as mticker

# Page config
st.set_page_config(
    page_title="Price Elasticity & Subsidy ROI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📊 E-Commerce Price Elasticity & Subsidy ROI")
st.markdown("Interactive dashboard for demand forecasting, price elasticity, and subsidy optimization.")

# ============================================================
# Helpers
# ============================================================

@st.cache_data
def load_all_data():
    """Load all processed data with caching."""
    data = {}

    # Paths
    models_dir = Path("models")
    processed_dir = Path("data/processed")
    reports_dir = Path("reports")

    try:
        data["elasticity"] = pd.read_parquet(models_dir / "elasticity_estimates.parquet")
    except Exception:
        data["elasticity"] = None

    try:
        data["predictions"] = pd.read_parquet(processed_dir / "test_predictions.parquet")
    except Exception:
        data["predictions"] = None

    try:
        data["comparison"] = pd.read_csv(reports_dir / "policy_comparison.csv")
    except Exception:
        data["comparison"] = None

    try:
        data["simulation"] = pd.read_parquet(processed_dir / "simulation_results.parquet")
    except Exception:
        data["simulation"] = None

    try:
        data["importance"] = pd.read_csv(reports_dir / "feature_importance.csv")
        # Handle different column names
        if "feature" not in data["importance"].columns:
            cols = data["importance"].columns
            data["importance"] = data["importance"].rename(columns={cols[0]: "feature", cols[1]: "importance"})
    except Exception:
        try:
            data["importance"] = pd.read_csv(processed_dir / "feature_importance.csv")
        except Exception:
            data["importance"] = None

    try:
        data["roi_matrix"] = pd.read_parquet(processed_dir / "roi_matrix.parquet")
        data["subsidy_matrix"] = pd.read_parquet(processed_dir / "subsidy_matrix.parquet")
        data["profit_matrix"] = pd.read_parquet(processed_dir / "profit_matrix.parquet")
    except Exception:
        data["roi_matrix"] = None
        data["subsidy_matrix"] = None
        data["profit_matrix"] = None

    return data


# ============================================================
# Main App
# ============================================================

data = load_all_data()

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Overview", "Demand Forecasting", "Price Elasticity", "Subsidy Simulation", "Strategy Comparison", "Efficient Frontier"],
)

budget_pct = st.sidebar.slider(
    "Budget (% of GMV)",
    min_value=1.0,
    max_value=15.0,
    value=5.0,
    step=0.5,
    help="Total subsidy budget as a percentage of baseline GMV",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Data Status")

if data["elasticity"] is not None:
    st.sidebar.success("✅ Elasticity estimates loaded")
else:
    st.sidebar.error("❌ Elasticity estimates missing")

if data["predictions"] is not None:
    st.sidebar.success("✅ Demand predictions loaded")
else:
    st.sidebar.warning("⚠️ Predictions not loaded")

if data["comparison"] is not None:
    st.sidebar.success("✅ Strategy comparison loaded")
else:
    st.sidebar.warning("⚠️ Strategy comparison not loaded")

st.sidebar.markdown("---")
st.sidebar.markdown("*Run `python scripts/run_pipeline.py` to generate all data.*")


# ============================================================
# Page: Overview
# ============================================================

if page == "Overview":
    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    if data["elasticity"] is not None:
        elas_df = data["elasticity"]
        item_elas = elas_df[elas_df["level"].isin(["item", "imputed_from_category"])]
        global_elas = elas_df[elas_df["level"] == "global"]

        col1.metric("Global Elasticity", f"{global_elas['elasticity'].values[0]:.3f}" if len(global_elas) > 0 else "N/A")
        col2.metric("Items", len(item_elas) if len(item_elas) > 0 else len(elas_df) - 1)
        col3.metric("Categories", elas_df["cat_id"].nunique() - 1 if "cat_id" in elas_df.columns else "N/A")

    if data["comparison"] is not None:
        comp = data["comparison"]
        roi_row = comp[comp["strategy"] == "ROI-optimized"]
        if len(roi_row) > 0:
            col4.metric("Best ROI", f"{roi_row['overall_roi'].values[0]:.3f}")

    st.markdown("---")

    st.subheader("Pipeline Architecture")
    st.markdown("""
    ```
    Data Generation → Feature Engineering → Demand Forecasting (LightGBM)
                                              ↓
    Price Elasticity (DML) ←──────────────────┘
              ↓
    Subsidy Simulation → Strategy Optimization → Visualization & Report
    ```
    """)

    st.subheader("Key Methods")
    st.markdown("""
    - **Demand Forecasting**: LightGBM with `log1p(sales)` target, 50+ temporal/price/promo features
    - **Price Elasticity**: Double Machine Learning (DML) with cross-fitting; causal effect of `log(price)` on `log1p(sales)`
    - **Strategy Optimization**: Greedy allocation by ROI under budget constraint; 6 strategies compared
    """)


# ============================================================
# Page: Demand Forecasting
# ============================================================

elif page == "Demand Forecasting":
    st.header("Demand Forecasting — LightGBM Model")

    if data["predictions"] is not None:
        pred_df = data["predictions"]

        st.subheader("Model Performance")

        # Compute metrics
        y_true = pred_df["sales"].values
        y_pred = pred_df["sales_pred"].values

        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        smape = 100 * np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-8))
        wape = 100 * np.sum(np.abs(y_true - y_pred)) / (np.sum(y_true) + 1e-8)
        r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("MAE", f"{mae:.2f}")
        col2.metric("RMSE", f"{rmse:.2f}")
        col3.metric("SMAPE", f"{smape:.2f}%")
        col4.metric("WAPE", f"{wape:.2f}%")
        col5.metric("R²", f"{r2:.4f}")

        # Scatter plot
        st.subheader("Actual vs Predicted")
        n_sample = min(3000, len(pred_df))
        sample = pred_df.sample(n=n_sample, random_state=42)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        ax1.scatter(sample["sales"], sample["sales_pred"], alpha=0.3, s=8, color="steelblue")
        max_val = max(sample["sales"].max(), sample["sales_pred"].max())
        ax1.plot([0, max_val], [0, max_val], "r--", linewidth=2)
        ax1.set_xlabel("Actual Sales")
        ax1.set_ylabel("Predicted Sales")
        ax1.set_title("Actual vs Predicted")

        residuals = sample["sales"] - sample["sales_pred"]
        ax2.scatter(sample["sales_pred"], residuals, alpha=0.3, s=8, color="darkorange")
        ax2.axhline(y=0, color="red", linestyle="--", linewidth=2)
        ax2.set_xlabel("Predicted Sales")
        ax2.set_ylabel("Residuals")
        ax2.set_title("Residual Plot")

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.warning("Prediction data not available. Run the demand forecasting step first.")

    # Feature importance
    if data["importance"] is not None:
        st.subheader("Feature Importance")
        imp_df = data["importance"].head(20).copy()
        imp_df = imp_df.sort_values("importance", ascending=True)

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(imp_df["feature"], imp_df["importance"], color="steelblue", edgecolor="white")
        ax.set_xlabel("Importance (gain)")
        ax.set_title("Top 20 Feature Importances")
        st.pyplot(fig)
        plt.close(fig)


# ============================================================
# Page: Price Elasticity
# ============================================================

elif page == "Price Elasticity":
    st.header("Price Elasticity — Double Machine Learning")

    if data["elasticity"] is not None:
        elas_df = data["elasticity"]

        # Tabs for different levels
        tab1, tab2, tab3 = st.tabs(["Global", "Category Level", "Item Level"])

        with tab1:
            global_row = elas_df[elas_df["level"] == "global"]
            if len(global_row) > 0:
                g = global_row.iloc[0]
                col1, col2, col3 = st.columns(3)
                col1.metric("Global Elasticity", f"{g['elasticity']:.4f}")
                col2.metric("Standard Error", f"{g.get('elasticity_se', np.nan):.4f}")
                col3.metric("Samples", f"{int(g['n_samples']):,}")

                st.markdown(f"""
                **Interpretation**: A 1% decrease in price leads to approximately a **{abs(g['elasticity']):.2f}%** increase in sales.

                This means demand is **{"elastic" if abs(g['elasticity']) > 1 else "inelastic"}** at the global level.
                """)

        with tab2:
            cat_rows = elas_df[elas_df["level"] == "category"]
            if len(cat_rows) > 0:
                # Bar chart
                cat_sorted = cat_rows.sort_values("elasticity")

                fig, ax = plt.subplots(figsize=(10, 5))
                colors = ["#e74c3c" if e < -1 else "#3498db" for e in cat_sorted["elasticity"]]
                ax.barh(cat_sorted["cat_id"], cat_sorted["elasticity"], color=colors, edgecolor="white")
                ax.axvline(x=-1, color="red", linestyle="--", alpha=0.5, label="Unit Elastic")
                ax.set_xlabel("Price Elasticity")
                ax.set_title("Price Elasticity by Category")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)

                st.dataframe(cat_rows[["cat_id", "elasticity", "elasticity_se", "n_samples", "is_clipped"]].reset_index(drop=True))

        with tab3:
            item_rows = elas_df[elas_df["level"].isin(["item", "imputed_from_category"])]
            if len(item_rows) > 0:
                st.subheader("Item-Level Elasticity Distribution")

                # Histogram
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.hist(item_rows["elasticity"], bins=40, color="steelblue", edgecolor="white", alpha=0.8)
                ax.axvline(x=item_rows["elasticity"].mean(), color="red", linestyle="--", linewidth=2,
                          label=f"Mean: {item_rows['elasticity'].mean():.3f}")
                ax.axvline(x=item_rows["elasticity"].median(), color="orange", linestyle="--", linewidth=2,
                          label=f"Median: {item_rows['elasticity'].median():.3f}")
                ax.set_xlabel("Price Elasticity")
                ax.set_ylabel("Number of Items")
                ax.set_title("Distribution of Item-Level Price Elasticities")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)

                # Summary stats
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Mean", f"{item_rows['elasticity'].mean():.4f}")
                col2.metric("Median", f"{item_rows['elasticity'].median():.4f}")
                col3.metric("Std Dev", f"{item_rows['elasticity'].std():.4f}")
                n_clipped = item_rows["is_clipped"].sum() if "is_clipped" in item_rows.columns else 0
                col4.metric("Clipped Items", n_clipped)

                # Filter by category
                cat_filter = st.selectbox("Filter by Category", ["All"] + sorted(item_rows["cat_id"].unique().tolist()))
                if cat_filter != "All":
                    item_rows = item_rows[item_rows["cat_id"] == cat_filter]

                st.dataframe(item_rows[["item_id", "cat_id", "elasticity", "level", "is_clipped"]].head(50).reset_index(drop=True))

    else:
        st.warning("Elasticity data not available. Run the causal inference step first.")


# ============================================================
# Page: Subsidy Simulation
# ============================================================

elif page == "Subsidy Simulation":
    st.header("Subsidy Simulation")

    if data["simulation"] is not None:
        sim_df = data["simulation"]

        st.subheader("Impact by Discount Level")

        # Aggregate by discount
        discount_summary = sim_df.groupby("discount").agg(
            total_subsidy=("subsidy_cost", "sum"),
            total_inc_profit=("incremental_profit", "sum"),
            total_inc_gmv=("incremental_gmv", "sum"),
            avg_roi=("roi", "mean"),
            n_positive_roi=("roi", lambda x: (x > 0).sum()),
        ).reset_index()

        discount_summary["discount_pct"] = (discount_summary["discount"] * 100).astype(int)

        # Display
        st.dataframe(discount_summary[[
            "discount_pct", "total_subsidy", "total_inc_profit", "total_inc_gmv", "avg_roi", "n_positive_roi"
        ]].rename(columns={"discount_pct": "Discount %"}),
            column_config={
                "total_subsidy": st.column_config.NumberColumn("Total Subsidy", format="$%.0f"),
                "total_inc_profit": st.column_config.NumberColumn("Incremental Profit", format="$%.0f"),
                "total_inc_gmv": st.column_config.NumberColumn("Incremental GMV", format="$%.0f"),
                "avg_roi": st.column_config.NumberColumn("Avg ROI", format="%.3f"),
                "n_positive_roi": "# Items with ROI > 0",
            },
            hide_index=True,
        )

        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.bar(discount_summary["discount_pct"].astype(str), discount_summary["total_inc_profit"],
                color="steelblue", edgecolor="white")
        ax1.set_xlabel("Discount Level")
        ax1.set_ylabel("Incremental Profit ($)")
        ax1.set_title("Incremental Profit by Discount Level")

        ax2.plot(discount_summary["discount_pct"], discount_summary["avg_roi"],
                 marker="o", color="darkorange", linewidth=2)
        ax2.set_xlabel("Discount Level (%)")
        ax2.set_ylabel("Average ROI")
        ax2.set_title("Average ROI by Discount Level")
        ax2.axhline(y=0, color="red", linestyle="--", alpha=0.5)

        st.pyplot(fig)
        plt.close(fig)

        # ROI scatter by elasticity
        st.subheader("ROI vs Elasticity")
        sample = sim_df[sim_df["discount"] == 0.15].copy()
        if len(sample) > 1000:
            sample = sample.sample(1000, random_state=42)

        fig, ax = plt.subplots(figsize=(8, 6))
        scatter = ax.scatter(sample["elasticity"], sample["roi"],
                            c=sample["roi"], cmap="RdYlGn", alpha=0.5, s=15)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.axvline(x=-1, color="gray", linestyle="--", alpha=0.5, label="Unit Elastic")
        ax.set_xlabel("Price Elasticity")
        ax.set_ylabel("ROI at 15% Discount")
        ax.set_title("ROI vs Elasticity (15% Discount)")
        ax.legend()
        plt.colorbar(scatter, ax=ax, label="ROI")
        st.pyplot(fig)
        plt.close(fig)

    else:
        st.warning("Simulation data not available. Run the subsidy simulation step first.")


# ============================================================
# Page: Strategy Comparison
# ============================================================

elif page == "Strategy Comparison":
    st.header("Strategy Comparison")

    if data["comparison"] is not None:
        comp = data["comparison"]

        st.subheader("Policy Comparison Table")
        st.dataframe(comp,
            column_config={
                "strategy": "Strategy",
                "total_subsidy_cost": st.column_config.NumberColumn("Total Subsidy", format="$%.0f"),
                "total_incremental_profit": st.column_config.NumberColumn("Incremental Profit", format="$%.0f"),
                "overall_roi": st.column_config.NumberColumn("Overall ROI", format="%.3f"),
                "n_items_subsidized": "# Items Subsidized",
                "profit_change_pct": st.column_config.NumberColumn("Profit Change %", format="%.2f%%"),
            },
            hide_index=True,
        )

        st.subheader("Visual Comparison")

        # Bar charts
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        strategies = comp["strategy"].tolist()
        colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(strategies)))

        # ROI
        ax = axes[0, 0]
        ax.barh(strategies, comp["overall_roi"], color=colors, edgecolor="white")
        ax.set_xlabel("Overall ROI")
        ax.set_title("ROI by Strategy")

        # Incremental Profit
        ax = axes[0, 1]
        ax.barh(strategies, comp["total_incremental_profit"], color=colors, edgecolor="white")
        ax.set_xlabel("Incremental Profit ($)")
        ax.set_title("Incremental Profit by Strategy")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

        # Profit Change %
        ax = axes[1, 0]
        ax.barh(strategies, comp["profit_change_pct"], color=colors, edgecolor="white")
        ax.set_xlabel("Profit Change (%)")
        ax.set_title("Profit Change vs Baseline")

        # Items Subsidized
        ax = axes[1, 1]
        ax.barh(strategies, comp["n_items_subsidized"], color=colors, edgecolor="white")
        ax.set_xlabel("Number of Items")
        ax.set_title("Items Receiving Subsidy")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Ranking
        st.subheader("Strategy Ranking")
        comp_ranked = comp.sort_values("total_incremental_profit", ascending=False)
        for i, row in comp_ranked.iterrows():
            medal = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣", "6️⃣"][i] if i < 6 else "—"
            st.markdown(f"{medal} **{row['strategy']}**: "
                       f"Profit Change: {row['profit_change_pct']:.2f}%, "
                       f"ROI: {row['overall_roi']:.3f}")

    else:
        st.warning("Strategy comparison data not available. Run the strategy optimization step first.")


# ============================================================
# Page: Efficient Frontier
# ============================================================

elif page == "Efficient Frontier":
    st.header("Budget-Profit Efficient Frontier")

    if data["roi_matrix"] is not None and data["subsidy_matrix"] is not None:
        from src.strategy.subsidy_simulation import load_elasticities, build_baseline

        try:
            test_df = pd.read_parquet("data/processed/test_features.parquet")
            test_df["date"] = pd.to_datetime(test_df["date"])
            elas_df = load_elasticities("models/elasticity_estimates.parquet", level="item")
            baseline_df = build_baseline(test_df, elas_df)
            baseline_gmv = baseline_df["baseline_gmv"].sum()
        except Exception:
            baseline_gmv = 1_000_000  # fallback

        roi_matrix = data["roi_matrix"]
        subsidy_matrix = data["subsidy_matrix"]
        profit_matrix = data["profit_matrix"]

        discount_cols = [c for c in roi_matrix.columns if isinstance(c, (float, np.floating))]

        # Build efficient frontier
        all_opps = []
        n_items = len(roi_matrix)
        for i in range(n_items):
            for d in discount_cols:
                if subsidy_matrix.iloc[i][d] > 0:
                    all_opps.append({
                        "cost": subsidy_matrix.iloc[i][d],
                        "profit": profit_matrix.iloc[i][d],
                        "roi": roi_matrix.iloc[i][d],
                    })

        all_opps.sort(key=lambda x: x["roi"], reverse=True)

        # Dedup: best per item
        seen = set()
        best_opps = []
        for opp in all_opps:
            key = (opp["cost"], opp["profit"])
            if key not in seen:
                best_opps.append(opp)
                seen.add(key)
        best_opps.sort(key=lambda x: x["roi"], reverse=True)

        # Frontier
        max_budget = baseline_gmv * 0.15
        budget_points = np.linspace(0, max_budget, 100)
        profits = []
        for b in budget_points:
            cum_cost, cum_profit = 0.0, 0.0
            for opp in best_opps:
                if cum_cost + opp["cost"] <= b:
                    cum_cost += opp["cost"]
                    cum_profit += opp["profit"]
            profits.append(cum_profit)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(budget_points, profits, color="steelblue", linewidth=2.5)
        ax.fill_between(budget_points, 0, profits, alpha=0.1, color="steelblue")

        # Mark configured budget
        config_budget = budget_pct / 100 * baseline_gmv
        idx = np.argmin(np.abs(budget_points - config_budget))
        ax.scatter([budget_points[idx]], [profits[idx]], color="red", s=100, zorder=5,
                  label=f"Budget: {budget_pct:.1f}% GMV → Profit: ${profits[idx]:,.0f}")
        ax.axvline(x=config_budget, color="red", linestyle="--", alpha=0.5)

        ax.set_xlabel("Subsidy Budget ($)")
        ax.set_ylabel("Incremental Profit ($)")
        ax.set_title("Efficient Frontier: Budget vs Incremental Profit")
        ax.legend()
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        st.pyplot(fig)
        plt.close(fig)

        # Interactive budget point
        st.markdown(f"""
        At **{budget_pct:.1f}%** of baseline GMV (${config_budget:,.0f}):
        - **Incremental Profit**: ${profits[idx]:,.0f}
        - **Effective ROI**: {profits[idx] / config_budget:.3f} (if budget > 0)
        - **Marginal ROI at this point**: diminishing returns visible in curve flattening
        """)

    else:
        st.warning("Matrix data not available. Run the subsidy simulation step first.")


# ============================================================
# Footer
# ============================================================

st.markdown("---")
st.markdown(
    "*E-Commerce Price Elasticity & Subsidy ROI Optimization System | "
    "Built with Python, LightGBM, and Double Machine Learning*"
)
