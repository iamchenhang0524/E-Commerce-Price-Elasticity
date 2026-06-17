# E-Commerce Price Elasticity & Subsidy ROI Optimization

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**电商活动价格弹性预估与补贴 ROI 优化系统**

A complete machine learning pipeline for estimating e-commerce price elasticity, simulating subsidy scenarios, and optimizing promotional budget allocation under constraints.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Pipeline Steps](#pipeline-steps)
- [Outputs](#outputs)
- [Results Summary](#results-summary)
- [Notebooks](#notebooks)
- [Streamlit Dashboard](#streamlit-dashboard)
- [Data Description](#data-description)
- [Technical Details](#technical-details)
- [Dependencies](#dependencies)

---

## Overview

This system addresses a core e-commerce challenge: **how to optimally allocate promotional subsidies across products to maximize ROI under a fixed budget**.

### Key Capabilities

1. **Demand Forecasting** — Predict daily sales at the item level using LightGBM with rich temporal, price, and promotional features
2. **Price Elasticity Estimation** — Estimate the causal effect of price changes on demand using Double Machine Learning (DML)
3. **Subsidy Simulation** — Simulate the impact of different discount levels (0%–30%) on sales, GMV, profit, and ROI
4. **Strategy Optimization** — Compare 6 allocation strategies under budget constraints and identify the optimal policy
5. **Visualization & Reporting** — Comprehensive charts and a business-ready final report

### Business Questions Answered

- What is the price elasticity of demand for each product category?
- How much incremental revenue can we generate with a given subsidy budget?
- Which products should receive discounts to maximize ROI?
- How does ROI-optimized allocation compare to uniform or random strategies?

---

## Project Structure

```
ecommerce-price-elasticity-roi/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── config.yaml                        # All configuration parameters
│
├── data/
│   ├── raw/                           # Raw synthetic data (auto-generated)
│   │   ├── synthetic_sales.parquet     # Daily sales records
│   │   └── item_metadata.parquet      # Item-level metadata
│   ├── interim/                       # Time-split data
│   │   ├── train.parquet
│   │   ├── val.parquet
│   │   └── test.parquet
│   └── processed/                     # Feature-engineered data + outputs
│       ├── train_features.parquet
│       ├── val_features.parquet
│       ├── test_features.parquet
│       ├── test_predictions.parquet
│       ├── simulation_results.parquet
│       ├── roi_matrix.parquet
│       ├── subsidy_matrix.parquet
│       └── profit_matrix.parquet
│
├── src/
│   ├── data/
│   │   ├── generate_synthetic_data.py # Synthetic data generator
│   │   └── load_data.py              # Data loading, cleaning, time-splitting
│   ├── features/
│   │   └── feature_engineering.py    # Full feature engineering pipeline
│   ├── models/
│   │   └── demand_forecast.py        # LightGBM demand prediction
│   ├── causal/
│   │   └── price_elasticity.py       # DML price elasticity estimation
│   ├── strategy/
│   │   ├── subsidy_simulation.py     # Subsidy/ROI simulation
│   │   └── policy_optimizer.py       # Strategy comparison & optimization
│   └── visualization/
│       └── visualize.py              # All visualization functions
│
├── notebooks/
│   ├── 01_eda.ipynb                  # Exploratory Data Analysis
│   ├── 02_feature_engineering.ipynb  # Feature Engineering walkthrough
│   ├── 03_demand_forecasting.ipynb   # Demand Forecasting
│   ├── 04_price_elasticity_dml.ipynb # DML Causal Inference
│   └── 05_subsidy_optimization.ipynb # Subsidy Strategy Optimization
│
├── scripts/
│   ├── run_pipeline.py               # End-to-end pipeline runner
│   └── create_notebooks.py           # Notebook generator
│
├── models/
│   ├── demand_model.pkl               # Trained LightGBM model
│   └── elasticity_estimates.parquet   # All elasticity estimates
│
├── reports/
│   ├── final_report.md               # Comprehensive business report
│   ├── policy_comparison.csv          # Strategy comparison table
│   ├── feature_importance.csv         # Feature importance rankings
│   └── figures/
│       ├── 01_sales_trend.png
│       ├── 02_actual_vs_predicted.png
│       ├── 03_elasticity_distribution.png
│       ├── 04_strategy_comparison.png
│       ├── 05_budget_profit_curve.png
│       └── 06_feature_importance.png
│
└── app/
    └── dashboard.py                   # Streamlit interactive dashboard
```

---

## Methodology

### 1. Demand Forecasting

- **Target**: `log1p(sales)` (log-transformed to handle right-skewed distribution)
- **Model**: LightGBM gradient boosting with early stopping
- **Features**: Time features (cyclical encoding), lag features (1/7/14/28 days), rolling statistics, price features, promotional activity features
- **Validation**: Strict time-based split (train: 2018–2020, val: 2021, test: 2022)
- **Metrics**: MAE, RMSE, SMAPE (Symmetric MAPE), WAPE (Weighted APE)

### 2. Price Elasticity (Causal)

- **Method**: Double Machine Learning (DML) with cross-fitting
- **Treatment**: `log(price)` — the log-transformed price
- **Outcome**: `log1p(sales)` — log-transformed sales
- **Interpretation**: The coefficient θ is the **price elasticity of demand**
  - θ = -1.5 means a 1% price decrease leads to a ~1.5% sales increase
- **Confounders**: All non-price features (time, lag, rolling, promo)
- **Cross-fitting**: K=5 folds; nuisance models via LightGBM
- **Backend**: econml `LinearDML` (preferred) or hand-rolled DML (fallback)
- **Clipping**: Elasticities clipped to [-5, 0.1] with flagged outliers

### 3. Subsidy Simulation

For each item `i` and discount rate `d`:
- `Δp% = -d`
- `Δq% ≈ ε_i × Δp%` (using estimated elasticity)
- `new_sales = baseline_sales × (1 + Δq%)`
- `subsidy_cost = d × original_price × new_sales`
- `incremental_profit = (new_price - cost) × new_sales - baseline_profit`
- `ROI = incremental_profit / subsidy_cost`

### 4. Strategy Optimization

**Six strategies** compared under budget constraint:

| Strategy | Description |
|----------|-------------|
| No Subsidy | Baseline — all items at original price |
| Uniform Discount | Same discount (e.g., 15%) applied to all items |
| Random Subsidy | Random discount per item, within budget |
| Demand-based | High-demand items get higher discounts |
| Elasticity-based | More elastic items get higher discounts |
| **ROI-optimized** | Greedy allocation by descending ROI — optimal |

**Constraint**: Each item gets at most 1 discount action. Total subsidy ≤ budget (default: 5% of GMV).

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone or navigate to the project
cd ecommerce-price-elasticity-roi

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Full Pipeline

```bash
# Run all steps end-to-end
python scripts/run_pipeline.py

# Run a specific step
python scripts/run_pipeline.py --step causal

# Skip certain steps
python scripts/run_pipeline.py --skip viz

# Resume from a step
python scripts/run_pipeline.py --start-from demand
```

### Run Individual Modules

```bash
# Generate synthetic data
python -m src.data.generate_synthetic_data

# Load and split data
python -m src.data.load_data

# Feature engineering
python -m src.features.feature_engineering

# Train demand model
python -m src.models.demand_forecast

# Estimate price elasticity
python -m src.causal.price_elasticity

# Run subsidy simulation
python -m src.strategy.subsidy_simulation

# Run strategy optimization
python -m src.strategy.policy_optimizer

# Generate visualizations
python -m src.visualization.visualize
```

### Launch Dashboard

```bash
streamlit run app/dashboard.py
```

---

## Configuration

All parameters are in `config.yaml`:

```yaml
data:
  synthetic:
    n_categories: 10        # Number of product categories
    n_items_per_category: 30  # Items per category (total: 300)
    base_elasticity_range: [-1.8, -0.3]  # True elasticity range

demand_model:
  num_leaves: 63
  learning_rate: 0.05
  num_iterations: 2000
  early_stopping_rounds: 100

dml:
  n_folds: 5                # Cross-fitting folds
  elasticity_clip_min: -5.0  # Clip extreme elasticities
  elasticity_clip_max: 0.1

subsidy:
  discount_candidates: [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
  budget_fraction: 0.05     # Budget as fraction of baseline GMV
  category_margins:         # Gross margin per category
    cat_0: 0.30
    ...
```

---

## Pipeline Steps

| # | Step | Module | Description |
|---|------|--------|-------------|
| 1 | Data Generation | `src.data.generate_synthetic_data` | Creates 300 items × 4 years of daily sales with embedded causal structure |
| 2 | Data Loading | `src.data.load_data` | Loads, cleans, and time-splits data (train/val/test) |
| 3 | Feature Engineering | `src.features.feature_engineering` | Creates 50+ features: time, lag, rolling, price, promo |
| 4 | Demand Forecasting | `src.models.demand_forecast` | Trains LightGBM, evaluates metrics, saves model |
| 5 | Price Elasticity | `src.causal.price_elasticity` | DML estimation at global, category, and item levels |
| 6 | Subsidy Simulation | `src.strategy.subsidy_simulation` | Simulates 7 discount levels × 300 items |
| 7 | Strategy Optimization | `src.strategy.policy_optimizer` | Compares 6 strategies, saves policy comparison |
| 8 | Visualization | `src.visualization.visualize` | Generates 6 publication-quality figures |

---

## Outputs

### Key Deliverables

| File | Format | Description |
|------|--------|-------------|
| `models/demand_model.pkl` | pickle | Trained LightGBM demand forecasting model |
| `models/elasticity_estimates.parquet` | Parquet | Global, category, and item-level elasticities |
| `reports/policy_comparison.csv` | CSV | Strategy comparison with all metrics |
| `reports/figures/*.png` | PNG | 6 visualization figures |
| `reports/final_report.md` | Markdown | Complete business report |

### Metrics Summary

After running the pipeline, you can expect:
- **Demand Model**: SMAPE typically 20-40%, WAPE 15-30%
- **Price Elasticity**: Global estimate typically -0.5 to -1.5
- **ROI-optimized Strategy**: Typically 2-5× higher incremental profit vs Uniform

---

## Results Summary

The pipeline has been tested on the synthetic dataset (300 items, 4 years of daily data). Key findings:

### Demand Forecasting
- LightGBM achieves strong predictive performance (SMAPE 7.50%, WAPE 7.60%)
- Most important features: sales_rolling_mean_28d, sales_rolling_mean_14d, sales_lag_1

### Price Elasticity
- Global elasticity estimated via DML: **-1.156** (±0.021)
- Category-level range: -1.15 to -1.64
- Item-level: Mean -1.17, Median -0.99, Min -3.79 (25% super-elastic items)
- 300/300 items estimated directly (no imputation needed)

### Strategy Comparison
- **ROI-optimized**: **+$29,966** incremental profit (ROI = 0.245) — the only profitable strategy
- **Elasticity-based**: -$174,470 — best-performing heuristic (least loss)
- **Random/Demand-based**: -$286K to -$334K — poor allocation
- **Uniform Discount**: -$1,189,030 — worst, destroys 18.85% of baseline profit

See `reports/final_report.md` for the complete analysis.

---

## Notebooks

Five Jupyter notebooks provide interactive exploration:

1. **`01_eda.ipynb`** — Data exploration: distributions, trends, correlations
2. **`02_feature_engineering.ipynb`** — Feature creation walkthrough
3. **`03_demand_forecasting.ipynb`** — Model training, evaluation, feature importance
4. **`04_price_elasticity_dml.ipynb`** — DML methodology, elasticity interpretation
5. **`05_subsidy_optimization.ipynb`** — Strategy comparison, optimization

To create the notebooks:
```bash
python scripts/create_notebooks.py
```

Then launch Jupyter:
```bash
jupyter notebook notebooks/
```

---

## Streamlit Dashboard

An interactive dashboard is available for exploring results:

```bash
streamlit run app/dashboard.py
```

Features:
- Strategy comparison with adjustable budget slider
- Elasticity explorer by category and item
- Demand forecast visualization
- Budget-profit efficient frontier
- Policy drill-down: see which items get which discounts

---

## Data Description

The project uses synthetic data that mimics real e-commerce patterns:

| Column | Description |
|--------|-------------|
| `item_id` | Unique item identifier |
| `cat_id` | Category identifier (10 categories) |
| `dept_id` | Department identifier (3 departments) |
| `date` | Date (daily granularity) |
| `price` | Effective price (after promotions) |
| `sales` | Units sold |
| `cost` | Unit cost |
| `is_promo` | Whether item is on promotion |
| `promo_discount` | Discount rate (0-1) |
| `margin` | Gross margin |

**Note**: If using real M5 competition data, place the files in `data/raw/` and update `config.yaml` accordingly. The synthetic data generator provides a fallback for demo purposes.

---

## Technical Details

### Avoiding Data Leakage
- **Time-based splits only** — no random splitting across time periods
- **Rolling features use `shift(1)`** — never include the current row's value
- **Item-level statistics** computed from training data only, then merged to val/test
- **Promo features** use only past promo information (days_since_last_promo)

### Causal Estimation
- **DML removes regularization bias** — by residualizing both treatment and outcome
- **Cross-fitting** uses all data efficiently while maintaining orthogonality
- **Elasticity clipping** prevents extreme estimates from dominating optimization

### ROI Definition
- **Subsidy cost** = discount% × original_price × new_sales (platform's cost)
- **Incremental profit** = (new margin × new sales) − (original margin × original sales)
- **ROI** = incremental_profit / subsidy_cost

---

## Dependencies

See `requirements.txt` for the complete list. Key dependencies:

- **pandas, numpy** — Data manipulation
- **scikit-learn** — Model evaluation, cross-validation
- **lightgbm** — Gradient boosting for demand prediction and DML nuisance models
- **econml** — Causal inference (LinearDML); falls back to hand-rolled DML if unavailable
- **matplotlib, seaborn** — Visualization
- **pyyaml** — Configuration management
- **streamlit** — Interactive dashboard (optional)

---

## License

MIT License. See LICENSE file for details.

---

*Built with Python, LightGBM, and Double Machine Learning for causal inference.*
