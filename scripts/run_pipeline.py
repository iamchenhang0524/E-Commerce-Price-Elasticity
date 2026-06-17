#!/usr/bin/env python3
"""
End-to-end pipeline for E-Commerce Price Elasticity & Subsidy ROI Optimization.

Usage:
    python scripts/run_pipeline.py              # Run all steps
    python scripts/run_pipeline.py --step data   # Run specific step
    python scripts/run_pipeline.py --skip viz    # Skip specific step

Steps:
    1. data    — Synthetic data generation
    2. load    — Data loading, cleaning, splitting
    3. features — Feature engineering
    4. demand   — Demand forecasting (LightGBM)
    5. causal   — DML price elasticity estimation
    6. subsidy  — Subsidy simulation & ROI
    7. strategy — Strategy optimization & comparison
    8. viz      — Visualization
    9. report   — Generate final report
"""

import argparse
import sys
import time
import os
from pathlib import Path

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(str(PROJECT_ROOT))


def run_step(step_name: str, module_path: str):
    """Run a pipeline step."""
    print("\n" + "=" * 70)
    print(f"STEP: {step_name}")
    print("=" * 70)
    start = time.time()

    try:
        # Import and run the module's main function
        import importlib
        mod = importlib.import_module(module_path)
        if hasattr(mod, "main"):
            mod.main()
        else:
            print(f"  ⚠ Module {module_path} has no main() function — skipping")
    except Exception as e:
        print(f"\n  ❌ ERROR in step '{step_name}': {e}")
        import traceback
        traceback.print_exc()
        raise

    elapsed = time.time() - start
    print(f"\n  ✅ Step '{step_name}' completed in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(
        description="E-Commerce Price Elasticity & Subsidy ROI Optimization Pipeline"
    )
    parser.add_argument(
        "--step", type=str, default=None,
        help="Run only a specific step (data|load|features|demand|causal|subsidy|strategy|viz|report)"
    )
    parser.add_argument(
        "--skip", type=str, nargs="+", default=[],
        help="Skip specific steps"
    )
    parser.add_argument(
        "--start-from", type=str, default=None,
        help="Start from a specific step (runs this and all subsequent steps)"
    )
    args = parser.parse_args()

    # Define all steps in order
    all_steps = [
        ("data",     "src.data.generate_synthetic_data"),
        ("load",     "src.data.load_data"),
        ("features", "src.features.feature_engineering"),
        ("demand",   "src.models.demand_forecast"),
        ("causal",   "src.causal.price_elasticity"),
        ("subsidy",  "src.strategy.subsidy_simulation"),
        ("strategy", "src.strategy.policy_optimizer"),
        ("viz",      "src.visualization.visualize"),
    ]

    # Handle --start-from
    if args.start_from:
        start_idx = None
        for i, (name, _) in enumerate(all_steps):
            if name == args.start_from:
                start_idx = i
                break
        if start_idx is None:
            print(f"Unknown step: {args.start_from}")
            print(f"Available steps: {[s[0] for s in all_steps]}")
            sys.exit(1)
        all_steps = all_steps[start_idx:]
        print(f"Starting from step: {args.start_from}")

    # Filter by --step if specified
    if args.step:
        all_steps = [(n, m) for n, m in all_steps if n == args.step]
        if not all_steps:
            print(f"Unknown step: {args.step}")
            print(f"Available steps: {[s[0] for s in all_steps]}")
            sys.exit(1)

    # Filter by --skip
    if args.skip:
        all_steps = [(n, m) for n, m in all_steps if n not in args.skip]

    total_start = time.time()

    print("\n" + "=" * 70)
    print("E-COMMERCE PRICE ELASTICITY & SUBSIDY ROI OPTIMIZATION")
    print("Pipeline Runner")
    print("=" * 70)
    print(f"\nSteps to run: {[s[0] for s in all_steps]}")

    for step_name, module_path in all_steps:
        try:
            run_step(step_name, module_path)
        except Exception:
            print(f"\n❌ Pipeline failed at step '{step_name}'. Aborting.")
            sys.exit(1)

    total_elapsed = time.time() - total_start
    print("\n" + "=" * 70)
    print(f"✅ PIPELINE COMPLETE! Total time: {total_elapsed:.0f}s ({total_elapsed/60:.1f} min)")
    print("=" * 70)
    print(f"\nOutput files:")
    print(f"  models/demand_model.pkl")
    print(f"  models/elasticity_estimates.parquet")
    print(f"  reports/policy_comparison.csv")
    print(f"  reports/figures/*.png")
    print(f"  data/processed/*.parquet")


if __name__ == "__main__":
    main()
