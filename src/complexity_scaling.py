"""
AEPDS - Empirical complexity/scaling analysis (Correction 9, trimmed scope).

Measures how the FULL STACKING ENSEMBLE's training time and per-sample
prediction time scale as dataset size increases, using subsets of the
existing cleaned dataset (5,849 rows after dedup -- no larger dataset
is available, so scaling is measured across subset sizes of the data
you have, which is the standard honest approach for this kind of
analysis).

Uses the SAME architecture and fixed hyperparameters as
train_stacking_verified.py (learning_rate=0.084, max_depth=10,
n_estimators=329 for XGBoost; default sklearn settings for RF/ET/LR),
so this reflects the actual deployed model's scaling behavior, not a
re-tuned one. Does NOT re-run PSO search at each size (that would take
~25 hours) -- hyperparameters are held fixed, isolating the cost of
model FITTING itself as data size grows.

Run (from project root):
    python -m src.complexity_scaling

Outputs (saved to models/):
    models/complexity_scaling_results.csv
    models/complexity_scaling_plot.png
"""

import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from . import config, preprocessing

RESULTS_CSV = os.path.join(config.MODELS_DIR, "complexity_scaling_results.csv")
PLOT_OUT = os.path.join(config.MODELS_DIR, "complexity_scaling_plot.png")

SEED = config.RANDOM_STATE
FIXED_XGB_PARAMS = dict(learning_rate=0.084, max_depth=10, n_estimators=329,
                         eval_metric="logloss", random_state=SEED, n_jobs=-1)

# Subset sizes to test -- capped at the full cleaned dataset size (5,849).
SUBSET_SIZES = [500, 1000, 2000, 3500, 5849]
N_PREDICT_TIMING_RUNS = 200  # repeat single-row predictions this many times, take the mean


def build_stack():
    xgb = XGBClassifier(**FIXED_XGB_PARAMS)
    rf = RandomForestClassifier(random_state=SEED, n_jobs=-1)
    et = ExtraTreesClassifier(random_state=SEED, n_jobs=-1)
    meta = LogisticRegression(max_iter=1000, random_state=SEED)
    return StackingClassifier(
        estimators=[("xgb", xgb), ("rf", rf), ("et", et)],
        final_estimator=meta, cv=5, stack_method="predict_proba",
        passthrough=False, n_jobs=-1,
    )


def main():
    print("=" * 60)
    print("LOADING FULL CLEANED DATASET")
    print("=" * 60)
    df = preprocessing.clean(preprocessing.load_raw())
    X_full = df[config.ALL_FEATURES].reset_index(drop=True)
    y_full = df["label"].reset_index(drop=True)
    print(f"Full cleaned dataset size: {len(X_full)}")

    rng = np.random.RandomState(SEED)
    results = []

    for n in SUBSET_SIZES:
        n = min(n, len(X_full))
        print(f"\n{'=' * 60}")
        print(f"SUBSET SIZE: {n}")
        print("=" * 60)

        idx = rng.choice(len(X_full), size=n, replace=False)
        X_sub = X_full.iloc[idx].reset_index(drop=True)
        y_sub = y_full.iloc[idx].reset_index(drop=True)

        # Guard: stratified split needs both classes present in small subsets
        X_train, X_test, y_train, y_test = train_test_split(
            X_sub, y_sub, test_size=0.20, random_state=SEED, stratify=y_sub
        )
        print(f"  train={len(X_train)}  test={len(X_test)}")

        stack = build_stack()

        # ---- Training time ----
        t0 = time.time()
        stack.fit(X_train, y_train)
        train_time_s = time.time() - t0
        print(f"  Training time: {train_time_s:.2f}s")

        # ---- Per-sample prediction time ----
        # Time N_PREDICT_TIMING_RUNS single-row predictions, take the mean.
        sample_rows = X_test.sample(
            n=min(N_PREDICT_TIMING_RUNS, len(X_test)), random_state=SEED
        )
        per_sample_times = []
        for _, row in sample_rows.iterrows():
            row_df = pd.DataFrame([row])
            t0 = time.time()
            stack.predict_proba(row_df)
            per_sample_times.append(time.time() - t0)
        mean_predict_ms = float(np.mean(per_sample_times)) * 1000
        print(f"  Mean per-sample prediction time: {mean_predict_ms:.3f} ms "
              f"(over {len(per_sample_times)} single-row predictions)")

        results.append({
            "subset_size": n,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "training_time_s": round(train_time_s, 3),
            "mean_prediction_time_ms": round(mean_predict_ms, 4),
        })

    df_results = pd.DataFrame(results)
    df_results.to_csv(RESULTS_CSV, index=False)
    print(f"\n{'=' * 60}")
    print("RESULTS")
    print("=" * 60)
    print(df_results.to_string(index=False))
    print(f"\nSaved results -> {RESULTS_CSV}")

    # -----------------------------------------------------------------
    # Plot: training time vs. size, prediction time vs. size
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(df_results["subset_size"], df_results["training_time_s"],
                 marker="o", color="darkorange")
    axes[0].set_xlabel("Dataset size (rows)")
    axes[0].set_ylabel("Training time (seconds)")
    axes[0].set_title("Stacking Ensemble Training Time vs. Dataset Size")
    axes[0].grid(alpha=0.3)

    axes[1].plot(df_results["subset_size"], df_results["mean_prediction_time_ms"],
                 marker="o", color="teal")
    axes[1].set_xlabel("Dataset size (rows, at training time)")
    axes[1].set_ylabel("Mean per-sample prediction time (ms)")
    axes[1].set_title("Per-Sample Prediction Time vs. Dataset Size")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=300)
    plt.close()
    print(f"Saved plot -> {PLOT_OUT}")

    # -----------------------------------------------------------------
    # Simple linear-fit check (does training time scale ~linearly with n?)
    # -----------------------------------------------------------------
    sizes = df_results["subset_size"].to_numpy()
    times = df_results["training_time_s"].to_numpy()
    slope, intercept = np.polyfit(sizes, times, 1)
    pred = slope * sizes + intercept
    ss_res = np.sum((times - pred) ** 2)
    ss_tot = np.sum((times - times.mean()) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    print(f"\nLinear fit: training_time ≈ {slope:.6f} * n + {intercept:.4f}   (R² = {r_squared:.4f})")
    print("A high R² (close to 1.0) supports an approximately linear scaling relationship.")


if __name__ == "__main__":
    main()