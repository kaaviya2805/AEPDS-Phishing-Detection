"""
AEPDS - Bootstrap confidence intervals for test-set metrics (Correction 8).

Uses the CORRECTED model/threshold from Correction 3
(models/verified_corrected_metrics.json) and computes 95% confidence
intervals for Accuracy, Precision, Recall, and F1 via bootstrap
resampling of the held-out UCI test set.

This is distinct from (and complementary to) Table VIII's existing
10-fold cross-validation std dev, which measures variability ACROSS
DIFFERENT TRAINING RUNS. This script instead measures variability of
a SINGLE already-trained model's performance due to which specific rows
happen to land in the test set -- the standard way to put an error bar
on a single reported test-set number.

Method: resample the test set WITH REPLACEMENT n_bootstrap times
(default 1000), recompute accuracy/precision/recall/F1 on each resample
using the model's ALREADY-COMPUTED predictions (no retraining), then
report the 2.5th/97.5th percentiles as a 95% CI.

Run (from project root):
    python -m src.bootstrap_confidence_intervals

Outputs (saved to models/):
    models/bootstrap_confidence_intervals.json
    models/bootstrap_distributions.png
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from . import config, preprocessing

VERIFIED_MODEL_PATH = os.path.join(config.MODELS_DIR, "stacking_model_verified.joblib")
CORRECTED_METRICS_PATH = os.path.join(config.MODELS_DIR, "verified_corrected_metrics.json")
CI_OUT = os.path.join(config.MODELS_DIR, "bootstrap_confidence_intervals.json")
PLOT_OUT = os.path.join(config.MODELS_DIR, "bootstrap_distributions.png")

POS_LABEL = 1  # phishing (verified convention)
N_BOOTSTRAP = 1000
RANDOM_STATE = config.RANDOM_STATE
CI_LEVEL = 0.95


def main():
    print("=" * 60)
    print("LOADING MODEL, TEST SET, AND CORRECTED THRESHOLD")
    print("=" * 60)
    model = joblib.load(VERIFIED_MODEL_PATH)

    if not os.path.exists(CORRECTED_METRICS_PATH):
        raise FileNotFoundError(
            f"{CORRECTED_METRICS_PATH} not found. Run "
            "'python -m src.evaluate_verified_corrected' first (Correction 3)."
        )
    with open(CORRECTED_METRICS_PATH) as f:
        corrected = json.load(f)
    threshold = corrected["corrected_best_threshold"]
    print(f"Using corrected threshold from Correction 3: {threshold}")

    df = preprocessing.clean(preprocessing.load_raw())
    _, X_test, _, y_test = preprocessing.get_train_test_split(df)
    X_test = X_test[config.ALL_FEATURES].reset_index(drop=True)
    y_test = y_test.reset_index(drop=True).to_numpy()

    # Compute predictions ONCE on the full test set -- bootstrap resamples
    # indices into these fixed arrays, no model re-fitting needed.
    proba_phishing = model.predict_proba(X_test)[:, POS_LABEL]
    y_pred = (proba_phishing >= threshold).astype(int)

    n = len(y_test)
    print(f"Test set size: {n}")
    print(f"Running {N_BOOTSTRAP} bootstrap resamples...")

    rng = np.random.RandomState(RANDOM_STATE)
    metrics_dist = {"accuracy": [], "precision": [], "recall": [], "f1": []}

    for i in range(N_BOOTSTRAP):
        idx = rng.randint(0, n, size=n)  # sample with replacement, same size as test set
        y_true_bs = y_test[idx]
        y_pred_bs = y_pred[idx]

        # Guard against a degenerate resample with only one class present
        if len(np.unique(y_true_bs)) < 2:
            continue

        metrics_dist["accuracy"].append(accuracy_score(y_true_bs, y_pred_bs))
        metrics_dist["precision"].append(
            precision_score(y_true_bs, y_pred_bs, pos_label=POS_LABEL, zero_division=0))
        metrics_dist["recall"].append(
            recall_score(y_true_bs, y_pred_bs, pos_label=POS_LABEL, zero_division=0))
        metrics_dist["f1"].append(
            f1_score(y_true_bs, y_pred_bs, pos_label=POS_LABEL, zero_division=0))

    print(f"Completed {len(metrics_dist['accuracy'])} valid resamples "
          f"(out of {N_BOOTSTRAP} attempted)")

    # -----------------------------------------------------------------
    # Point estimate (on the REAL, unresampled test set) + bootstrap CI
    # -----------------------------------------------------------------
    alpha = 1 - CI_LEVEL
    lower_pct = 100 * (alpha / 2)
    upper_pct = 100 * (1 - alpha / 2)

    results = {}
    for name in ["accuracy", "precision", "recall", "f1"]:
        arr = np.array(metrics_dist[name])
        if name == "accuracy":
            point = accuracy_score(y_test, y_pred)
        elif name == "precision":
            point = precision_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)
        elif name == "recall":
            point = recall_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)
        else:
            point = f1_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)

        ci_low = np.percentile(arr, lower_pct)
        ci_high = np.percentile(arr, upper_pct)
        std = arr.std()

        results[name] = {
            "point_estimate_pct": round(point * 100, 2),
            "std_dev_pct": round(std * 100, 2),
            "ci_95_lower_pct": round(ci_low * 100, 2),
            "ci_95_upper_pct": round(ci_high * 100, 2),
        }

    print("\n" + "=" * 60)
    print("BOOTSTRAP 95% CONFIDENCE INTERVALS")
    print("=" * 60)
    for name, r in results.items():
        print(f"{name.capitalize():<10}: {r['point_estimate_pct']:.2f}%  "
              f"(95% CI: [{r['ci_95_lower_pct']:.2f}%, {r['ci_95_upper_pct']:.2f}%], "
              f"std={r['std_dev_pct']:.2f}%)")

    output = {
        "method": "Bootstrap resampling (n=%d, sample size = test set size = %d, "
                   "sampling with replacement, no model retraining)" % (
                       len(metrics_dist["accuracy"]), n),
        "threshold_used": threshold,
        "ci_level": CI_LEVEL,
        "metrics": results,
    }
    with open(CI_OUT, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved CI results -> {CI_OUT}")

    # -----------------------------------------------------------------
    # Distribution plots (2x2 grid, one per metric)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, name in zip(axes.flat, ["accuracy", "precision", "recall", "f1"]):
        arr = np.array(metrics_dist[name]) * 100
        r = results[name]
        ax.hist(arr, bins=40, color="steelblue", alpha=0.8)
        ax.axvline(r["point_estimate_pct"], color="red", lw=2,
                   label=f"Point estimate = {r['point_estimate_pct']:.2f}%")
        ax.axvline(r["ci_95_lower_pct"], color="gray", lw=1, linestyle="--",
                   label=f"95% CI: [{r['ci_95_lower_pct']:.2f}%, {r['ci_95_upper_pct']:.2f}%]")
        ax.axvline(r["ci_95_upper_pct"], color="gray", lw=1, linestyle="--")
        ax.set_title(name.capitalize())
        ax.set_xlabel("Value (%)")
        ax.set_ylabel("Bootstrap frequency")
        ax.legend(fontsize=8)
    plt.suptitle("Bootstrap Distributions of Test-Set Metrics (n=%d resamples)"
                 % len(metrics_dist["accuracy"]))
    plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=300)
    plt.close()
    print(f"Saved distribution plots -> {PLOT_OUT}")


if __name__ == "__main__":
    main()