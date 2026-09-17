"""
AEPDS - Bootstrap CI using the leak-free threshold procedure
(Supervisor Round 2, Correction #10).

Rebuilds the EXACT same 3-way split (train-fit / validation / test) and
threshold as evaluate_leakfree_threshold.py (same seed -> deterministic,
reproducible), refits the model once (fast), then bootstrap-resamples
the TEST SET predictions only -- consistent with the leak-free
procedure now used everywhere else in the paper.

Run (from project root):
    python -m src.bootstrap_leakfree

Outputs (saved to models/):
    models/bootstrap_leakfree_confidence_intervals.json
    models/bootstrap_leakfree_distributions.png
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

from . import config, preprocessing

POS_LABEL = 1
SEED = config.RANDOM_STATE
VALIDATION_FRACTION_OF_TRAIN = 0.20
N_BOOTSTRAP = 1000
CI_LEVEL = 0.95

FIXED_XGB_PARAMS = dict(learning_rate=0.084, max_depth=10, n_estimators=329,
                         eval_metric="logloss", random_state=SEED, n_jobs=-1)

LEAKFREE_METRICS_PATH = os.path.join(config.MODELS_DIR, "leakfree_corrected_metrics.json")
CI_OUT = os.path.join(config.MODELS_DIR, "bootstrap_leakfree_confidence_intervals.json")
PLOT_OUT = os.path.join(config.MODELS_DIR, "bootstrap_leakfree_distributions.png")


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
    print("REBUILDING LEAK-FREE 3-WAY SPLIT AND MODEL (same seed, deterministic)")
    print("=" * 60)
    if not os.path.exists(LEAKFREE_METRICS_PATH):
        raise FileNotFoundError(
            f"{LEAKFREE_METRICS_PATH} not found. Run "
            "'python -m src.evaluate_leakfree_threshold' first."
        )
    with open(LEAKFREE_METRICS_PATH) as f:
        leakfree = json.load(f)
    threshold = leakfree["threshold_tuned_on_validation"]
    print(f"Using leak-free threshold: {threshold}")

    df = preprocessing.clean(preprocessing.load_raw())
    X_train_full, X_test, y_train_full, y_test = preprocessing.get_train_test_split(df)
    X_train_full = X_train_full[config.ALL_FEATURES]
    X_test = X_test[config.ALL_FEATURES]

    X_trainfit, X_val, y_trainfit, y_val = train_test_split(
        X_train_full, y_train_full, test_size=VALIDATION_FRACTION_OF_TRAIN,
        random_state=SEED, stratify=y_train_full,
    )

    stack = build_stack()
    stack.fit(X_trainfit, y_trainfit)
    print("Model refit complete (identical to evaluate_leakfree_threshold.py).")

    y_test = y_test.reset_index(drop=True).to_numpy()
    proba_test = stack.predict_proba(X_test)[:, POS_LABEL]
    y_pred = (proba_test >= threshold).astype(int)

    n = len(y_test)
    print(f"\nTest set size: {n}")
    print(f"Running {N_BOOTSTRAP} bootstrap resamples of the TEST SET predictions...")

    rng = np.random.RandomState(SEED)
    metrics_dist = {"accuracy": [], "precision": [], "recall": [], "f1": []}
    for i in range(N_BOOTSTRAP):
        idx = rng.randint(0, n, size=n)
        y_true_bs = y_test[idx]
        y_pred_bs = y_pred[idx]
        if len(np.unique(y_true_bs)) < 2:
            continue
        metrics_dist["accuracy"].append(accuracy_score(y_true_bs, y_pred_bs))
        metrics_dist["precision"].append(precision_score(y_true_bs, y_pred_bs, pos_label=POS_LABEL, zero_division=0))
        metrics_dist["recall"].append(recall_score(y_true_bs, y_pred_bs, pos_label=POS_LABEL, zero_division=0))
        metrics_dist["f1"].append(f1_score(y_true_bs, y_pred_bs, pos_label=POS_LABEL, zero_division=0))

    print(f"Completed {len(metrics_dist['accuracy'])} valid resamples")

    alpha = 1 - CI_LEVEL
    lower_pct, upper_pct = 100 * (alpha / 2), 100 * (1 - alpha / 2)

    results = {}
    point_fns = {
        "accuracy": lambda: accuracy_score(y_test, y_pred),
        "precision": lambda: precision_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0),
        "recall": lambda: recall_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0),
        "f1": lambda: f1_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0),
    }
    for name in ["accuracy", "precision", "recall", "f1"]:
        arr = np.array(metrics_dist[name])
        point = point_fns[name]()
        results[name] = {
            "point_estimate_pct": round(point * 100, 2),
            "std_dev_pct": round(arr.std() * 100, 2),
            "ci_95_lower_pct": round(np.percentile(arr, lower_pct) * 100, 2),
            "ci_95_upper_pct": round(np.percentile(arr, upper_pct) * 100, 2),
        }

    print("\n" + "=" * 60)
    print("BOOTSTRAP 95% CIs (LEAK-FREE THRESHOLD PROCEDURE)")
    print("=" * 60)
    for name, r in results.items():
        print(f"{name.capitalize():<10}: {r['point_estimate_pct']:.2f}%  "
              f"(95% CI: [{r['ci_95_lower_pct']:.2f}%, {r['ci_95_upper_pct']:.2f}%])")

    output = {
        "method": "Bootstrap resampling of TEST SET predictions (n=1000), using the "
                  "leak-free model/threshold (validation-tuned, not test-set-tuned)",
        "threshold_used": threshold,
        "metrics": results,
    }
    with open(CI_OUT, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved -> {CI_OUT}")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, name in zip(axes.flat, ["accuracy", "precision", "recall", "f1"]):
        arr = np.array(metrics_dist[name]) * 100
        r = results[name]
        ax.hist(arr, bins=40, color="steelblue", alpha=0.8)
        ax.axvline(r["point_estimate_pct"], color="red", lw=2, label=f"Point = {r['point_estimate_pct']:.2f}%")
        ax.axvline(r["ci_95_lower_pct"], color="gray", lw=1, linestyle="--")
        ax.axvline(r["ci_95_upper_pct"], color="gray", lw=1, linestyle="--",
                   label=f"95% CI: [{r['ci_95_lower_pct']:.2f}, {r['ci_95_upper_pct']:.2f}]")
        ax.set_title(name.capitalize())
        ax.legend(fontsize=8)
    plt.suptitle("Bootstrap Distributions (Leak-Free Threshold Procedure)")
    plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=300)
    plt.close()
    print(f"Saved -> {PLOT_OUT}")


if __name__ == "__main__":
    main()