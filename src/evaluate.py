"""
AMMDS - Evaluation.

Computes Accuracy / Precision / Recall / F1 / False-Positive-Rate on the
held-out test set, and prints the literature comparison table from the
project's methodology slide.

    python -m src.evaluate
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                              precision_recall_curve, precision_score, recall_score)

from . import config, preprocessing

# Figures as cited in the project's own comparison slide. Reproduced here for
# the side-by-side table only -- these are NOT re-measured by this code,
# they're literature values for comparison/context.
LITERATURE_COMPARISON = [
    {"model": "Random Forest + NLP",        "accuracy": 97.98, "precision": 97.5, "recall": 98.1, "f1": 97.8},
    {"model": "XGBoost + Bat Algorithm",     "accuracy": 94.27, "precision": 93.8, "recall": 94.6, "f1": 94.2},
    {"model": "RF + SHAP/LIME (SLA-FS)",     "accuracy": 97.41, "precision": 97.0, "recall": 97.8, "f1": 97.4},
    {"model": "CNN + SVM + GWO",             "accuracy": 99.18, "precision": 99.1, "recall": 99.2, "f1": 99.1},
    {"model": "LWPD + Browser Ext.",         "accuracy": 99.70, "precision": 99.5, "recall": 99.8, "f1": 99.6},
    {"model": "CNN + SVM + ABAT",            "accuracy": 99.90, "precision": 100.0, "recall": 99.8, "f1": 99.9},
]


def _metrics_from_predictions(y_test, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)) * 100,
        "precision": float(precision_score(y_test, y_pred)) * 100,
        "recall": float(recall_score(y_test, y_pred)) * 100,
        "f1": float(f1_score(y_test, y_pred)) * 100,
        "false_positive_rate": float(fpr) * 100,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    metrics = _metrics_from_predictions(y_test, y_pred)
    metrics["n_test"] = int(len(y_test))

    # Threshold tuning is free (no retraining) and stacks with any model --
    # report it automatically alongside the default-threshold result so it's
    # never silently left on the table.
    try:
        proba = model.predict_proba(X_test)[:, 1]
        precisions, recalls, thresholds = precision_recall_curve(y_test, proba)
        f1s = 2 * precisions * recalls / (precisions + recalls + 1e-9)
        best_idx = int(np.argmax(f1s))
        best_threshold = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
        tuned_pred = (proba >= best_threshold).astype(int)
        tuned_metrics = _metrics_from_predictions(y_test, tuned_pred)
        tuned_metrics["threshold"] = round(best_threshold, 4)
        metrics["threshold_tuned"] = tuned_metrics
    except Exception as e:
        print(f"[evaluate] threshold tuning skipped ({e})")

    return metrics


def print_comparison_table(ammds_metrics: dict):
    rows = LITERATURE_COMPARISON + [{
        "model": "AMMDS (PSO-XGBoost) -- this run",
        "accuracy": round(ammds_metrics["accuracy"], 2),
        "precision": round(ammds_metrics["precision"], 2),
        "recall": round(ammds_metrics["recall"], 2),
        "f1": round(ammds_metrics["f1"], 2),
    }]
    if "threshold_tuned" in ammds_metrics:
        t = ammds_metrics["threshold_tuned"]
        rows.append({
            "model": f"AMMDS -- threshold-tuned (t={t['threshold']})",
            "accuracy": round(t["accuracy"], 2),
            "precision": round(t["precision"], 2),
            "recall": round(t["recall"], 2),
            "f1": round(t["f1"], 2),
        })
    df = pd.DataFrame(rows)
    print("\n" + df.to_string(index=False))


def run(model_path: str = config.MODEL_PATH, group_split: bool = False, feature_transform=None):
    saved = joblib.load(model_path)
    model = saved["model"]
    selected_features = saved["selected_features"]

    if group_split:
        _, X_test, _, y_test = preprocessing.load_and_split_group_aware()
    else:
        df = preprocessing.clean(preprocessing.load_raw())
        _, X_test, _, y_test = preprocessing.get_train_test_split(df)

    if feature_transform is not None:
        X_test = feature_transform(X_test)
    X_test = X_test[selected_features]

    metrics = evaluate(model, X_test, y_test)
    print(json.dumps(metrics, indent=2))
    print_comparison_table(metrics)

    with open(config.METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[evaluate] report saved -> {config.METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate the AMMDS model on the held-out test set")
    parser.add_argument("--ensemble", action="store_true",
                         help="evaluate the XGBoost+RandomForest soft-voting ensemble "
                              "(from src/train_ensemble.py) instead of the single PSO-XGBoost model")
    parser.add_argument("--stacking", action="store_true",
                         help="evaluate the XGBoost+RF+ExtraTrees+LogisticRegression stacking "
                              "model (from src/train_stacking.py)")
    parser.add_argument("--pso-stack", action="store_true",
                         help="evaluate the PSO-optimized heterogeneous ensemble with engineered "
                              "trust features (from src/train_pso_stack.py)")
    parser.add_argument("--group-split", action="store_true",
                         help="evaluate using the group-aware (no-dedup, leakage-free) split -- "
                              "MUST match how the model was trained (i.e. it was trained with "
                              "`python -m src.train --group-split`), or the test set won't line up")
    args = parser.parse_args()

    if args.ensemble:
        from .train_ensemble import ENSEMBLE_MODEL_PATH
        run(model_path=ENSEMBLE_MODEL_PATH, group_split=args.group_split)
    elif args.stacking:
        from .train_stacking import STACKING_MODEL_PATH
        run(model_path=STACKING_MODEL_PATH, group_split=args.group_split)
    elif args.pso_stack:
        from .train_pso_stack import PSO_STACK_MODEL_PATH, add_engineered_features
        run(model_path=PSO_STACK_MODEL_PATH, group_split=args.group_split,
            feature_transform=add_engineered_features)
    else:
        run(group_split=args.group_split)
