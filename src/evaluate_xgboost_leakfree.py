"""
AEPDS - Fair (leak-free, threshold-tuned) standalone PSO-XGBoost evaluation
(Supervisor Round 2, Correction #13).

Table XVII compares standalone PSO-XGBoost (default threshold=0.5)
against the stacking ensemble (tuned threshold). That's not apples to
apples. This script applies the IDENTICAL leak-free threshold-tuning
procedure used for the stacking ensemble (evaluate_leakfree_threshold.py)
to standalone XGBoost, using the same 3-way split, same seed, same
fixed hyperparameters -- so both numbers in the final comparison are
tuned the same way.

Run (from project root):
    python -m src.evaluate_xgboost_leakfree

Outputs (saved to models/):
    models/xgboost_leakfree_metrics.json
"""

import json
import os

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from xgboost import XGBClassifier

from . import config, preprocessing

POS_LABEL = 1
SEED = config.RANDOM_STATE
VALIDATION_FRACTION_OF_TRAIN = 0.20

FIXED_XGB_PARAMS = dict(learning_rate=0.084, max_depth=10, n_estimators=329,
                         eval_metric="logloss", random_state=SEED, n_jobs=-1)

STACK_LEAKFREE_PATH = os.path.join(config.MODELS_DIR, "leakfree_corrected_metrics.json")
OUT_JSON = os.path.join(config.MODELS_DIR, "xgboost_leakfree_metrics.json")


def main():
    print("=" * 60)
    print("REBUILDING IDENTICAL 3-WAY SPLIT (same seed as stacking ensemble)")
    print("=" * 60)
    df = preprocessing.clean(preprocessing.load_raw())
    X_train_full, X_test, y_train_full, y_test = preprocessing.get_train_test_split(df)
    X_train_full = X_train_full[config.ALL_FEATURES]
    X_test = X_test[config.ALL_FEATURES]

    X_trainfit, X_val, y_trainfit, y_val = train_test_split(
        X_train_full, y_train_full, test_size=VALIDATION_FRACTION_OF_TRAIN,
        random_state=SEED, stratify=y_train_full,
    )
    print(f"Train-fit: {len(X_trainfit)}  Validation: {len(X_val)}  Test: {len(X_test)}")

    print("\n" + "=" * 60)
    print("FITTING STANDALONE PSO-XGBOOST ON TRAIN-FIT ONLY")
    print("=" * 60)
    model = XGBClassifier(**FIXED_XGB_PARAMS)
    model.fit(X_trainfit, y_trainfit)

    print("\n" + "=" * 60)
    print("TUNING THRESHOLD ON VALIDATION SET")
    print("=" * 60)
    proba_val = model.predict_proba(X_val)[:, POS_LABEL]
    thresholds = np.arange(0.10, 0.901, 0.001)
    best_threshold, best_val_f1 = 0.50, -1
    for t in thresholds:
        y_pred_t = (proba_val >= t).astype(int)
        score = f1_score(y_val, y_pred_t, pos_label=POS_LABEL, zero_division=0)
        if score > best_val_f1:
            best_val_f1, best_threshold = score, t
    print(f"Best threshold (validation): {best_threshold:.3f}  (val F1={best_val_f1*100:.2f}%)")

    print("\n" + "=" * 60)
    print("FINAL TEST-SET EVALUATION (default 0.5 AND tuned threshold, for comparison)")
    print("=" * 60)
    proba_test = model.predict_proba(X_test)[:, POS_LABEL]

    def metrics_at(threshold):
        y_pred = (proba_test >= threshold).astype(int)
        return {
            "threshold": round(float(threshold), 3),
            "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
            "precision": round(float(precision_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)) * 100, 2),
            "recall": round(float(recall_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)) * 100, 2),
            "f1": round(float(f1_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)) * 100, 2),
        }

    default_metrics = metrics_at(0.5)
    tuned_metrics = metrics_at(best_threshold)
    print(f"Default (t=0.5)         : {default_metrics}")
    print(f"Tuned, leak-free (t={best_threshold:.3f}): {tuned_metrics}")

    # Disagreement analysis vs. stacking ensemble, if available
    disagreement_info = None
    if os.path.exists(STACK_LEAKFREE_PATH):
        print("\nNote: to compare per-sample disagreement against the stacking ensemble, "
              "re-run evaluate_leakfree_threshold.py's predictions alongside this script "
              "in the same session if you want an exact updated disagreement count "
              "(the existing '14 of 1,170' figure was computed under the old leaky "
              "procedure and should be treated as approximate until then).")

    output = {
        "method": "Standalone PSO-XGBoost, SAME leak-free 3-way split/threshold "
                  "procedure as the stacking ensemble (evaluate_leakfree_threshold.py)",
        "default_threshold_metrics": default_metrics,
        "tuned_leakfree_threshold_metrics": tuned_metrics,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved -> {OUT_JSON}")

    if os.path.exists(STACK_LEAKFREE_PATH):
        with open(STACK_LEAKFREE_PATH) as f:
            stack_results = json.load(f)
        stack_m = stack_results["leakfree_test_metrics"]
        print("\n" + "=" * 60)
        print("FAIR COMPARISON: STANDALONE XGBOOST vs STACKING ENSEMBLE (both leak-free, both tuned)")
        print("=" * 60)
        print(f"{'Metric':<12}{'XGBoost (tuned)':<18}{'Stacking (tuned)':<18}")
        for k in ["accuracy", "precision", "recall", "f1"]:
            print(f"{k.capitalize():<12}{tuned_metrics[k]:<18}{stack_m[k]:<18}")


if __name__ == "__main__":
    main()