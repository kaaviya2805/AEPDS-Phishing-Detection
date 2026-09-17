"""
AEPDS - Leak-free threshold tuning (Supervisor Round 2, Correction #1).

FIXES: evaluate_verified_corrected.py tuned the decision threshold by
maximizing F1 directly on y_test, then reported metrics on that same
y_test. This is test-set leakage.

FIX: carve a validation split out of the TRAINING data only. Refit the
stacking ensemble on a train-fit subset (not touching validation or
test). Tune the threshold on the validation split. Apply that FIXED
threshold to the test set exactly once, for final reporting.

    Full data
    +-- Train (80%)
    |     +-- Train-fit (80% of train, ~64% of total) -> model fits here
    |     +-- Validation (20% of train, ~16% of total) -> threshold tuned here
    +-- Test (20%)                                        -> touched ONCE, at the end

Run (from project root):
    python -m src.evaluate_leakfree_threshold

Outputs (saved to models/):
    models/leakfree_corrected_metrics.json
    models/leakfree_confusion_matrix.png
    models/leakfree_roc_curve.png
    models/leakfree_pr_curve.png
"""

import json
import os

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score,
)
from xgboost import XGBClassifier

from . import config, preprocessing

POS_LABEL = 1  # phishing (verified convention)
SEED = config.RANDOM_STATE
VALIDATION_FRACTION_OF_TRAIN = 0.20  # 20% of the 80% train split -> 16% of total

# Same fixed XGBoost hyperparameters as the paper's verified model,
# so this is an apples-to-apples refit, not a re-tuned model.
FIXED_XGB_PARAMS = dict(learning_rate=0.084, max_depth=10, n_estimators=329,
                         eval_metric="logloss", random_state=SEED, n_jobs=-1)

OUT_JSON = os.path.join(config.MODELS_DIR, "leakfree_corrected_metrics.json")
CM_PLOT = os.path.join(config.MODELS_DIR, "leakfree_confusion_matrix.png")
ROC_PLOT = os.path.join(config.MODELS_DIR, "leakfree_roc_curve.png")
PR_PLOT = os.path.join(config.MODELS_DIR, "leakfree_pr_curve.png")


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
    print("STEP 1: LOAD DATA, BUILD 3-WAY SPLIT (train-fit / validation / test)")
    print("=" * 60)
    df = preprocessing.clean(preprocessing.load_raw())
    X_train_full, X_test, y_train_full, y_test = preprocessing.get_train_test_split(df)
    X_train_full = X_train_full[config.ALL_FEATURES]
    X_test = X_test[config.ALL_FEATURES]

    # Carve validation out of the TRAINING data only. X_test/y_test are
    # not touched again until the very final evaluation step below.
    X_trainfit, X_val, y_trainfit, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=VALIDATION_FRACTION_OF_TRAIN,
        random_state=SEED,
        stratify=y_train_full,
    )
    print(f"Train-fit: {len(X_trainfit)}  Validation: {len(X_val)}  Test: {len(X_test)}")
    print(f"(Test set touched only at the final evaluation step below)")

    print("\n" + "=" * 60)
    print("STEP 2: FIT STACKING ENSEMBLE ON TRAIN-FIT ONLY")
    print("=" * 60)
    stack = build_stack()
    stack.fit(X_trainfit, y_trainfit)
    print("Model fit complete.")

    print("\n" + "=" * 60)
    print("STEP 3: TUNE THRESHOLD ON VALIDATION SET (test set NOT used here)")
    print("=" * 60)
    proba_val = stack.predict_proba(X_val)[:, POS_LABEL]
    thresholds = np.arange(0.10, 0.901, 0.001)
    best_threshold = 0.50
    best_val_f1 = -1
    for t in thresholds:
        y_pred_t = (proba_val >= t).astype(int)
        score = f1_score(y_val, y_pred_t, pos_label=POS_LABEL, zero_division=0)
        if score > best_val_f1:
            best_val_f1 = score
            best_threshold = t
    print(f"Best threshold found on VALIDATION set: {best_threshold:.3f}")
    print(f"Validation F1 at this threshold: {best_val_f1 * 100:.2f}%")

    print("\n" + "=" * 60)
    print("STEP 4: APPLY FIXED THRESHOLD TO TEST SET -- ONE TIME, FINAL EVALUATION")
    print("=" * 60)
    proba_test = stack.predict_proba(X_test)[:, POS_LABEL]
    y_pred_test = (proba_test >= best_threshold).astype(int)

    acc = accuracy_score(y_test, y_pred_test)
    prec = precision_score(y_test, y_pred_test, pos_label=POS_LABEL, zero_division=0)
    rec = recall_score(y_test, y_pred_test, pos_label=POS_LABEL, zero_division=0)
    f1 = f1_score(y_test, y_pred_test, pos_label=POS_LABEL, zero_division=0)
    cm = confusion_matrix(y_test, y_pred_test, labels=[1, 0])
    tp, fn = cm[0, 0], cm[0, 1]
    fp, tn = cm[1, 0], cm[1, 1]
    fpr_rate = fp / (fp + tn) if (fp + tn) else 0.0

    print(f"Threshold used (fixed, from validation): {best_threshold:.3f}")
    print(f"TEST SET Accuracy  : {acc * 100:.2f}%")
    print(f"TEST SET Precision : {prec * 100:.2f}%")
    print(f"TEST SET Recall    : {rec * 100:.2f}%")
    print(f"TEST SET F1        : {f1 * 100:.2f}%")
    print(f"False Positive Rate: {fpr_rate * 100:.2f}%")
    print("Confusion Matrix [Phishing, Legitimate]:")
    print(cm)

    # -----------------------------------------------------------------
    # Confusion matrix plot
    # -----------------------------------------------------------------
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Phishing", "Legitimate"], yticklabels=["Phishing", "Legitimate"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - Leak-Free Threshold (t={best_threshold:.3f}, tuned on validation)")
    plt.tight_layout()
    plt.savefig(CM_PLOT, dpi=300)
    plt.close()
    print(f"\nSaved confusion matrix -> {CM_PLOT}")

    # -----------------------------------------------------------------
    # ROC / AUC (computed on test set, using leak-free-fitted model)
    # -----------------------------------------------------------------
    fpr_arr, tpr_arr, _ = roc_curve(y_test, proba_test, pos_label=POS_LABEL)
    roc_auc = auc(fpr_arr, tpr_arr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr_arr, tpr_arr, color="darkorange", lw=2, label=f"Leak-free model (AUC={roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Leak-Free Threshold Procedure")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(ROC_PLOT, dpi=300)
    plt.close()
    print(f"Saved ROC curve -> {ROC_PLOT}")

    # -----------------------------------------------------------------
    # PR / AP
    # -----------------------------------------------------------------
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, proba_test, pos_label=POS_LABEL)
    avg_precision = average_precision_score(y_test, proba_test, pos_label=POS_LABEL)
    plt.figure(figsize=(6, 5))
    plt.plot(pr_recall, pr_precision, color="teal", lw=2, label=f"Leak-free model (AP={avg_precision:.4f})")
    plt.scatter([rec], [prec], color="red", zorder=5, label=f"Operating point (t={best_threshold:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve - Leak-Free Threshold Procedure")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(PR_PLOT, dpi=300)
    plt.close()
    print(f"Saved PR curve -> {PR_PLOT}")

    # -----------------------------------------------------------------
    # Save everything, including a direct comparison to the OLD (leaky) numbers
    # -----------------------------------------------------------------
    old_leaky_path = os.path.join(config.MODELS_DIR, "verified_corrected_metrics.json")
    old_leaky = None
    if os.path.exists(old_leaky_path):
        with open(old_leaky_path) as f:
            old_leaky = json.load(f)

    output = {
        "method": "3-way split: train-fit (model fitting) / validation (threshold tuning) / "
                  "test (final evaluation, touched exactly once)",
        "split_sizes": {
            "train_fit": len(X_trainfit), "validation": len(X_val), "test": len(X_test),
        },
        "threshold_tuned_on_validation": round(float(best_threshold), 3),
        "validation_f1_at_threshold": round(float(best_val_f1) * 100, 2),
        "leakfree_test_metrics": {
            "accuracy": round(float(acc) * 100, 2),
            "precision": round(float(prec) * 100, 2),
            "recall": round(float(rec) * 100, 2),
            "f1": round(float(f1) * 100, 2),
            "false_positive_rate": round(float(fpr_rate) * 100, 2),
        },
        "confusion_matrix": {"tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn)},
        "roc_auc": round(float(roc_auc), 4),
        "average_precision": round(float(avg_precision), 4),
        "previous_leaky_threshold_and_metrics_for_comparison": old_leaky.get("corrected_best_threshold") and {
            "threshold": old_leaky.get("corrected_best_threshold"),
            "metrics": old_leaky.get("corrected_metrics"),
        } if old_leaky else "models/verified_corrected_metrics.json not found -- run Correction 3 first for a comparison",
    }
    with open(OUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved full leak-free results -> {OUT_JSON}")

    if old_leaky:
        print("\n" + "=" * 60)
        print("COMPARISON: OLD (test-set-tuned, leaky) vs NEW (validation-tuned, leak-free)")
        print("=" * 60)
        old_m = old_leaky.get("corrected_metrics", {})
        print(f"{'Metric':<12}{'Old (leaky)':<15}{'New (leak-free)':<18}")
        print(f"{'Threshold':<12}{old_leaky.get('corrected_best_threshold'):<15}{round(best_threshold,3):<18}")
        for k in ["accuracy", "precision", "recall", "f1"]:
            print(f"{k.capitalize():<12}{old_m.get(k, 'N/A'):<15}{output['leakfree_test_metrics'][k]:<18}")


if __name__ == "__main__":
    main()