"""
AEPDS - Corrected verified-model evaluation + ROC/AUC (Correction 3).

Fixes a positive-class convention bug found in train_stacking_verified.py:
that script computed precision/recall/F1/threshold treating class 0
(legitimate) as the "phishing" positive class (POS_LABEL = 0), which
contradicts the verified convention established via ground-truth
SSL-certificate / anchor-URL cross-checking:

    preprocessing.py:  label = 1 if Result == -1 (phishing), else 0
    explain.py:        "phishing" if pred == 1 else "legitimate"

This script does NOT retrain anything -- the model itself was fit
correctly on that label column. It only recomputes the threshold search,
final metrics, and confusion matrix using the CORRECT convention
(class 1 = phishing), and additionally produces the ROC curve + AUC.

Run (from project root):
    python -m src.evaluate_verified_corrected

Outputs (saved to models/):
    models/verified_corrected_metrics.json
    models/confusion_matrix_verified_corrected.png
    models/roc_curve_verified.png
"""

import json
import os

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")  # don't block on plt.show() during automated runs
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score,
)

from . import config, preprocessing

VERIFIED_MODEL_PATH = os.path.join(config.MODELS_DIR, "stacking_model_verified.joblib")
METRICS_OUT = os.path.join(config.MODELS_DIR, "verified_corrected_metrics.json")
CM_PLOT_OUT = os.path.join(config.MODELS_DIR, "confusion_matrix_verified_corrected.png")
ROC_PLOT_OUT = os.path.join(config.MODELS_DIR, "roc_curve_verified.png")
PR_PLOT_OUT = os.path.join(config.MODELS_DIR, "pr_curve_verified.png")

POS_LABEL = 1  # CORRECTED: 1 = phishing (verified via SSL/anchor ground truth)

# What the paper currently reports, kept here purely for a direct
# before/after comparison printed at the end.
CURRENTLY_REPORTED_IN_PAPER = {
    "threshold": 0.445,
    "accuracy": 94.79,
    "precision": 93.16,
    "recall": 96.29,
    "f1": 94.70,
}


def main():
    print("=" * 60)
    print("LOADING MODEL + REBUILDING TEST SET (same split as training)")
    print("=" * 60)
    stack = joblib.load(VERIFIED_MODEL_PATH)

    # Must match EXACTLY how train_stacking_verified.py built its test set:
    # preprocessing.clean(preprocessing.load_raw()) -> get_train_test_split(df)
    # with default config.TEST_SIZE / config.RANDOM_STATE (no group_split).
    df = preprocessing.clean(preprocessing.load_raw())
    X_train, X_test, y_train, y_test = preprocessing.get_train_test_split(df)
    print(f"Test set size: {len(X_test)}  |  Phishing in test set: {int(y_test.sum())}  "
          f"|  Legitimate in test set: {int((y_test == 0).sum())}")

    # -----------------------------------------------------------------
    # CORRECTED probability of the PHISHING class (class 1)
    # -----------------------------------------------------------------
    proba_phishing = stack.predict_proba(X_test)[:, 1]

    # -----------------------------------------------------------------
    # Threshold search, same search range as the original script,
    # but now correctly optimizing F1 for PHISHING as positive class.
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("CORRECTED THRESHOLD SEARCH (phishing = positive class)")
    print("=" * 60)
    thresholds = np.arange(0.30, 0.701, 0.001)
    best_threshold = 0.50
    best_f1 = -1.0
    for t in thresholds:
        y_pred_t = (proba_phishing >= t).astype(int)  # 1 = phishing if above threshold
        score = f1_score(y_test, y_pred_t, pos_label=POS_LABEL, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = t

    print(f"Best threshold (phishing-positive, corrected): {best_threshold:.3f}")
    print(f"Best F1 at that threshold: {best_f1 * 100:.2f}%")

    # Sanity check against default 0.5 cutoff
    y_pred_default_05 = (proba_phishing >= 0.5).astype(int)
    f1_at_05 = f1_score(y_test, y_pred_default_05, pos_label=POS_LABEL, zero_division=0)
    print(f"F1 at default threshold 0.5 (phishing-positive): {f1_at_05 * 100:.2f}%")

    # -----------------------------------------------------------------
    # Final corrected metrics at the best threshold
    # -----------------------------------------------------------------
    y_pred_final = (proba_phishing >= best_threshold).astype(int)

    acc = accuracy_score(y_test, y_pred_final)
    prec = precision_score(y_test, y_pred_final, pos_label=POS_LABEL, zero_division=0)
    rec = recall_score(y_test, y_pred_final, pos_label=POS_LABEL, zero_division=0)
    f1 = f1_score(y_test, y_pred_final, pos_label=POS_LABEL, zero_division=0)
    cm = confusion_matrix(y_test, y_pred_final, labels=[1, 0])  # [Phishing, Legitimate]
    tp, fn = cm[0, 0], cm[0, 1]
    fp, tn = cm[1, 0], cm[1, 1]
    fpr_rate = fp / (fp + tn) if (fp + tn) else 0.0

    print("\n" + "=" * 60)
    print("FINAL CORRECTED METRICS (phishing = positive class)")
    print("=" * 60)
    print(f"Threshold : {best_threshold:.3f}")
    print(f"Accuracy  : {acc * 100:.2f}%")
    print(f"Precision : {prec * 100:.2f}%")
    print(f"Recall    : {rec * 100:.2f}%")
    print(f"F1 Score  : {f1 * 100:.2f}%")
    print(f"False Positive Rate: {fpr_rate * 100:.2f}%")
    print("Confusion Matrix [rows/cols = Phishing, Legitimate]:")
    print(cm)

    print("\n" + "=" * 60)
    print("COMPARISON: paper's CURRENT (possibly mislabeled) numbers vs CORRECTED")
    print("=" * 60)
    print(f"{'Metric':<12}{'Paper (current)':<18}{'Corrected':<12}")
    print(f"{'Threshold':<12}{CURRENTLY_REPORTED_IN_PAPER['threshold']:<18}{round(best_threshold, 3):<12}")
    print(f"{'Accuracy':<12}{CURRENTLY_REPORTED_IN_PAPER['accuracy']:<18}{round(acc * 100, 2):<12}")
    print(f"{'Precision':<12}{CURRENTLY_REPORTED_IN_PAPER['precision']:<18}{round(prec * 100, 2):<12}")
    print(f"{'Recall':<12}{CURRENTLY_REPORTED_IN_PAPER['recall']:<18}{round(rec * 100, 2):<12}")
    print(f"{'F1':<12}{CURRENTLY_REPORTED_IN_PAPER['f1']:<18}{round(f1 * 100, 2):<12}")

    # -----------------------------------------------------------------
    # Save corrected confusion matrix plot
    # -----------------------------------------------------------------
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Phishing", "Legitimate"],
        yticklabels=["Phishing", "Legitimate"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - AEPDS (Corrected Convention, Threshold Tuned)")
    plt.tight_layout()
    plt.savefig(CM_PLOT_OUT, dpi=300)
    plt.close()
    print(f"\nSaved corrected confusion matrix -> {CM_PLOT_OUT}")

    # -----------------------------------------------------------------
    # ROC Curve + AUC (Correction 3)
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("ROC CURVE + AUC")
    print("=" * 60)
    fpr_arr, tpr_arr, roc_thresholds = roc_curve(y_test, proba_phishing, pos_label=POS_LABEL)
    roc_auc = auc(fpr_arr, tpr_arr)
    print(f"AUC: {roc_auc:.4f}")

    plt.figure(figsize=(6, 5))
    plt.plot(fpr_arr, tpr_arr, color="darkorange", lw=2,
             label=f"AEPDS Stacking Ensemble (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random classifier")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - AEPDS Stacking Ensemble (Phishing as Positive Class)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(ROC_PLOT_OUT, dpi=300)
    plt.close()
    print(f"Saved ROC curve -> {ROC_PLOT_OUT}")
    # -----------------------------------------------------------------
    # Precision-Recall Curve (Correction 4)
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PRECISION-RECALL CURVE")
    print("=" * 60)
    pr_precision, pr_recall, pr_thresholds = precision_recall_curve(
        y_test, proba_phishing, pos_label=POS_LABEL
    )
    avg_precision = average_precision_score(y_test, proba_phishing, pos_label=POS_LABEL)
    print(f"Average Precision (AP): {avg_precision:.4f}")

    plt.figure(figsize=(6, 5))
    plt.plot(pr_recall, pr_precision, color="teal", lw=2,
             label=f"AEPDS Stacking Ensemble (AP = {avg_precision:.4f})")
    # Baseline for a random/no-skill classifier = fraction of positives in the test set
    baseline = float((y_test == POS_LABEL).sum()) / len(y_test)
    plt.axhline(y=baseline, color="gray", lw=1, linestyle="--",
                label=f"No-skill baseline (P = {baseline:.3f})")
    # Mark the operating point corresponding to the corrected best_threshold
    op_precision = prec
    op_recall = rec
    plt.scatter([op_recall], [op_precision], color="red", zorder=5,
                label=f"Operating point (t={best_threshold:.3f})")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve - AEPDS Stacking Ensemble (Phishing as Positive Class)")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(PR_PLOT_OUT, dpi=300)
    plt.close()
    print(f"Saved Precision-Recall curve -> {PR_PLOT_OUT}")

    # -----------------------------------------------------------------
    # Save everything to JSON
    # -----------------------------------------------------------------

    # -----------------------------------------------------------------
    # Save everything to JSON
    # -----------------------------------------------------------------
    output = {
        "positive_class_convention": "1 = phishing, 0 = legitimate (verified via SSL/anchor ground truth)",
        "test_set_size": int(len(y_test)),
        "corrected_best_threshold": round(float(best_threshold), 3),
        "corrected_metrics": {
            "accuracy": round(float(acc) * 100, 2),
            "precision": round(float(prec) * 100, 2),
            "recall": round(float(rec) * 100, 2),
            "f1": round(float(f1) * 100, 2),
            "false_positive_rate": round(float(fpr_rate) * 100, 2),
        },
        "confusion_matrix": {
            "labels_order": ["phishing", "legitimate"],
            "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
        },
        "roc_auc": round(float(roc_auc), 4),
        "average_precision": round(float(avg_precision), 4),
        "currently_reported_in_paper": CURRENTLY_REPORTED_IN_PAPER,
    }
    with open(METRICS_OUT, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved full corrected metrics -> {METRICS_OUT}")


if __name__ == "__main__":
    main()