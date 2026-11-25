"""
AEPDS - VERIFIED Stacking Ensemble

Reproduces the stacking experiment using the ORIGINAL XGBoost
hyperparameters reported in the paper:

    learning_rate = 0.084
    max_depth = 10
    n_estimators = 329

Run:
    python -m src.train_stacking_verified
"""

import random
import numpy as np
import joblib
import os
import json
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    StackingClassifier,
)

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from . import preprocessing, config


def train_stacking_verified():

    # -------------------------------------------------------
    # Reproducibility
    # -------------------------------------------------------
    SEED = 42

    np.random.seed(SEED)
    random.seed(SEED)

    # -------------------------------------------------------
    # Load exactly the same cleaned dataset
    # -------------------------------------------------------
    df = preprocessing.clean(preprocessing.load_raw())

    X = df[config.ALL_FEATURES]
    y = df["label"]

    print("=" * 60)
    print("DATASET CHECK")
    print("=" * 60)
    print("X shape:", X.shape)
    print("\nClass distribution:")
    print(y.value_counts())

    # -------------------------------------------------------
    # Same train/test split used in the paper
    # -------------------------------------------------------
    X_train, X_test, y_train, y_test = preprocessing.get_train_test_split(df)
    X_train_fit, X_val, y_train_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=SEED,
        stratify=y_train
    )

    print("\nTraining samples :", len(X_train))
    print("Testing samples  :", len(X_test))

    # -------------------------------------------------------
    # ORIGINAL XGBoost parameters from paper
    # -------------------------------------------------------
    xgb = XGBClassifier(
        learning_rate=0.084,
        max_depth=10,
        n_estimators=329,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )

    rf = RandomForestClassifier(
        random_state=SEED,
        n_jobs=-1,
    )

    et = ExtraTreesClassifier(
        random_state=SEED,
        n_jobs=-1,
    )

    meta = LogisticRegression(
        max_iter=1000,
        random_state=SEED,
    )

    print("\nTraining base models...")

    xgb.fit(X_train, y_train)
    rf.fit(X_train, y_train)
    et.fit(X_train, y_train)

    print("Training stacking ensemble...")

    stack = StackingClassifier(
        estimators=[
            ("xgb", xgb),
            ("rf", rf),
            ("et", et),
        ],
        final_estimator=meta,
        cv=5,
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=-1,
    )

    stack.fit(X_train_fit, y_train_fit)
    from sklearn.metrics import (
        f1_score, precision_score, recall_score,
        accuracy_score, confusion_matrix
    )

    # Correct mapping: 0 = Legitimate, 1 = Phishing
    POS_LABEL = 1

    # Select threshold using validation data only
    y_proba_val = stack.predict_proba(X_val)[:, 1]

    thresholds = np.arange(0.10, 0.901, 0.001)
    best_threshold = 0.5
    best_f1 = -1

    for t in thresholds:
        pred_val = (y_proba_val >= t).astype(int)

        score = f1_score(
            y_val,
            pred_val,
            pos_label=POS_LABEL,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = t

    print("\nVALIDATION THRESHOLD RESULTS")
    print("Best threshold:", round(best_threshold, 3))
    print("Validation F1:", round(best_f1 * 100, 2), "%")

    # Final evaluation on untouched test data
    y_proba_test = stack.predict_proba(X_test)[:, 1]
    y_pred_final = (y_proba_test >= best_threshold).astype(int)

    acc = accuracy_score(y_test, y_pred_final)
    prec = precision_score(y_test, y_pred_final, pos_label=1)
    rec = recall_score(y_test, y_pred_final, pos_label=1)
    f1 = f1_score(y_test, y_pred_final, pos_label=1)

    cm = confusion_matrix(y_test, y_pred_final, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn)

    print("\nFINAL TEST RESULTS")
    print("Threshold:", round(best_threshold, 3))
    print("Accuracy :", round(acc * 100, 2), "%")
    print("Precision:", round(prec * 100, 2), "%")
    print("Recall   :", round(rec * 100, 2), "%")
    print("F1-score :", round(f1 * 100, 2), "%")
    print("FPR      :", round(fpr * 100, 2), "%")
    print("Confusion Matrix [Legitimate, Phishing]:")
    print(cm)
    print("\n=== FINAL, CORRECTED TUNED METRICS (Phishing = positive class) ===")
    print("Threshold:", round(best_threshold, 3))
    print("Accuracy :", round(acc*100, 2), "%")
    print("Precision:", round(prec*100, 2), "%")
    print("Recall   :", round(rec*100, 2), "%")
    print("F1 Score :", round(f1*100, 2), "%")
    print("Confusion Matrix (rows/cols = [Legitimate, Phishing]):\n", cm)

    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn)
    print("False Positive Rate:", round(fpr*100, 2), "%")

    # ==========================================================
# Save Confusion Matrix Figure
# ==========================================================

    plt.figure(figsize=(6,5))

    sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Phishing"],
    yticklabels=["Legitimate", "Phishing"]
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - AEPDS Stacking Ensemble (Threshold Tuned)")

    plt.tight_layout()

    # Save image
    plt.savefig("confusion_matrix_threshold_tuned.png", dpi=300)

    print("\nImage saved as:")
    print("confusion_matrix_threshold_tuned.png")

    plt.show()

    # -------------------------------------------------------
    # Save verified model
    # -------------------------------------------------------
    model_path = os.path.join(
        config.MODELS_DIR,
        "stacking_model_verified.joblib",
    )

    joblib.dump(stack, model_path)
    threshold_path = os.path.join(
        config.MODELS_DIR,
        "verified_threshold.json"
    )

    with open(threshold_path, "w") as f:
        json.dump({
            "phishing_threshold": float(best_threshold),
            "positive_class": 1,
            "class_mapping": {
                "0": "legitimate",
                "1": "phishing"
            },
            "selection": "validation_set"
        }, f, indent=4)

    print("Threshold saved to:", threshold_path)

    print("\nVerified stacking model saved to:")
    print(model_path)

    # -------------------------------------------------------
    # Individual model predictions
    # -------------------------------------------------------
    xgb_pred = xgb.predict(X_test)
    rf_pred = rf.predict(X_test)
    et_pred = et.predict(X_test)
    stack_pred = stack.predict(X_test)

    # -------------------------------------------------------
    # Individual F1 Scores
    # -------------------------------------------------------
    print("\n" + "=" * 60)
    print("INDIVIDUAL MODEL SCORES")
    print("=" * 60)

    print(f"XGBoost F1      : {f1_score(y_test, xgb_pred)*100:.2f}%")
    print(f"RandomForest F1 : {f1_score(y_test, rf_pred)*100:.2f}%")
    print(f"ExtraTrees F1   : {f1_score(y_test, et_pred)*100:.2f}%")
    print(f"Stacking F1     : {f1_score(y_test, stack_pred)*100:.2f}%")

    # -------------------------------------------------------
    # Diagnostic
    # -------------------------------------------------------
    print("\n" + "=" * 60)
    print("STACKING DIAGNOSTIC")
    print("=" * 60)

    identical = (stack_pred == xgb_pred).all()

    print("Stack predictions identical to XGBoost:", identical)
    print(
        "Number of different predictions:",
        (stack_pred != xgb_pred).sum(),
        "out of",
        len(y_test),
    )

    # -------------------------------------------------------
    # Metrics
    # -------------------------------------------------------
    acc = accuracy_score(y_test, stack_pred)
    prec = precision_score(y_test, stack_pred)
    rec = recall_score(y_test, stack_pred)
    f1 = f1_score(y_test, stack_pred)

    cm = confusion_matrix(y_test, stack_pred)

    print("\n" + "=" * 60)
    print("STACKING ENSEMBLE RESULTS")
    print("=" * 60)

    print(f"Accuracy : {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}%")
    print(f"Recall   : {rec*100:.2f}%")
    print(f"F1 Score : {f1*100:.2f}%")

    print("\nConfusion Matrix")
    print(cm)

    tn, fp, fn, tp = cm.ravel()

    print("\nTN =", tn)
    print("FP =", fp)
    print("FN =", fn)
    print("TP =", tp)

    fpr = fp / (fp + tn)

    print(f"\nFalse Positive Rate: {fpr*100:.2f}%")

    # -------------------------------------------------------
    # Plot confusion matrix
    # -------------------------------------------------------
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Legitimate", "Phishing"]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    disp.plot(
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )

    plt.title("Verified Stacking Ensemble")

    plt.tight_layout()

    image_path = os.path.join(
        config.MODELS_DIR,
        "verified_confusion_matrix.png",
    )

    plt.savefig(
        image_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    print("\nConfusion matrix saved to:")
    print(image_path)


if __name__ == "__main__":
    train_stacking_verified()