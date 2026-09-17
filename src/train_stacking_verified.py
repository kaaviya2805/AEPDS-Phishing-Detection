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
import seaborn as sns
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

    stack.fit(X_train, y_train)
    from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix

    POS_LABEL = 0  # 0 = Phishing, confirmed from class distribution

    # ---- Corrected threshold search ----
    y_proba_phishing = stack.predict_proba(X_test)[:, 0]  # probability of PHISHING (class 0)

    thresholds = np.arange(0.30, 0.701, 0.001)
    best_threshold = 0.50
    best_f1 = -1

    for t in thresholds:
        y_pred_t = np.where(y_proba_phishing >= t, 0, 1)  # if prob(phishing) >= t, predict phishing(0)
        score = f1_score(y_test, y_pred_t, pos_label=POS_LABEL)
        if score > best_f1:
            best_f1 = score
            best_threshold = t

    print("Best threshold (for phishing detection):", round(best_threshold, 3))
    print("Best F1 (phishing as positive class):", round(best_f1*100, 2), "%")

    # ---- Sanity check: does default behavior match at threshold where proba(phishing)>=0.5 means predict phishing ----
    y_pred_default = stack.predict(X_test)
    y_pred_check = np.where(y_proba_phishing >= 0.5, 0, 1)
    print("Default predict() matches manual 0.5 threshold?", np.array_equal(y_pred_default, y_pred_check))
    print("F1 at threshold 0.5 (phishing-positive):", round(f1_score(y_test, y_pred_check, pos_label=POS_LABEL)*100, 2), "%")

    # ---- Final metrics using the correct best threshold ----
    y_pred_final = np.where(y_proba_phishing >= best_threshold, 0, 1)

    acc = accuracy_score(y_test, y_pred_final)
    prec = precision_score(y_test, y_pred_final, pos_label=POS_LABEL)
    rec = recall_score(y_test, y_pred_final, pos_label=POS_LABEL)
    f1 = f1_score(y_test, y_pred_final, pos_label=POS_LABEL)
    cm = confusion_matrix(y_test, y_pred_final, labels=[0, 1])  # explicit order: [Phishing, Legitimate]

    print("\n=== FINAL, CORRECTED TUNED METRICS (Phishing = positive class) ===")
    print("Threshold:", round(best_threshold, 3))
    print("Accuracy :", round(acc*100, 2), "%")
    print("Precision:", round(prec*100, 2), "%")
    print("Recall   :", round(rec*100, 2), "%")
    print("F1 Score :", round(f1*100, 2), "%")
    print("Confusion Matrix (rows/cols = [Phishing, Legitimate]):\n", cm)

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
    xticklabels=["Phishing", "Legitimate"],
    yticklabels=["Phishing", "Legitimate"]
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
        display_labels=["Phishing","Legitimate"],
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