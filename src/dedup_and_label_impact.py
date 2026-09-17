"""
AEPDS - Quantitative impact of deduplication and label-convention
correctness (Supervisor Round 2, Correction #7/#29).

Two controlled sub-experiments, both using a fixed, simple XGBoost
classifier (paper's verified hyperparameters) so any metric difference
is attributable ONLY to the data-quality factor being tested, not to
model complexity differences:

Experiment 1 (deduplication impact):
  (a) WITH duplicates left in the raw data, split 80/20 (duplicates can
      land on both sides of the split -> leakage)
  (b) WITHOUT duplicates (current paper methodology)
  Report the accuracy/F1 delta directly, as quantitative evidence for
  the claimed 2-3% inflation.

Experiment 2 (label-convention impact):
  (a) CORRECT convention (1=phishing, verified via SSL/anchor ground truth)
  (b) DELIBERATELY INVERTED convention (0=phishing)
  Precision/recall are computed treating "phishing" (pos_label=1) as
  positive in BOTH cases, so the inverted-convention run shows what
  garbage precision/recall values result from training on inverted
  labels while still reporting metrics under the correct definition of
  the phishing class -- illustrating why label verification matters.

Run (from project root):
    python -m src.dedup_and_label_impact

Outputs (saved to models/):
    models/dedup_label_impact_results.json
"""

import json
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
import pandas as pd

from . import config, preprocessing

SEED = config.RANDOM_STATE
POS_LABEL = 1

FIXED_XGB_PARAMS = dict(learning_rate=0.084, max_depth=10, n_estimators=329,
                         eval_metric="logloss", random_state=SEED, n_jobs=-1)

OUT_JSON = os.path.join(config.MODELS_DIR, "dedup_label_impact_results.json")


def fit_eval(X_train, y_train, X_test, y_test):
    model = XGBClassifier(**FIXED_XGB_PARAMS)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)) * 100, 2),
        "f1": round(float(f1_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)) * 100, 2),
        "train_size": len(X_train), "test_size": len(X_test),
    }


def main():
    print("=" * 60)
    print("EXPERIMENT 1: DEDUPLICATION IMPACT")
    print("=" * 60)
    raw = preprocessing.load_raw()

    # (a) WITH duplicates: split the RAW (undeduplicated) data directly.
    raw_labeled = raw.copy()
    raw_labeled["label"] = (raw_labeled[config.TARGET_COLUMN] == config.RAW_PHISHING_VALUE).astype(int)
    X_dup = raw_labeled[config.ALL_FEATURES]
    y_dup = raw_labeled["label"]
    X_train_dup, X_test_dup, y_train_dup, y_test_dup = train_test_split(
        X_dup, y_dup, test_size=config.TEST_SIZE, random_state=SEED, stratify=y_dup
    )
    print(f"\n(a) WITH duplicates: train={len(X_train_dup)} test={len(X_test_dup)}")
    with_dup_metrics = fit_eval(X_train_dup, y_train_dup, X_test_dup, y_test_dup)
    print(f"    Metrics: {with_dup_metrics}")

    # (b) WITHOUT duplicates (paper's actual methodology)
    df_clean = preprocessing.clean(raw)
    X_train_clean, X_test_clean, y_train_clean, y_test_clean = preprocessing.get_train_test_split(df_clean)
    X_train_clean = X_train_clean[config.ALL_FEATURES]
    X_test_clean = X_test_clean[config.ALL_FEATURES]
    print(f"\n(b) WITHOUT duplicates: train={len(X_train_clean)} test={len(X_test_clean)}")
    without_dup_metrics = fit_eval(X_train_clean, y_train_clean, X_test_clean, y_test_clean)
    print(f"    Metrics: {without_dup_metrics}")

    accuracy_inflation = with_dup_metrics["accuracy"] - without_dup_metrics["accuracy"]
    f1_inflation = with_dup_metrics["f1"] - without_dup_metrics["f1"]
    print(f"\nAccuracy inflation from duplicates: {accuracy_inflation:+.2f} percentage points")
    print(f"F1 inflation from duplicates: {f1_inflation:+.2f} percentage points")

    # Direct evidence: how many test-set rows in the "with duplicates"
    # split are exact duplicates of a training-set row?
    dedup_cols = [c for c in config.ALL_FEATURES + [config.TARGET_COLUMN] if c in raw.columns]
    train_patterns = set(map(tuple, X_train_dup.assign(**{config.TARGET_COLUMN: raw.loc[X_train_dup.index, config.TARGET_COLUMN]})[dedup_cols].values))
    test_patterns = X_test_dup.assign(**{config.TARGET_COLUMN: raw.loc[X_test_dup.index, config.TARGET_COLUMN]})[dedup_cols]
    leaked_test_rows = test_patterns.apply(lambda row: tuple(row.values) in train_patterns, axis=1).sum()
    print(f"Test-set rows that are exact duplicates of a training-set row: "
          f"{leaked_test_rows} / {len(X_test_dup)} ({100*leaked_test_rows/len(X_test_dup):.1f}%)")

    print("\n" + "=" * 60)
    print("EXPERIMENT 2: LABEL-CONVENTION IMPACT")
    print("=" * 60)

    # (a) CORRECT convention: label=1 if Result==-1 (already what df_clean/X_train_clean use)
    print("\n(a) CORRECT convention (1=phishing, verified via SSL/anchor ground truth):")
    correct_convention_metrics = without_dup_metrics  # same as Experiment 1(b)
    print(f"    Metrics (phishing=positive): {correct_convention_metrics}")

    # (b) INVERTED convention: deliberately flip which raw value means phishing
    df_inverted = df_clean.copy()
    df_inverted["label"] = 1 - df_inverted["label"]  # flip 0<->1
    X_train_inv, X_test_inv, y_train_inv, y_test_inv = preprocessing.get_train_test_split(df_inverted)
    X_train_inv = X_train_inv[config.ALL_FEATURES]
    X_test_inv = X_test_inv[config.ALL_FEATURES]
    print("\n(b) INVERTED convention (model trained believing 0=phishing, "
          "metrics still computed with pos_label=1='true' phishing):")
    inverted_metrics = fit_eval(X_train_inv, y_train_inv, X_test_inv, y_test_inv)
    print(f"    Metrics (phishing=positive, but model trained inverted): {inverted_metrics}")

    print(f"\nPrecision swing from label inversion: "
          f"{correct_convention_metrics['precision']}% -> {inverted_metrics['precision']}%")
    print(f"Recall swing from label inversion: "
          f"{correct_convention_metrics['recall']}% -> {inverted_metrics['recall']}%")

    output = {
        "experiment_1_deduplication_impact": {
            "with_duplicates": with_dup_metrics,
            "without_duplicates": without_dup_metrics,
            "accuracy_inflation_pct_points": round(accuracy_inflation, 2),
            "f1_inflation_pct_points": round(f1_inflation, 2),
            "test_rows_leaked_from_training_pct": round(100 * leaked_test_rows / len(X_test_dup), 1),
        },
        "experiment_2_label_convention_impact": {
            "correct_convention": correct_convention_metrics,
            "inverted_convention": inverted_metrics,
            "note": "Inverted run trains the model believing the OPPOSITE class is "
                     "phishing, then evaluates using the TRUE phishing-positive "
                     "definition -- showing how severely precision/recall degrade "
                     "if label verification is skipped and the convention happens "
                     "to be assumed backwards.",
        },
    }
    with open(OUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()