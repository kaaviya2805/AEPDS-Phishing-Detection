"""
AEPDS - Error analysis on misclassified test-set samples (Correction 6).

Identifies every false positive and false negative from the CORRECTED
verified model/threshold (from Correction 3), describes their feature
patterns, and computes per-sample SHAP explanations (model-agnostic,
same approach as Correction 5, since StackingClassifier isn't supported
by shap.TreeExplainer).

Uses the corrected threshold saved by evaluate_verified_corrected.py so
this stays consistent with Corrections 3/4/5 rather than re-deriving its
own threshold.

Run (from project root):
    python -m src.error_analysis

Outputs (saved to models/):
    models/error_analysis_misclassified.csv
    models/error_analysis_feature_patterns.csv
    models/error_analysis_summary.json
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import shap

from . import config, preprocessing

VERIFIED_MODEL_PATH = os.path.join(config.MODELS_DIR, "stacking_model_verified.joblib")
CORRECTED_METRICS_PATH = os.path.join(config.MODELS_DIR, "verified_corrected_metrics.json")

MISCLASSIFIED_CSV = os.path.join(config.MODELS_DIR, "error_analysis_misclassified.csv")
PATTERNS_CSV = os.path.join(config.MODELS_DIR, "error_analysis_feature_patterns.csv")
SUMMARY_JSON = os.path.join(config.MODELS_DIR, "error_analysis_summary.json")

POS_LABEL = 1  # phishing (verified convention)
RANDOM_STATE = config.RANDOM_STATE
BACKGROUND_SIZE = 50
TOP_K_SHAP_REASONS = 5


def phishing_proba_fn(model):
    def f(X):
        X_df = pd.DataFrame(X, columns=config.ALL_FEATURES)
        return model.predict_proba(X_df)[:, POS_LABEL]
    return f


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
    y_test = y_test.reset_index(drop=True)

    proba_phishing = model.predict_proba(X_test)[:, POS_LABEL]
    y_pred = (proba_phishing >= threshold).astype(int)

    # -----------------------------------------------------------------
    # Identify FP / FN
    # -----------------------------------------------------------------
    fn_mask = (y_test == 1) & (y_pred == 0)   # actual phishing, predicted legitimate
    fp_mask = (y_test == 0) & (y_pred == 1)   # actual legitimate, predicted phishing
    tp_mask = (y_test == 1) & (y_pred == 1)   # correctly caught phishing
    tn_mask = (y_test == 0) & (y_pred == 0)   # correctly identified legitimate

    fn_idx = X_test[fn_mask].index.tolist()
    fp_idx = X_test[fp_mask].index.tolist()

    print(f"\nFalse Negatives (missed phishing): {len(fn_idx)}")
    print(f"False Positives (false alarms):    {len(fp_idx)}")
    print(f"True Positives:                    {int(tp_mask.sum())}")
    print(f"True Negatives:                    {int(tn_mask.sum())}")

    # -----------------------------------------------------------------
    # Feature-level pattern comparison: misclassified vs correctly classified
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("FEATURE PATTERN COMPARISON")
    print("=" * 60)

    pattern_rows = []
    for feature in config.ALL_FEATURES:
        fn_mean = X_test.loc[fn_idx, feature].mean() if fn_idx else np.nan
        tp_mean = X_test.loc[tp_mask, feature].mean()
        fp_mean = X_test.loc[fp_idx, feature].mean() if fp_idx else np.nan
        tn_mean = X_test.loc[tn_mask, feature].mean()

        pattern_rows.append({
            "feature": feature,
            "mean_FN_missed_phishing": round(fn_mean, 3) if not np.isnan(fn_mean) else None,
            "mean_TP_caught_phishing": round(tp_mean, 3),
            "FN_vs_TP_gap": round(fn_mean - tp_mean, 3) if not np.isnan(fn_mean) else None,
            "mean_FP_false_alarm": round(fp_mean, 3) if not np.isnan(fp_mean) else None,
            "mean_TN_correct_legit": round(tn_mean, 3),
            "FP_vs_TN_gap": round(fp_mean - tn_mean, 3) if not np.isnan(fp_mean) else None,
        })

    patterns_df = pd.DataFrame(pattern_rows)
    patterns_df.to_csv(PATTERNS_CSV, index=False)
    print(f"Saved feature pattern comparison -> {PATTERNS_CSV}")

    # Rank features by |gap| to surface the most distinguishing ones
    fn_top = patterns_df.dropna(subset=["FN_vs_TP_gap"]).reindex(
        patterns_df["FN_vs_TP_gap"].abs().sort_values(ascending=False).index
    ).head(5)
    fp_top = patterns_df.dropna(subset=["FP_vs_TN_gap"]).reindex(
        patterns_df["FP_vs_TN_gap"].abs().sort_values(ascending=False).index
    ).head(5)

    print("\nTop 5 features distinguishing MISSED phishing (FN) from caught phishing (TP):")
    print(fn_top[["feature", "mean_FN_missed_phishing", "mean_TP_caught_phishing", "FN_vs_TP_gap"]]
          .to_string(index=False))

    print("\nTop 5 features distinguishing FALSE ALARMS (FP) from correct legit (TN):")
    print(fp_top[["feature", "mean_FP_false_alarm", "mean_TN_correct_legit", "FP_vs_TN_gap"]]
          .to_string(index=False))

    # -----------------------------------------------------------------
    # Per-sample SHAP explanations for misclassified rows
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("COMPUTING PER-SAMPLE SHAP EXPLANATIONS FOR MISCLASSIFIED ROWS")
    print("(this may take a few minutes)")
    print("=" * 60)

    rng = np.random.RandomState(RANDOM_STATE)
    background_idx = rng.choice(len(X_test), size=min(BACKGROUND_SIZE, len(X_test)), replace=False)
    background = X_test.iloc[background_idx]

    f = phishing_proba_fn(model)
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.Explainer(f, masker, feature_names=config.ALL_FEATURES)

    misclassified_idx = fn_idx + fp_idx
    X_misclassified = X_test.loc[misclassified_idx]
    shap_values = explainer(X_misclassified) if len(misclassified_idx) > 0 else None

    rows_out = []
    for pos, idx in enumerate(misclassified_idx):
        error_type = "FN_missed_phishing" if idx in fn_idx else "FP_false_alarm"
        row = X_test.loc[idx].to_dict()
        row["row_index"] = idx
        row["error_type"] = error_type
        row["true_label"] = "phishing" if y_test[idx] == 1 else "legitimate"
        row["predicted_label"] = "phishing" if y_pred[idx] == 1 else "legitimate"
        row["phishing_probability"] = round(float(proba_phishing[idx]), 4)

        if shap_values is not None:
            sv = shap_values.values[pos]
            order = np.argsort(-np.abs(sv))[:TOP_K_SHAP_REASONS]
            reasons = [
                f"{config.ALL_FEATURES[i]} (value={row[config.ALL_FEATURES[i]]}, shap={sv[i]:+.3f})"
                for i in order
            ]
            row["top_shap_reasons"] = "; ".join(reasons)

        rows_out.append(row)

    misclassified_df = pd.DataFrame(rows_out)
    misclassified_df.to_csv(MISCLASSIFIED_CSV, index=False)
    print(f"\nSaved full misclassified sample details -> {MISCLASSIFIED_CSV}")

    # -----------------------------------------------------------------
    # Summary JSON
    # -----------------------------------------------------------------
    summary = {
        "threshold_used": threshold,
        "test_set_size": int(len(y_test)),
        "false_negatives_count": len(fn_idx),
        "false_positives_count": len(fp_idx),
        "true_positives_count": int(tp_mask.sum()),
        "true_negatives_count": int(tn_mask.sum()),
        "top_features_distinguishing_missed_phishing": fn_top[
            ["feature", "mean_FN_missed_phishing", "mean_TP_caught_phishing", "FN_vs_TP_gap"]
        ].to_dict(orient="records"),
        "top_features_distinguishing_false_alarms": fp_top[
            ["feature", "mean_FP_false_alarm", "mean_TN_correct_legit", "FP_vs_TN_gap"]
        ].to_dict(orient="records"),
    }
    with open(SUMMARY_JSON, "w") as fjson:
        json.dump(summary, fjson, indent=2)
    print(f"Saved summary -> {SUMMARY_JSON}")


if __name__ == "__main__":
    main()