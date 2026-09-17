"""
AEPDS - Add standard deviations to Tables X/XI (Supervisor Round 2, #23).

Reuses models/error_analysis_misclassified.csv (Correction 6) to compute
std dev alongside the existing mean SHAP values, and reports explicit
sample sizes (n) for each group -- addressing the reviewer's request for
variability evidence given the small FN/FP sample sizes.

Run (from project root):
    python -m src.error_analysis_stddev

Outputs (saved to models/):
    models/error_analysis_with_stddev.csv
"""

import os
import pandas as pd
import numpy as np
import shap
import joblib

from . import config, preprocessing

MISCLASSIFIED_CSV = os.path.join(config.MODELS_DIR, "error_analysis_misclassified.csv")
VERIFIED_MODEL_PATH = os.path.join(config.MODELS_DIR, "stacking_model_verified.joblib")
OUT_CSV = os.path.join(config.MODELS_DIR, "error_analysis_with_stddev.csv")

POS_LABEL = 1
BACKGROUND_SIZE = 50
KEY_FEATURES = ["SSLfinal_State", "Request_URL", "URL_of_Anchor", "having_IP_Address",
                 "web_traffic", "SFH", "Prefix_Suffix", "Links_in_tags", "having_Sub_Domain"]


def phishing_proba_fn(model):
    def f(X):
        X_df = pd.DataFrame(X, columns=config.ALL_FEATURES)
        return model.predict_proba(X_df)[:, POS_LABEL]
    return f


def main():
    if not os.path.exists(MISCLASSIFIED_CSV):
        raise FileNotFoundError(f"{MISCLASSIFIED_CSV} not found. Run error_analysis.py "
                                 "(Correction 6) first, or tell me and I'll fold this into a rerun.")

    misclassified = pd.read_csv(MISCLASSIFIED_CSV)
    fn = misclassified[misclassified["error_type"] == "FN_missed_phishing"]
    fp = misclassified[misclassified["error_type"] == "FP_false_alarm"]
    print(f"FN (missed phishing) sample size: n={len(fn)}")
    print(f"FP (false alarm) sample size: n={len(fp)}")

    # Need TP/TN comparison groups with per-sample SHAP values too --
    # recompute SHAP for a matched sample of TP/TN rows for std dev comparison.
    model = joblib.load(VERIFIED_MODEL_PATH)
    df = preprocessing.clean(preprocessing.load_raw())
    _, X_test, _, y_test = preprocessing.get_train_test_split(df)
    X_test = X_test[config.ALL_FEATURES].reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    proba = model.predict_proba(X_test)[:, POS_LABEL]
    # NOTE: uses the paper's reported threshold; update to your final
    # leak-free threshold value if you want this to match Correction A.
    threshold = 0.309
    y_pred = (proba >= threshold).astype(int)

    tp_mask = (y_test == 1) & (y_pred == 1)
    tn_mask = (y_test == 0) & (y_pred == 0)
    tp_idx = X_test[tp_mask].sample(n=min(100, tp_mask.sum()), random_state=42).index.tolist()
    tn_idx = X_test[tn_mask].sample(n=min(100, tn_mask.sum()), random_state=42).index.tolist()

    rng_idx = tp_idx + tn_idx
    background = X_test.sample(n=BACKGROUND_SIZE, random_state=42)
    f = phishing_proba_fn(model)
    masker = shap.maskers.Independent(background, max_samples=BACKGROUND_SIZE)
    explainer = shap.Explainer(f, masker, feature_names=config.ALL_FEATURES)
    shap_vals = explainer(X_test.loc[rng_idx])

    tp_shap = pd.DataFrame(shap_vals.values[:len(tp_idx)], columns=config.ALL_FEATURES)
    tn_shap = pd.DataFrame(shap_vals.values[len(tp_idx):], columns=config.ALL_FEATURES)

    rows = []
    for feat in KEY_FEATURES:
        if feat not in fn.columns:
            continue
        rows.append({
            "feature": feat,
            "FN_mean": round(fn[feat].astype(float).mean(), 3) if len(fn) else None,
            "FN_std": round(fn[feat].astype(float).std(), 3) if len(fn) else None,
            "FN_n": len(fn),
            "TP_mean": round(tp_shap[feat].mean(), 3),
            "TP_std": round(tp_shap[feat].std(), 3),
            "TP_n": len(tp_shap),
            "FP_mean": round(fp[feat].astype(float).mean(), 3) if len(fp) else None,
            "FP_std": round(fp[feat].astype(float).std(), 3) if len(fp) else None,
            "FP_n": len(fp),
            "TN_mean": round(tn_shap[feat].mean(), 3),
            "TN_std": round(tn_shap[feat].std(), 3),
            "TN_n": len(tn_shap),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(out_df.to_string(index=False))
    print(f"\nSaved -> {OUT_CSV}")


if __name__ == "__main__":
    main()