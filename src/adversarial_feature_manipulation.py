"""
AEPDS - Adversarial feature-manipulation / evasion-sensitivity analysis
(Supervisor Round 4, #10).

Takes correctly-classified phishing test samples and perturbs the
top-ranked SHAP features toward their "safe" value (individually, and
cumulatively top-K), measuring how many samples flip prediction to
"legitimate" -- a proxy for how easily a motivated attacker could evade
detection by manipulating a small number of observable signals.

Run (from project root):
    python -m src.adversarial_feature_manipulation

Outputs (saved to models/):
    models/adversarial_manipulation_results.json
    models/adversarial_manipulation_results.csv
"""
import json
import os

import joblib
import pandas as pd

from . import config, preprocessing

VERIFIED_MODEL_PATH = os.path.join(config.MODELS_DIR, "stacking_model_verified.joblib")
OUT_JSON = os.path.join(config.MODELS_DIR, "adversarial_manipulation_results.json")
OUT_CSV = os.path.join(config.MODELS_DIR, "adversarial_manipulation_results.csv")

POS_LABEL = 1
THRESHOLD = 0.254  # update to your final leak-free threshold if different

# Top features from Table XII, with the value representing their "safe"
# / legitimate-looking state (1 = safe for these features in this schema).
TOP_FEATURES_SAFE_VALUE = {
    "SSLfinal_State": 1,
    "URL_of_Anchor": 1,
    "Prefix_Suffix": 1,
    "Links_in_tags": 1,
    "web_traffic": 1,
    "having_Sub_Domain": 1,
    "SFH": 1,
}


def main():
    model = joblib.load(VERIFIED_MODEL_PATH)
    df = preprocessing.clean(preprocessing.load_raw())
    _, X_test, _, y_test = preprocessing.get_train_test_split(df)
    X_test = X_test[config.ALL_FEATURES].reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    proba = model.predict_proba(X_test)[:, POS_LABEL]
    pred = (proba >= THRESHOLD).astype(int)

    # Correctly-classified phishing samples: true positives -- these are
    # the samples an attacker would want to evade detection on.
    tp_mask = (y_test == 1) & (pred == 1)
    tp_idx = X_test[tp_mask].index.tolist()
    print(f"Correctly-classified phishing samples (TP) to test evasion on: {len(tp_idx)}")

    results_single = {}
    for feat, safe_val in TOP_FEATURES_SAFE_VALUE.items():
        X_perturbed = X_test.loc[tp_idx].copy()
        X_perturbed[feat] = safe_val
        proba_p = model.predict_proba(X_perturbed)[:, POS_LABEL]
        pred_p = (proba_p >= THRESHOLD).astype(int)
        n_flipped = int((pred_p == 0).sum())
        results_single[feat] = {
            "n_tested": len(tp_idx),
            "n_flipped_to_legitimate": n_flipped,
            "flip_rate_pct": round(100 * n_flipped / len(tp_idx), 2),
        }
        print(f"Flipping {feat} alone -> {n_flipped}/{len(tp_idx)} "
              f"({results_single[feat]['flip_rate_pct']}%) flip to legitimate")

    # Cumulative: flip top-K features together, K = 1..len(features)
    ordered_feats = list(TOP_FEATURES_SAFE_VALUE.keys())  # already in importance order
    results_cumulative = {}
    for k in range(1, len(ordered_feats) + 1):
        feats_to_flip = ordered_feats[:k]
        X_perturbed = X_test.loc[tp_idx].copy()
        for feat in feats_to_flip:
            X_perturbed[feat] = TOP_FEATURES_SAFE_VALUE[feat]
        proba_p = model.predict_proba(X_perturbed)[:, POS_LABEL]
        pred_p = (proba_p >= THRESHOLD).astype(int)
        n_flipped = int((pred_p == 0).sum())
        results_cumulative[f"top_{k}"] = {
            "features_flipped": feats_to_flip,
            "n_flipped_to_legitimate": n_flipped,
            "flip_rate_pct": round(100 * n_flipped / len(tp_idx), 2),
        }
        print(f"Flipping top-{k} features {feats_to_flip} -> {n_flipped}/{len(tp_idx)} "
              f"({results_cumulative[f'top_{k}']['flip_rate_pct']}%) flip to legitimate")

    output = {
        "threshold_used": THRESHOLD,
        "n_true_positives_tested": len(tp_idx),
        "single_feature_flips": results_single,
        "cumulative_topk_flips": results_cumulative,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(output, f, indent=2)

    rows = [{"feature": k, **v} for k, v in results_single.items()]
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"\nSaved -> {OUT_JSON}\nSaved -> {OUT_CSV}")


if __name__ == "__main__":
    main()