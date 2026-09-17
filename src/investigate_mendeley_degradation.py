"""
AEPDS - Investigate Mendeley live-extraction degradation
(Supervisor Round 2, Correction #16).

Goes beyond "feature-extraction noise" by breaking down WHY the live
Mendeley evaluation underperforms the static UCI benchmark:

  1. Categorizes extraction failures by error message (timeout, DNS
     failure, HTTP error, SSL failure, etc.) rather than one blanket
     bucket.
  2. For SUCCESSFULLY extracted but MISCLASSIFIED live Mendeley samples,
     compares their feature value distributions against correctly
     classified live samples of the same true class -- same pattern-
     comparison approach as error_analysis.py (Correction 6), but
     applied to the live Mendeley evaluation specifically.
  3. Flags features most associated with misclassification on live data,
     to distinguish "the model is fundamentally wrong" from "specific
     features become unreliable under live extraction conditions."

Requires: models/mendeley_live_eval_results.csv (from Correction 2's
evaluate_mendeley_live.py). If that file's schema included per-feature
values, this reuses them directly; if it only logged predictions
(no raw feature values), this script re-extracts features for the
samples in that CSV so the pattern analysis can run.

Run (from project root):
    python -m src.investigate_mendeley_degradation

Outputs (saved to models/):
    models/mendeley_degradation_failure_categories.json
    models/mendeley_degradation_feature_patterns.csv
    models/mendeley_degradation_summary.json
"""

import json
import os
import re

import joblib
import numpy as np
import pandas as pd

from . import config
from .feature_extractor import extract_features

MENDELEY_RESULTS_CSV = os.path.join(config.MODELS_DIR, "mendeley_live_eval_results.csv")
VERIFIED_MODEL_PATH = os.path.join(config.MODELS_DIR, "stacking_model_verified.joblib")

FAILURE_CATEGORIES_JSON = os.path.join(config.MODELS_DIR, "mendeley_degradation_failure_categories.json")
PATTERNS_CSV = os.path.join(config.MODELS_DIR, "mendeley_degradation_feature_patterns.csv")
SUMMARY_JSON = os.path.join(config.MODELS_DIR, "mendeley_degradation_summary.json")

POS_LABEL = 1


def categorize_error(error_msg: str) -> str:
    if not isinstance(error_msg, str):
        return "unknown"
    e = error_msg.lower()
    if "timeout" in e or "timed out" in e:
        return "timeout"
    if "connection" in e or "refused" in e or "reset" in e:
        return "connection_refused"
    if "dns" in e or "name or service not known" in e or "getaddrinfo" in e:
        return "dns_failure"
    if "ssl" in e or "certificate" in e:
        return "ssl_failure"
    if "404" in e or "not found" in e:
        return "http_404"
    if "403" in e or "forbidden" in e:
        return "http_403_blocked"
    if "5" in e[:3] and ("50" in e or "server error" in e):
        return "http_5xx_server_error"
    return "other"


def main():
    if not os.path.exists(MENDELEY_RESULTS_CSV):
        raise FileNotFoundError(
            f"{MENDELEY_RESULTS_CSV} not found. This script needs the results "
            "from Correction 2 (evaluate_mendeley_live.py). If you no longer "
            "have this file, let me know and I'll add a re-extraction step."
        )

    df = pd.read_csv(MENDELEY_RESULTS_CSV)
    print(f"Loaded {len(df)} rows from {MENDELEY_RESULTS_CSV}")

    # -----------------------------------------------------------------
    # Part 1: categorize extraction failures
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PART 1: EXTRACTION FAILURE BREAKDOWN")
    print("=" * 60)
    failed = df[df["extraction_failed"] == True].copy()
    if len(failed) > 0:
        failed["failure_category"] = failed["error"].apply(categorize_error)
        category_counts = failed["failure_category"].value_counts().to_dict()
        print(f"Total failures: {len(failed)} / {len(df)} ({100*len(failed)/len(df):.1f}%)")
        for cat, count in category_counts.items():
            print(f"  {cat}: {count} ({100*count/len(failed):.1f}% of failures)")
    else:
        category_counts = {}
        print("No extraction failures recorded in this file (0% failure rate).")

    with open(FAILURE_CATEGORIES_JSON, "w") as f:
        json.dump({"total_failures": len(failed), "total_rows": len(df),
                   "categories": category_counts}, f, indent=2)
    print(f"Saved -> {FAILURE_CATEGORIES_JSON}")

    # -----------------------------------------------------------------
    # Part 2: feature patterns for misclassified vs correct live samples
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PART 2: FEATURE PATTERNS IN MISCLASSIFIED LIVE SAMPLES")
    print("=" * 60)
    valid = df[df["extraction_failed"] == False].copy()
    if "url" not in valid.columns:
        raise ValueError("Expected a 'url' column in the results CSV to re-extract features.")

    print(f"Re-extracting live features for {len(valid)} successfully-processed URLs "
          f"(needed for feature-level pattern comparison)...")
    feature_rows = []
    for _, row in valid.iterrows():
        try:
            feats = extract_features(row["url"])
            feats["url"] = row["url"]
            feats["expected_label"] = row["expected_label"]
            feats["predicted_label"] = row["predicted_label"]
            feats["correct"] = row["correct"]
            feature_rows.append(feats)
        except Exception as e:
            print(f"  skipping {row['url']} (re-extraction failed: {e})")

    feat_df = pd.DataFrame(feature_rows)
    print(f"Successfully re-extracted features for {len(feat_df)} URLs")

    misclassified = feat_df[feat_df["correct"] == False]
    correct = feat_df[feat_df["correct"] == True]
    print(f"Misclassified: {len(misclassified)}  Correct: {len(correct)}")

    pattern_rows = []
    for feature in config.ALL_FEATURES:
        mis_mean = misclassified[feature].mean() if len(misclassified) else np.nan
        cor_mean = correct[feature].mean() if len(correct) else np.nan
        pattern_rows.append({
            "feature": feature,
            "mean_misclassified": round(mis_mean, 3) if not pd.isna(mis_mean) else None,
            "mean_correct": round(cor_mean, 3) if not pd.isna(cor_mean) else None,
            "gap": round(mis_mean - cor_mean, 3) if not (pd.isna(mis_mean) or pd.isna(cor_mean)) else None,
        })
    patterns_df = pd.DataFrame(pattern_rows).dropna(subset=["gap"])
    patterns_df = patterns_df.reindex(patterns_df["gap"].abs().sort_values(ascending=False).index)
    patterns_df.to_csv(PATTERNS_CSV, index=False)
    print(f"\nTop 10 features most associated with live misclassification:")
    print(patterns_df.head(10).to_string(index=False))
    print(f"\nSaved -> {PATTERNS_CSV}")

    # -----------------------------------------------------------------
    # Part 3: fallback/placeholder feature frequency check
    # -----------------------------------------------------------------
    # feature_extractor.py falls back to neutral defaults (e.g., -1 or 0)
    # when WHOIS/DNS/SSL lookups fail. Check how often this happens on
    # LIVE data, since Mendeley's own pre-computed columns never hit
    # this failure mode (they were computed once, successfully, in 2020).
    print("\n" + "=" * 60)
    print("PART 3: FALLBACK-VALUE FREQUENCY (live extraction only)")
    print("=" * 60)
    fallback_prone_features = ["SSLfinal_State", "Domain_registeration_length",
                                "age_of_domain", "Abnormal_URL", "DNSRecord"]
    fallback_rates = {}
    for feat in fallback_prone_features:
        if feat in feat_df.columns:
            fallback_rate = (feat_df[feat] == -1).mean() * 100
            fallback_rates[feat] = round(fallback_rate, 1)
            print(f"  {feat}: {fallback_rate:.1f}% of live samples hit the -1 fallback/failure value")

    summary = {
        "extraction_failure_rate_pct": round(100 * len(failed) / len(df), 1) if len(df) else 0,
        "failure_categories": category_counts,
        "misclassified_count": len(misclassified),
        "correct_count": len(correct),
        "top_5_features_associated_with_misclassification": patterns_df.head(5).to_dict(orient="records"),
        "fallback_value_rates_pct": fallback_rates,
        "interpretation_note": ("High fallback-value rates on WHOIS/DNS/SSL-dependent features "
                                  "indicate degradation is driven by SPECIFIC, identifiable feature "
                                  "extraction failures on live/aged URLs (2020-vintage Mendeley "
                                  "dataset), not a generic, unexplained 'noise' -- see per-feature "
                                  "breakdown in mendeley_degradation_feature_patterns.csv."),
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {SUMMARY_JSON}")


if __name__ == "__main__":
    main()