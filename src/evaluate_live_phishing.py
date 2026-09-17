"""
AEPDS - Live/archived phishing URL evaluation (Correction 1).

Pulls a batch of currently-active phishing URLs from the free OpenPhish
community feed (no API key required), runs each one through the exact
same feature-extraction -> model pipeline the Flask API uses in
production, and evaluates whether AEPDS's verified stacking ensemble
(models/stacking_model_verified.joblib) actually classifies them as
phishing.

This is the phishing-side companion to Table II in the paper, which
only covered legitimate websites.

IMPORTANT - decision threshold and label convention:
  - Ground truth verified via SSL/anchor cross-tab: raw Result == -1
    is phishing, Result == 1 is legitimate.
  - preprocessing.py's clean() maps label = 1 for phishing, 0 for
    legitimate -- confirmed consistent with config.py and explain.py.
  - The verified model's classes_ == [0, 1], trained on that "label"
    column, so predict_proba(...)[:, 1] == P(phishing).
  - The paper reports its final metrics at a TUNED decision threshold
    of t = 0.445 (favoring phishing recall), not the default 0.5/argmax
    cutoff. This script applies 0.445 directly so results line up with
    the paper.

Run (from project root):
    python -m src.evaluate_live_phishing --n 30

Outputs (saved to models/):
    models/live_phishing_eval_results.csv
    models/live_phishing_eval_summary.json
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
import requests

from . import config
from .feature_extractor import extract_features

OPENPHISH_FEED_URL = "https://openphish.com/feed.txt"
DECISION_THRESHOLD = 0.445  # matches paper Section VI.A tuned threshold

RESULTS_CSV = Path(config.MODELS_DIR) / "live_phishing_eval_results.csv"
SUMMARY_JSON = Path(config.MODELS_DIR) / "live_phishing_eval_summary.json"
VERIFIED_MODEL_PATH = Path(config.MODELS_DIR) / "stacking_model_verified.joblib"


def fetch_openphish_urls(limit_pool: int = 150) -> list:
    """Download the current OpenPhish free feed and return up to
    `limit_pool` URLs to attempt. Many will fail to fetch live, since
    phishing sites get taken down fast (see paper Section IV.H)."""
    resp = requests.get(OPENPHISH_FEED_URL, timeout=15)
    resp.raise_for_status()
    urls = [line.strip() for line in resp.text.splitlines() if line.strip()]
    print(f"[live-eval] OpenPhish feed returned {len(urls)} URLs total")
    return urls[:limit_pool]


def evaluate_url(model, url: str) -> dict:
    """Run one URL through extract_features -> model, return a result row.
    Never raises -- any failure is recorded as extraction_failed=True so
    the batch loop can keep going."""
    row = {
        "url": url,
        "expected_label": "phishing",  # ground truth: sourced from OpenPhish
        "extraction_failed": False,
        "predicted_label": None,
        "phishing_probability": None,
        "correct": None,
        "response_time_s": None,
        "error": None,
    }
    t0 = time.time()
    try:
        features = extract_features(url)
        x = pd.DataFrame([{f: features.get(f, 0) for f in config.ALL_FEATURES}])
        proba_phishing = float(model.predict_proba(x)[0, 1])  # class 1 = phishing (verified)
        predicted = "phishing" if proba_phishing >= DECISION_THRESHOLD else "legitimate"

        row["predicted_label"] = predicted
        row["phishing_probability"] = round(proba_phishing, 4)
        row["correct"] = (predicted == row["expected_label"])
    except Exception as e:
        row["extraction_failed"] = True
        row["error"] = str(e)
    row["response_time_s"] = round(time.time() - t0, 2)
    return row


def main(target_n: int, pool_size: int):
    print(f"[live-eval] Loading verified model from {VERIFIED_MODEL_PATH}")
    model = joblib.load(VERIFIED_MODEL_PATH)

    urls = fetch_openphish_urls(limit_pool=pool_size)

    results = []
    attempted = 0
    for url in urls:
        n_valid_so_far = len([r for r in results if not r["extraction_failed"]])
        if n_valid_so_far >= target_n:
            break
        attempted += 1
        print(f"[live-eval] ({attempted}) testing: {url}")
        result = evaluate_url(model, url)
        results.append(result)

        if result["extraction_failed"]:
            print(f"    -> FAILED ({result['error']})")
        else:
            status = "CORRECT" if result["correct"] else "MISSED"
            print(f"    -> {status}  P(phishing)={result['phishing_probability']}")

        time.sleep(0.5)  # be polite to sites/WHOIS servers

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"\n[live-eval] Saved detailed results -> {RESULTS_CSV}")

    valid = df[~df["extraction_failed"]]
    n_valid = len(valid)
    n_correct = int(valid["correct"].sum()) if n_valid else 0
    recall = n_correct / n_valid if n_valid else 0.0

    summary = {
        "source_feed": OPENPHISH_FEED_URL,
        "decision_threshold": DECISION_THRESHOLD,
        "urls_attempted": attempted,
        "urls_successfully_evaluated": n_valid,
        "urls_extraction_failed": int(df["extraction_failed"].sum()),
        "correctly_flagged_as_phishing": n_correct,
        "phishing_recall_on_live_set": round(recall, 4),
        "avg_response_time_s": round(valid["response_time_s"].mean(), 2) if n_valid else None,
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n===== SUMMARY =====")
    print(json.dumps(summary, indent=2))
    print(f"[live-eval] Saved summary -> {SUMMARY_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30,
                         help="target number of SUCCESSFULLY evaluated phishing URLs")
    parser.add_argument("--pool", type=int, default=150,
                         help="how many URLs to pull from the feed to draw from "
                              "(many will fail since phishing sites die fast)")
    args = parser.parse_args()
    main(target_n=args.n, pool_size=args.pool)