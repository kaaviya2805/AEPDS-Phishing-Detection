"""
AEPDS - Expanded, BALANCED live evaluation: phishing (OpenPhish) +
legitimate URLs (Supervisor Round 2, Correction #14/#15).

Extends evaluate_live_phishing.py (Correction 1) in two ways:
  1. Larger phishing sample target (default 150, up from 30).
  2. Adds an equal-sized batch of LEGITIMATE URLs, drawn from a fixed,
     diverse list spanning news, e-commerce, education, government,
     tech, and finance -- not just a handful of top-tier sites -- so
     false-positive rate and overall accuracy/precision/recall/F1 can
     be computed on live data, not just phishing recall.

Run (from project root):
    python -m src.evaluate_live_balanced --n_per_class 100

Outputs (saved to models/):
    models/live_balanced_eval_results.csv
    models/live_balanced_eval_summary.json
    models/live_balanced_confusion_matrix.png
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
)

from . import config
from .feature_extractor import extract_features

OPENPHISH_FEED_URL = "https://openphish.com/feed.txt"
DECISION_THRESHOLD = 0.309  # or update to leak-free threshold if you want consistency

RESULTS_CSV = Path(config.MODELS_DIR) / "live_balanced_eval_results.csv"
SUMMARY_JSON = Path(config.MODELS_DIR) / "live_balanced_eval_summary.json"
CM_PLOT = Path(config.MODELS_DIR) / "live_balanced_confusion_matrix.png"
VERIFIED_MODEL_PATH = Path(config.MODELS_DIR) / "stacking_model_verified.joblib"

# Diverse legitimate URL pool -- spans categories and site sizes, not
# just top-10 mega-sites, to better represent the broader legitimate web.
LEGITIMATE_URL_POOL = [
    # News
    "https://www.bbc.com", "https://www.reuters.com", "https://www.npr.org",
    "https://www.theguardian.com", "https://www.aljazeera.com", "https://www.cnn.com",
    "https://www.nytimes.com", "https://apnews.com", "https://www.economist.com",
    # E-commerce
    "https://www.amazon.com", "https://www.etsy.com", "https://www.ebay.com",
    "https://www.target.com", "https://www.walmart.com", "https://www.bestbuy.com",
    "https://www.shopify.com", "https://www.flipkart.com", "https://www.myntra.com",
    # Education
    "https://www.mit.edu", "https://www.stanford.edu", "https://www.harvard.edu",
    "https://www.coursera.org", "https://www.khanacademy.org", "https://www.edx.org",
    "https://www.nptel.ac.in", "https://www.iitm.ac.in", "https://www.jhu.edu",
    # Government
    "https://www.usa.gov", "https://www.gov.uk", "https://www.india.gov.in",
    "https://www.irs.gov", "https://www.nasa.gov", "https://europa.eu",
    # Tech
    "https://www.github.com", "https://www.stackoverflow.com", "https://www.mozilla.org",
    "https://www.python.org", "https://www.docker.com", "https://www.gitlab.com",
    "https://www.wordpress.org", "https://www.cloudflare.com",
    # Finance
    "https://www.chase.com", "https://www.wellsfargo.com", "https://www.paypal.com",
    "https://www.visa.com", "https://www.mastercard.com", "https://www.icicibank.com",
    "https://www.hdfcbank.com",
    # Misc / smaller legitimate sites (regional, niche, less "mega")
    "https://www.wikipedia.org", "https://www.archive.org", "https://www.who.int",
    "https://www.un.org", "https://www.redcross.org", "https://www.mozillafoundation.org",
    "https://www.duckduckgo.com", "https://www.protonmail.com", "https://www.tutanota.com",
    "https://www.zoho.com", "https://www.trello.com", "https://www.notion.so",
    "https://www.figma.com", "https://www.canva.com", "https://www.grammarly.com",
]


def fetch_openphish_urls(limit_pool: int) -> list:
    resp = requests.get(OPENPHISH_FEED_URL, timeout=15)
    resp.raise_for_status()
    urls = [line.strip() for line in resp.text.splitlines() if line.strip()]
    print(f"[live-balanced] OpenPhish feed returned {len(urls)} URLs total")
    return urls[:limit_pool]


def evaluate_url(model, url: str, expected_label: str) -> dict:
    row = {
        "url": url, "expected_label": expected_label, "extraction_failed": False,
        "predicted_label": None, "phishing_probability": None, "correct": None,
        "response_time_s": None, "error": None,
    }
    t0 = time.time()
    try:
        features = extract_features(url)
        x = pd.DataFrame([{f: features.get(f, 0) for f in config.ALL_FEATURES}])
        proba_phishing = float(model.predict_proba(x)[0, 1])
        predicted = "phishing" if proba_phishing >= DECISION_THRESHOLD else "legitimate"
        row["predicted_label"] = predicted
        row["phishing_probability"] = round(proba_phishing, 4)
        row["correct"] = (predicted == expected_label)
    except Exception as e:
        row["extraction_failed"] = True
        row["error"] = str(e)
    row["response_time_s"] = round(time.time() - t0, 2)
    return row


def run_class(model, urls: list, expected_label: str, target_n: int):
    results = []
    n_valid, attempted = 0, 0
    for url in urls:
        if n_valid >= target_n:
            break
        attempted += 1
        print(f"[live-balanced][{expected_label}] ({attempted}, {n_valid}/{target_n} succeeded) {url}")
        result = evaluate_url(model, url, expected_label)
        results.append(result)
        if not result["extraction_failed"]:
            n_valid += 1
            print(f"    -> {'CORRECT' if result['correct'] else 'MISSED'}  P(phishing)={result['phishing_probability']}")
        else:
            print(f"    -> FAILED ({result['error']})")
        time.sleep(0.3)
    return results


def main(n_per_class: int, pool_size: int):
    print(f"[live-balanced] Loading model from {VERIFIED_MODEL_PATH}")
    model = joblib.load(VERIFIED_MODEL_PATH)

    phishing_urls = fetch_openphish_urls(limit_pool=pool_size)
    legit_urls = (LEGITIMATE_URL_POOL * ((n_per_class // len(LEGITIMATE_URL_POOL)) + 1))[:pool_size]

    phishing_results = run_class(model, phishing_urls, "phishing", n_per_class)
    legit_results = run_class(model, legit_urls, "legitimate", n_per_class)

    all_results = phishing_results + legit_results
    df = pd.DataFrame(all_results)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"\n[live-balanced] Saved -> {RESULTS_CSV}")

    valid = df[~df["extraction_failed"]].copy()
    y_true = (valid["expected_label"] == "phishing").astype(int)
    y_pred = (valid["predicted_label"] == "phishing").astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Phishing", "Legitimate"])
    disp.plot(cmap="Blues", values_format="d")
    disp.ax_.set_title("Confusion Matrix - Balanced Live Evaluation")
    disp.figure_.savefig(CM_PLOT, dpi=150, bbox_inches="tight")

    summary = {
        "decision_threshold": DECISION_THRESHOLD,
        "phishing_attempted": len(phishing_results),
        "phishing_evaluated": int((~pd.DataFrame(phishing_results)["extraction_failed"]).sum()),
        "legitimate_attempted": len(legit_results),
        "legitimate_evaluated": int((~pd.DataFrame(legit_results)["extraction_failed"]).sum()),
        "total_evaluated": len(valid),
        "accuracy": round(acc * 100, 2), "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2), "f1": round(f1 * 100, 2),
        "confusion_matrix": {"labels_order": ["phishing", "legitimate"], "matrix": cm.tolist()},
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"[live-balanced] Saved -> {SUMMARY_JSON}\n[live-balanced] Saved -> {CM_PLOT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_per_class", type=int, default=100)
    parser.add_argument("--pool", type=int, default=250)
    args = parser.parse_args()
    main(n_per_class=args.n_per_class, pool_size=args.pool)