"""
AEPDS - Fallback-value sensitivity analysis (Supervisor Round 3, Comment #8).

Tests whether the fallback value used when WHOIS/DNS/SSL lookups fail
(currently -1 in feature_extractor.py) is actually neutral, by re-scoring
the SAME extracted live data under four different fallback strategies:
    1. fallback = 1
    2. fallback = 0
    3. fallback = -1 (current baseline -- should reproduce the paper's
       existing 45% live phishing recall)
    4. training-set mean imputation (per-feature average from X_train)

Only the five WHOIS/DNS/SSL-dependent features already tracked in Table IX
are varied: SSLfinal_State, Domain_registeration_length, age_of_domain,
Abnormal_URL, DNSRecord. All other features use their normally-extracted
values regardless of strategy.

Each URL is fetched ONCE; fallback/success is tracked per-feature via a
duplicate (but lightweight) lookup, so all four strategies are evaluated
from a single network round-trip per URL rather than four separate passes.

Run (from project root):
    python -m src.fallback_sensitivity_analysis --n_per_class 100

Outputs (saved to models/):
    models/fallback_sensitivity_results.csv
    models/fallback_sensitivity_summary.json
"""

import argparse
import json
import socket
import ssl
import time
from pathlib import Path

import dns.resolver
import joblib
import pandas as pd
import requests
import whois

from . import config, preprocessing
from .feature_extractor import extract_features, _domain_parts

OPENPHISH_FEED_URL = "https://openphish.com/feed.txt"
DECISION_THRESHOLD = 0.254
POS_LABEL = 1
TRACKED_FEATURES = ["SSLfinal_State", "Domain_registeration_length",
                     "age_of_domain", "Abnormal_URL", "DNSRecord"]

RESULTS_CSV = Path(config.MODELS_DIR) / "fallback_sensitivity_results.csv"
SUMMARY_JSON = Path(config.MODELS_DIR) / "fallback_sensitivity_summary.json"
VERIFIED_MODEL_PATH = Path(config.MODELS_DIR) / "stacking_model_verified.joblib"

LEGITIMATE_URL_POOL = [
    "https://www.bbc.com", "https://www.reuters.com", "https://www.npr.org",
    "https://www.theguardian.com", "https://www.aljazeera.com", "https://www.cnn.com",
    "https://www.nytimes.com", "https://apnews.com", "https://www.economist.com",
    "https://www.amazon.com", "https://www.etsy.com", "https://www.ebay.com",
    "https://www.target.com", "https://www.walmart.com", "https://www.bestbuy.com",
    "https://www.shopify.com", "https://www.flipkart.com", "https://www.myntra.com",
    "https://www.mit.edu", "https://www.stanford.edu", "https://www.harvard.edu",
    "https://www.coursera.org", "https://www.khanacademy.org", "https://www.edx.org",
    "https://www.nptel.ac.in", "https://www.iitm.ac.in", "https://www.jhu.edu",
    "https://www.usa.gov", "https://www.gov.uk", "https://www.india.gov.in",
    "https://www.irs.gov", "https://www.nasa.gov", "https://europa.eu",
    "https://www.github.com", "https://www.stackoverflow.com", "https://www.mozilla.org",
    "https://www.python.org", "https://www.docker.com", "https://www.gitlab.com",
    "https://www.wordpress.org", "https://www.cloudflare.com",
    "https://www.chase.com", "https://www.wellsfargo.com", "https://www.paypal.com",
    "https://www.visa.com", "https://www.mastercard.com", "https://www.icicibank.com",
    "https://www.hdfcbank.com",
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
    return urls[:limit_pool]


def track_fallback_flags(url: str) -> dict:
    """Independently re-attempt the 5 tracked lookups to determine TRUE
    success/failure, since extract_features() already silently substitutes
    -1 on failure and doesn't expose which features fell back."""
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    ext, registered_domain, full_domain = _domain_parts(url)
    flags = {}

    try:
        if not url.startswith("https://"):
            raise ValueError("not https")
        ctx = ssl.create_default_context()
        with socket.create_connection((full_domain, 443), timeout=8) as sock:
            with ctx.wrap_socket(sock, server_hostname=full_domain) as ssock:
                ssock.getpeercert()
        flags["SSLfinal_State"] = False
    except Exception:
        flags["SSLfinal_State"] = True

    w = None
    try:
        w = whois.whois(registered_domain)
    except Exception:
        w = None

    flags["Domain_registeration_length"] = (w is None or w.expiration_date is None)
    flags["age_of_domain"] = (w is None or w.creation_date is None)
    flags["Abnormal_URL"] = (w is None or not getattr(w, "domain_name", None))

    try:
        dns.resolver.resolve(registered_domain, "A")
        flags["DNSRecord"] = False
    except Exception:
        flags["DNSRecord"] = True

    return flags


def compute_train_means(feature_names):
    df = preprocessing.clean(preprocessing.load_raw())
    X_train, _, _, _ = preprocessing.get_train_test_split(df)
    return {f: float(X_train[f].mean()) for f in feature_names}


def evaluate_url(model, url: str, expected_label: str, train_means: dict) -> dict:
    row = {"url": url, "expected_label": expected_label, "extraction_failed": False}
    try:
        base_features = extract_features(url)
        fallback_flags = track_fallback_flags(url)

        for feat in TRACKED_FEATURES:
            row[f"{feat}_fallback"] = fallback_flags[feat]

        strategies = {
            "fallback_1": 1,
            "fallback_0": 0,
            "fallback_neg1": -1,
            "train_mean_impute": None,  # filled per-feature below
        }

        for strat_name, const_value in strategies.items():
            feats = dict(base_features)
            for feat in TRACKED_FEATURES:
                if fallback_flags[feat]:
                    feats[feat] = train_means[feat] if strat_name == "train_mean_impute" else const_value
            x = pd.DataFrame([{f: feats.get(f, 0) for f in config.ALL_FEATURES}])
            proba = float(model.predict_proba(x)[0, POS_LABEL])
            pred = "phishing" if proba >= DECISION_THRESHOLD else "legitimate"
            row[f"{strat_name}_proba"] = round(proba, 4)
            row[f"{strat_name}_pred"] = pred
            row[f"{strat_name}_correct"] = (pred == expected_label)

    except Exception as e:
        row["extraction_failed"] = True
        row["error"] = str(e)
    return row


def main(n_per_class: int, pool_size: int):
    print(f"Loading model from {VERIFIED_MODEL_PATH}")
    model = joblib.load(VERIFIED_MODEL_PATH)

    print("Computing training-set means for imputation strategy...")
    train_means = compute_train_means(TRACKED_FEATURES)
    print(f"Training-set means: {train_means}")

    phishing_urls = fetch_openphish_urls(limit_pool=pool_size)
    legit_urls = (LEGITIMATE_URL_POOL * ((n_per_class // len(LEGITIMATE_URL_POOL)) + 1))[:pool_size]

    results = []
    for label, url_list in [("phishing", phishing_urls), ("legitimate", legit_urls)]:
        n_valid, attempted = 0, 0
        for url in url_list:
            if n_valid >= n_per_class:
                break
            attempted += 1
            print(f"[{label}] ({attempted}, {n_valid}/{n_per_class} succeeded) {url}")
            r = evaluate_url(model, url, label, train_means)
            results.append(r)
            if not r["extraction_failed"]:
                n_valid += 1
            time.sleep(0.3)

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved -> {RESULTS_CSV}")

    valid = df[~df["extraction_failed"]].copy()
    y_true = (valid["expected_label"] == "phishing").astype(int)

    summary = {}
    for strat in ["fallback_1", "fallback_0", "fallback_neg1", "train_mean_impute"]:
        y_pred = (valid[f"{strat}_pred"] == "phishing").astype(int)
        tp = ((y_true == 1) & (y_pred == 1)).sum()
        fn = ((y_true == 1) & (y_pred == 0)).sum()
        fp = ((y_true == 0) & (y_pred == 1)).sum()
        tn = ((y_true == 0) & (y_pred == 0)).sum()
        recall = tp / (tp + fn) if (tp + fn) else 0
        precision = tp / (tp + fp) if (tp + fp) else 0
        accuracy = (tp + tn) / len(valid)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        summary[strat] = {
            "accuracy": round(accuracy * 100, 2), "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2), "f1": round(f1 * 100, 2),
            "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
        }

    print("\n===== FALLBACK STRATEGY COMPARISON =====")
    print(pd.DataFrame(summary).T.to_string())

    with open(SUMMARY_JSON, "w") as f:
        json.dump({"train_means_used": train_means, "n_evaluated": len(valid),
                   "results_by_strategy": summary}, f, indent=2)
    print(f"Saved -> {SUMMARY_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_per_class", type=int, default=100)
    parser.add_argument("--pool", type=int, default=250)
    args = parser.parse_args()
    main(n_per_class=args.n_per_class, pool_size=args.pool)