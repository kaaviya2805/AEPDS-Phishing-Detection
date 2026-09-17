"""
AEPDS - Mendeley dataset re-verification under the corrected convention
(Correction 2).

Your paper's Table V reports Mendeley results, but the paper itself
flags that these were never independently verified using the same
corrected label convention / threshold-tuned pipeline as the final UCI
results (Section VI.C).

This script does NOT trust Mendeley's own 87 pre-computed feature
columns (different schema than your UCI-trained model expects). Instead
it takes the raw `url` column from the Mendeley dataset and runs each
URL through your ACTUAL deployed pipeline:

    feature_extractor.extract_features(url)  ->  30 UCI-style features
    -> stacking_model_verified.joblib.predict_proba()
    -> threshold at t = 0.445 (matches paper Section VI.A)

Ground truth label comes from Mendeley's own `status` column
("phishing" / "legitimate" strings -- unambiguous, no convention issue
like the UCI -1/1 case).

Because this is a 2020-vintage dataset, many phishing URLs will already
be dead. The script oversamples and keeps going per class until it hits
a target number of SUCCESSFULLY evaluated URLs, or exhausts a safety
cap of attempts.

Run (from project root):
    python -m src.evaluate_mendeley_live --n_per_class 20   # smoke test
    python -m src.evaluate_mendeley_live --n_per_class 200  # full run

Outputs (saved to models/):
    models/mendeley_live_eval_results.csv
    models/mendeley_live_eval_summary.json
    models/mendeley_confusion_matrix.png
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
)

from . import config
from .feature_extractor import extract_features

DECISION_THRESHOLD = 0.445  # matches paper Section VI.A tuned threshold

RESULTS_CSV = Path(config.MODELS_DIR) / "mendeley_live_eval_results.csv"
SUMMARY_JSON = Path(config.MODELS_DIR) / "mendeley_live_eval_summary.json"
CONF_MATRIX_PNG = Path(config.MODELS_DIR) / "mendeley_confusion_matrix.png"
VERIFIED_MODEL_PATH = Path(config.MODELS_DIR) / "stacking_model_verified.joblib"

# Original (unverified) Table V figures, kept here purely so the summary
# JSON can show a direct before/after comparison.
ORIGINAL_TABLE_V = {
    "accuracy": 0.9654,
    "precision": 0.9665,
    "recall": 0.9630,
    "f1": 0.9648,
}


def load_mendeley_pool(path: str, seed: int = config.RANDOM_STATE):
    df = pd.read_csv(path)
    missing = {"url", "status"} - set(df.columns)
    if missing:
        raise ValueError(f"Mendeley CSV is missing expected columns: {missing}")

    df = df[["url", "status"]].copy()
    df["status"] = df["status"].str.strip().str.lower()
    df = df[df["status"].isin(["phishing", "legitimate"])]

    phishing_pool = df[df["status"] == "phishing"].sample(frac=1, random_state=seed).reset_index(drop=True)
    legit_pool = df[df["status"] == "legitimate"].sample(frac=1, random_state=seed).reset_index(drop=True)

    print(f"[mendeley-eval] pool sizes -> phishing: {len(phishing_pool)}, legitimate: {len(legit_pool)}")
    return phishing_pool, legit_pool


def evaluate_url(model, url: str, expected_label: str) -> dict:
    """Run one URL through extract_features -> model. Never raises --
    failures are recorded with extraction_failed=True."""
    row = {
        "url": url,
        "expected_label": expected_label,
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
        row["correct"] = (predicted == expected_label)
    except Exception as e:
        row["extraction_failed"] = True
        row["error"] = str(e)
    row["response_time_s"] = round(time.time() - t0, 2)
    return row


def run_class(model, pool: pd.DataFrame, expected_label: str, target_n: int, max_attempts: int):
    results = []
    n_valid = 0
    attempted = 0
    for _, r in pool.iterrows():
        if n_valid >= target_n or attempted >= max_attempts:
            break
        attempted += 1
        url = r["url"]
        print(f"[mendeley-eval][{expected_label}] ({attempted}/{max_attempts} attempted, "
              f"{n_valid}/{target_n} succeeded) testing: {url}")
        result = evaluate_url(model, url, expected_label)
        results.append(result)
        if not result["extraction_failed"]:
            n_valid += 1
            status = "CORRECT" if result["correct"] else "MISSED"
            print(f"    -> {status}  P(phishing)={result['phishing_probability']}")
        else:
            print(f"    -> FAILED ({result['error']})")
        time.sleep(0.3)
    return results


def main(n_per_class: int, max_attempts_per_class: int):
    print(f"[mendeley-eval] Loading verified model from {VERIFIED_MODEL_PATH}")
    model = joblib.load(VERIFIED_MODEL_PATH)

    phishing_pool, legit_pool = load_mendeley_pool(config.MENDELEY_DATA_PATH)

    phishing_results = run_class(model, phishing_pool, "phishing", n_per_class, max_attempts_per_class)
    legit_results = run_class(model, legit_pool, "legitimate", n_per_class, max_attempts_per_class)

    all_results = phishing_results + legit_results
    df = pd.DataFrame(all_results)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"\n[mendeley-eval] Saved detailed results -> {RESULTS_CSV}")

    valid = df[~df["extraction_failed"]].copy()
    n_valid = len(valid)

    if n_valid == 0:
        print("[mendeley-eval] ERROR: no URLs were successfully evaluated. "
              "Check your internet connection / feature_extractor.py.")
        return

    y_true = (valid["expected_label"] == "phishing").astype(int)
    y_pred = (valid["predicted_label"] == "phishing").astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])  # rows/cols: [phishing, legitimate]

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Phishing", "Legitimate"])
    disp.plot(cmap="Blues", values_format="d")
    disp.ax_.set_title("Confusion Matrix - AEPDS on Live Mendeley URLs")
    disp.figure_.savefig(CONF_MATRIX_PNG, dpi=150, bbox_inches="tight")
    print(f"[mendeley-eval] Saved confusion matrix plot -> {CONF_MATRIX_PNG}")

    n_phishing_attempted = len(phishing_results)
    n_phishing_valid = len(phishing_pool.iloc[:len(phishing_results)]) - sum(
        r["extraction_failed"] for r in phishing_results
    )
    n_legit_attempted = len(legit_results)
    n_legit_valid = len(legit_pool.iloc[:len(legit_results)]) - sum(
        r["extraction_failed"] for r in legit_results
    )

    summary = {
        "decision_threshold": DECISION_THRESHOLD,
        "target_n_per_class": n_per_class,
        "max_attempts_per_class": max_attempts_per_class,
        "phishing_urls_attempted": n_phishing_attempted,
        "phishing_urls_successfully_evaluated": int(n_phishing_valid),
        "legitimate_urls_attempted": n_legit_attempted,
        "legitimate_urls_successfully_evaluated": int(n_legit_valid),
        "total_successfully_evaluated": n_valid,
        "extraction_failure_rate_pct": round(100 * (len(df) - n_valid) / len(df), 2),
        "recomputed_metrics": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
        },
        "confusion_matrix": {
            "labels_order": ["phishing", "legitimate"],
            "matrix": cm.tolist(),
        },
        "original_unverified_table_v": ORIGINAL_TABLE_V,
        "avg_response_time_s": round(valid["response_time_s"].mean(), 2),
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n===== SUMMARY =====")
    print(json.dumps(summary, indent=2))
    print(f"[mendeley-eval] Saved summary -> {SUMMARY_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_per_class", type=int, default=200,
                         help="target number of SUCCESSFULLY evaluated URLs per class")
    parser.add_argument("--max_attempts_per_class", type=int, default=1000,
                         help="safety cap on how many URLs to try per class before giving up")
    args = parser.parse_args()
    main(n_per_class=args.n_per_class, max_attempts_per_class=args.max_attempts_per_class)