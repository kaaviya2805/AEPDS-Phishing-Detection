#!/usr/bin/env python3
r"""
AEPDS - reproduce the live-evaluation results from the released archive and check them
against the archived tables.

Needs the data archive extracted into release/ (Zenodo; restricted files, available on request).

  python -m src.reproduce_live_results --release release

Steps:
  1. load the trained model       release/models/stacking_model_verified.joblib
  2. predict phishing probabilities for every record of release/data/live_dataset.csv
  3. compare them with the archived probabilities and predictions (threshold 0.254, rule '>=')
  4. recompute recall and false-positive rate (overall and per collection day) on
     (a) all records and (b) the unique-URL basis (repeated URLs excluded)
  5. compare with release/results/public_live_analysis_*/public_live_analysis.csv

The exit code is 0 only if every check passes.
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

from src import config
from src.public_live_analysis import summarize

EXACT = ["n_phish", "tp", "n_legit", "fp"]
FLOAT = ["recall", "fpr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="release")
    ap.add_argument("--threshold", type=float, default=0.254)
    a = ap.parse_args()
    R = a.release
    ok = True

    def check(name, passed, detail=""):
        nonlocal ok
        ok = ok and bool(passed)
        print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    model = joblib.load(os.path.join(R, "models", "stacking_model_verified.joblib"))
    d = pd.read_csv(os.path.join(R, "data", "live_dataset.csv"), low_memory=False)
    p = model.predict_proba(d[config.ALL_FEATURES])[:, 1]
    pred = (p >= a.threshold).astype(int)

    diff = float(np.abs(p - d["aepds_prob_phishing"].to_numpy()).max())
    check("model reproduces the archived probabilities", diff < 1e-9, f"max abs diff {diff:.2e}")
    mism = int((pred != d["aepds_pred"].to_numpy()).sum())
    check(f"predictions at threshold {a.threshold} match the archived predictions", mism == 0, f"{mism} mismatches")

    d = d.copy()
    d["aepds_pred"] = pred  # metrics below use the freshly computed predictions
    rep = pd.read_csv(os.path.join(R, "data", "repeated_url_records.csv"))["record_id"].astype(int).tolist()
    bases = [("all_records", d), ("unique_urls", d[~d["record_id"].isin(rep)])]

    for name, sub in bases:
        arch = pd.read_csv(os.path.join(R, "results", f"public_live_analysis_{name}", "public_live_analysis.csv"))
        groups = [("overall", "all", sub)] + [("collection_day", str(k), g) for k, g in sub.groupby("collection_day")]
        bad = []
        for gt, gv, g in groups:
            row = arch[(arch["group_type"] == gt) & (arch["group"].astype(str) == gv)]
            if len(row) != 1:
                bad.append(f"{gt}/{gv}: not in archive")
                continue
            row, mine = row.iloc[0], summarize(g)
            for c in EXACT:
                if int(row[c]) != int(mine[c]):
                    bad.append(f"{gt}/{gv}: {c} archived {int(row[c])} vs recomputed {int(mine[c])}")
            for c in FLOAT:
                if not np.isclose(float(row[c]), float(mine[c]), rtol=0, atol=1e-9, equal_nan=True):
                    bad.append(f"{gt}/{gv}: {c} archived {float(row[c]):.6f} vs recomputed {float(mine[c]):.6f}")
        o = summarize(sub)
        check(f"{name}: archived table reproduced ({len(groups)} groups)", not bad,
              f"recall {o['tp']}/{o['n_phish']} = {o['recall']:.3f}, FPR {o['fp']}/{o['n_legit']} = {o['fpr']:.3f}")
        for b in bad:
            print("      ", b)

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
