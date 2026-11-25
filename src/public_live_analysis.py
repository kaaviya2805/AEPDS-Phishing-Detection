#!/usr/bin/env python3
r"""
AEPDS - reproduce the live-evaluation summary from the PUBLIC live_dataset.csv only
(no raw URLs, no private archives, no network).

Run from the package root (PowerShell):
  python src\public_live_analysis.py --csv release\data\live_dataset.csv --threshold 0.254 --out release\results\public_live_analysis
  # unique-URL basis (978 legitimate rows):
  python src\public_live_analysis.py --csv release\data\live_dataset.csv --exclude-file release\data\repeated_url_records.csv --out release\results\public_live_analysis_unique_urls

Outputs (in --out):
  public_live_analysis.csv   one row per (group_type, group): n, recall/FPR with 95% Wilson CIs
  public_live_analysis.txt   readable summary + consistency checks

Definitions (as in the dataset dictionary):
  label 1 = phishing (OpenPhish), 0 = legitimate (Tranco); source-derived, not independently verified.
  recall = share of label==1 rows predicted 1;  FPR = share of label==0 rows predicted 1.
  page_alive is used exactly as stored in the dataset.
"""
import argparse, os
import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def to_bool(s):
    return s.astype(str).str.strip().str.lower().map({"true": True, "false": False, "1": True, "0": False})


def summarize(g):
    y, p = g["label"].astype(int), g["aepds_pred"].astype(int)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    rl, rh = wilson(tp, n1)
    fl, fh = wilson(fp, n0)
    return {"n_rows": len(g), "n_phish": n1, "tp": tp,
            "recall": tp / n1 if n1 else np.nan, "recall_ci_low": rl, "recall_ci_high": rh,
            "n_legit": n0, "fp": fp,
            "fpr": fp / n0 if n0 else np.nan, "fpr_ci_low": fl, "fpr_ci_high": fh}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--threshold", type=float, default=0.254)
    ap.add_argument("--out", default="results/public_live_analysis")
    ap.add_argument("--drop-record-ids", type=int, nargs="*", default=[],
                    help="sensitivity analysis: exclude these record_ids (e.g. 816 1723)")
    ap.add_argument("--exclude-file", default=None,
                    help="CSV with a record_id column (e.g. repeated_url_records.csv): exclude those rows, "
                         "giving the unique-URL basis (978 legitimate rows)")
    a = ap.parse_args()
    if a.exclude_file:
        a.drop_record_ids = list(a.drop_record_ids) + pd.read_csv(a.exclude_file)["record_id"].astype(int).tolist()

    d = pd.read_csv(a.csv, low_memory=False)
    need = ["label", "aepds_pred", "aepds_prob_phishing", "collection_day", "split",
            "page_alive", "http_status", "scheme", "redirected_offsite"]
    miss = [c for c in need if c not in d.columns]
    assert not miss, f"missing columns: {miss}"

    n_before = len(d)
    if a.drop_record_ids:
        d = d[~d["record_id"].isin(a.drop_record_ids)].copy()
    d["page_alive_b"] = to_bool(d["page_alive"])
    d["status_class"] = d["http_status"].apply(
        lambda s: "no response" if pd.isna(s) else f"{int(float(s)) // 100}xx")
    d["offsite"] = to_bool(d["redirected_offsite"]).map({True: "off-site", False: "same-site"}).fillna("n/a")
    if "n_redirects" in d.columns:
        d["redirects"] = pd.cut(d["n_redirects"], [-1, 0, 2, 1e9], labels=["0", "1-2", "3+"]).astype(object).fillna("n/a")

    lines = []
    if a.drop_record_ids:
        ids = a.drop_record_ids if len(a.drop_record_ids) <= 10 else f"{len(a.drop_record_ids)} record_ids"
        lines.append(f"EXCLUSION RUN: dropped {ids} ({n_before} -> {len(d)} rows)")
    # --- consistency checks ---
    lines.append(f"rows={len(d)}  phishing={int((d.label == 1).sum())}  legitimate={int((d.label == 0).sum())}")
    lines.append("rows per day: " + ", ".join(f"{k}={v}" for k, v in d.groupby("collection_day").size().items()))
    lines.append("split counts: " + ", ".join(f"{k}={v}" for k, v in d.groupby("split").size().items()))
    ge = int(((d.aepds_prob_phishing >= a.threshold).astype(int) != d.aepds_pred).sum())
    gt = int(((d.aepds_prob_phishing > a.threshold).astype(int) != d.aepds_pred).sum())
    lines.append(f"prediction consistency at threshold {a.threshold}: mismatches with '>=' rule={ge}, with '>' rule={gt}")
    lines.append("")

    rows = [dict(group_type="overall", group="all", **summarize(d))]
    for gt_name, col in [("collection_day", "collection_day"), ("split", "split"),
                         ("page_alive", "page_alive_b"), ("status_class", "status_class"),
                         ("scheme", "scheme"), ("offsite", "offsite"), ("redirects", "redirects")]:
        if col not in d.columns:
            continue
        for k, g in d.groupby(col, dropna=False):
            rows.append(dict(group_type=gt_name, group=str(k), **summarize(g)))
    res = pd.DataFrame(rows)

    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "public_live_analysis.csv"), index=False)
    show = res[["group_type", "group", "n_phish", "recall", "recall_ci_low", "recall_ci_high", "n_legit", "fpr"]]
    lines.append(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    lines.append("\nNote: labels are source-derived (OpenPhish/Tranco), not independently verified. "
                 "Per-day rows are not independent samples (shared campaigns/hostnames).")
    txt = "\n".join(lines)
    with open(os.path.join(a.out, "public_live_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()

