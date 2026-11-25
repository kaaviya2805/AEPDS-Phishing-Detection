"""
AEPDS - build the PUBLIC release package from the PRIVATE live archives.

Run from the project root:
    python -m src.make_public_release            (writes to ./release_build, never into the archives)

What it does
  * Reads data/live_archive/<day>/ (day 7 comes from data/live_archive_day7_fixed/; the failed
    day-7 archive is never used for the dataset).
  * Publishes ONLY an explicit allowlist of columns. url, url_defanged, url_sha256 and hostnames
    are never published. Every output is scanned for URL/hostname-like text and the build ABORTS
    if anything is found.
  * Reproduces the frozen live hostname split with the verified procedure
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        groups = SHA-256 hex digest of urlparse(url).hostname.lower()
        test set = fold index 1 (0-based)
    and checks it against public_release_draft/.../test.csv.
  * Adds the existing verified model's phishing probability and label (threshold from
    models/verified_threshold.json). The model is loaded read-only.
  * Writes a data dictionary, release_info.json (versions, hashes, counts) and MANIFEST.sha256.

--group-id-mode plain : group_id = SHA-256(hostname)  -> split fully regenerable from public files,
                        but a hostname can be identified by anyone who guesses it. Decide after
                        reading the OpenPhish terms.
--group-id-mode keyed : group_id = HMAC-SHA256(secret key, hostname) -> cannot be identified by
                        guessing; train/test separation is still verifiable. The frozen split is
                        still computed from the plain hash internally.
"""
import argparse
import hashlib
import hmac
import json
import platform
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src import config
else:
    from . import config

ROOT = Path(config.ROOT_DIR)
SEED, N_SPLITS, TEST_FOLD = 42, 5, 1
URLISH = re.compile(
    r"(?:://|\bwww\.|@[A-Za-z0-9-]+\.|\b[A-Za-z0-9-]{2,}\.(?:com|net|org|info|biz|xyz|top|ru|cn|io|co|me|site|"
    r"online|club|shop|app|dev|page|link|click|live|icu|tk|ml|ga|cf|gq|cc|ws|in|uk|de|br)\b)", re.I)

META_COLS = ["record_id", "collection_day", "source_archive", "collected_at_utc", "label", "label_source",
             "tranco_rank", "group_id", "split"]
DIAG_COLS = ["response_time_s", "fetch_ok", "http_status", "n_redirects", "redirected_offsite", "page_alive",
             "scheme", "extract_error", "lookup_errors", "ok_ssl", "ok_domain_reg_length", "ok_age_of_domain",
             "ok_abnormal_url", "ok_dns", "html_len", "n_forms", "has_password_input", "extractor_version"]
PRED_COLS = ["aepds_prob_phishing", "aepds_pred"]
PLACEHOLDERS = ["web_traffic", "Page_Rank", "Google_Index", "Links_pointing_to_page", "Statistical_report"]
CONTENT = ["Redirect", "Favicon", "Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH",
           "Submitting_to_email", "on_mouseover", "RightClick", "popUpWidnow", "Iframe"]

DICTIONARY = {
    "record_id": "Sequential row number (1..N), days concatenated in date order. Not derived from any URL.",
    "collection_day": "UTC collection date (one collection run per day, 8-14 Nov 2026).",
    "source_archive": "Private archive folder the row came from (day 7 = corrected re-collection).",
    "collected_at_utc": "Time the page was processed by the collector (UTC).",
    "label": "Source-derived class used for evaluation: 1 = phishing, 0 = legitimate.",
    "label_source": "Source used to assign the label: openphish_feed for phishing URLs (label=1), tranco_top1m for legitimate URLs (label=0). Labels are source-derived and not independently verified.",
    "tranco_rank": "Rank of the original domain in the supplied Tranco list; populated for legitimate URLs and empty for phishing URLs.",
    "group_id": "Pseudonymous hostname group used by the grouped split (see release_info.json for the mode).",
    "split": "Train/test assignment of the frozen hostname-grouped split (no hostname appears in both).",
    "response_time_s": "Total elapsed time in seconds for feature extraction of the URL, measured using time.perf_counter().",
    "fetch_ok": "True if the page-fetch operation returned an HTTP response; False if it raised an exception.",
    "http_status": "HTTP status code returned by the page fetch; empty if the fetch raised an exception.",
    "n_redirects": "Number of redirects followed by the page-fetch request; empty if the fetch raised an exception.",
    "redirected_offsite": "True if the final URL has a different registered domain from the original URL; False otherwise. Empty if no final URL was obtained.",
    "page_alive": "True when the fetch succeeded and the HTTP status code is below 400; False otherwise.",
    "scheme": "URL scheme (http/https).",
    "extract_error": "Exception class name if feature extraction raised an exception; empty if extraction completed without an exception.",
    "lookup_errors": "Pipe-separated list of lookup or fetch errors, recorded as operation name and exception class.",
    "ok_ssl": "SSL probe status: True for HTTP URLs where an SSL lookup is not required; for HTTPS URLs, True if the SSL feature function does not return -1.",
    "ok_domain_reg_length": "True if the domain-registration-length feature function completed without raising an exception; False if it raised an exception.",
    "ok_age_of_domain": "True if the domain-age feature function completed without raising an exception; False if it raised an exception.",
    "ok_abnormal_url": "True if the abnormal-URL feature function completed without raising an exception; False if it raised an exception.",
    "ok_dns": "True if DNS resolution returned an answer or a definitive NXDOMAIN/NoAnswer response; False if another exception occurred.",
    "html_len": "Length of fetched HTML in characters (day 7 only; added after the collector patch).",
    "n_forms": "Number of HTML form elements detected in the fetched page (day 7 only).",
    "has_password_input": "Whether a password input element was detected in the fetched page (day 7 only).",
    "extractor_version": "Feature-extractor version used by the collector (v2).",
    "aepds_prob_phishing": "Phishing probability from the verified stacking model, predict_proba(X)[:, 1]. Not retrained on live data.",
    "aepds_pred": "1 if aepds_prob_phishing >= threshold in release_info.json, else 0.",
}

for _f in config.ALL_FEATURES:
    DICTIONARY[_f] = ("Constant placeholder in the extractor, not a measurement." if _f in PLACEHOLDERS
                      else "UCI-encoded feature value (-1/0/1) computed live by extract_features v2.")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_df(df, name):
    bad = {}
    for c in df.columns:
        if URLISH.search(str(c)):
            bad[str(c)] = "header"
        elif df[c].dtype == object or str(df[c].dtype).startswith("str"):
            n = int(df[c].astype(str).str.contains(URLISH, na=False).sum())
            if n:
                bad[str(c)] = n
    return bad


def scan_text(path):
    return len(URLISH.findall(Path(path).read_text(encoding="utf-8", errors="replace")))


def load_days():
    days = sorted(p.name for p in (ROOT / "data" / "live_archive").iterdir() if p.is_dir())
    frames, info = [], {}
    for d in days:
        archive = "live_archive_day7_fixed" if (ROOT / "data" / "live_archive_day7_fixed" / d).exists() else "live_archive"
        base = ROOT / "data" / archive / d
        f = pd.read_csv(base / "live_features.csv", low_memory=False)
        u = pd.read_csv(base / "live_urls_private.csv", low_memory=False).drop_duplicates("url_sha256")
        m = f.merge(u[["url_sha256", "url"]], on="url_sha256", how="left")
        if len(m) != len(f) or m["url"].isna().any():
            sys.exit("URL lookup problem for %s - aborting." % d)
        m["collection_day"], m["source_archive"] = d, archive
        info[d] = {"archive": archive, "rows": int(len(m)),
                   "duplicate_url_hashes_within_day": int(f["url_sha256"].duplicated().sum()),
                   "all_content_features_minus1_rows": int((f[CONTENT] == -1).all(axis=1).sum())}
        frames.append(m)
    return pd.concat(frames, ignore_index=True), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "release_build"))
    ap.add_argument("--group-id-mode", choices=["plain", "keyed"], default="plain")
    ap.add_argument("--hmac-key-file", help="file with a secret key (required for keyed mode; never publish it)")
    ap.add_argument("--model", default=str(Path(config.MODELS_DIR) / "stacking_model_verified.joblib"))
    ap.add_argument("--threshold-file", default=str(Path(config.MODELS_DIR) / "verified_threshold.json"))
    ap.add_argument("--draft-test", default=str(ROOT / "public_release_draft" / "data" / "live_hostname_split" / "test.csv"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit("%s already exists and is not empty - choose another --out or remove it yourself." % out)
    if args.group_id_mode == "keyed" and not args.hmac_key_file:
        sys.exit("keyed mode needs --hmac-key-file")

    df, day_info = load_days()
    print("rows: %d (days: %s)" % (len(df), ", ".join(day_info)))
    host = df["url"].map(lambda u: (urlparse(str(u)).hostname or "").lower())
    plain = host.map(lambda h: hashlib.sha256(h.encode()).hexdigest())
    y = df["label"].astype(int).values
    splits = list(StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
                  .split(np.zeros(len(y)), y, plain.values))
    test_idx = set(splits[TEST_FOLD][1].tolist())
    df["split"] = ["test" if i in test_idx else "train" for i in range(len(df))]
    if args.group_id_mode == "plain":
        df["group_id"] = plain
    else:
        key = Path(args.hmac_key_file).read_bytes().strip()
        df["group_id"] = host.map(lambda h: hmac.new(key, h.encode(), hashlib.sha256).hexdigest())
    overlap = len(set(df.loc[df.split == "train", "group_id"]) & set(df.loc[df.split == "test", "group_id"]))
    print("split: train=%d test=%d, train/test group overlap=%d" % ((df.split == "train").sum(), (df.split == "test").sum(), overlap))
    if overlap:
        sys.exit("train/test hostname overlap - aborting.")
    df["record_id"] = np.arange(1, len(df) + 1)

    # check against the frozen draft test set
    split_check = "draft test.csv not found - not checked"
    dp = Path(args.draft_test)
    if dp.exists():
        pub = pd.read_csv(dp, low_memory=False)
        cols = [c for c in pub.columns if c in df.columns]

        def keys(d):
            o = pd.DataFrame(index=d.index)
            for c in cols:
                n = pd.to_numeric(d[c], errors="coerce")
                o[c] = np.where(n.notna() | d[c].isna(), n.map(lambda v: "nan" if pd.isna(v) else "%.6g" % v), d[c].astype(str))
            return Counter(map(tuple, o.values.tolist()))
        matched = sum((keys(df[df.split == "test"]) & keys(pub)).values())
        split_check = "%d/%d draft test rows reproduced (test size %d)" % (matched, len(pub), (df.split == "test").sum())
        print("split check:", split_check)
        if matched != len(pub) or (df.split == "test").sum() != len(pub):
            sys.exit("split does NOT reproduce the frozen draft test set - aborting.")

    # predictions from the existing verified model (read-only)
    model = joblib.load(args.model)
    tj = json.loads(Path(args.threshold_file).read_text())
    tkey = next((k for k in ("phishing_threshold", "threshold", "selected_threshold", "best_threshold", "verified_threshold") if k in tj), None)
    if tkey is None and isinstance(tj, dict):
        nums = [k for k, v in tj.items() if isinstance(v, (int, float)) and 0 < v < 1]
        tkey = nums[0] if len(nums) == 1 else None
    if tkey is None:
        sys.exit("cannot find the threshold in %s (keys: %s)" % (args.threshold_file, list(tj)))
    thr = float(tj[tkey])
    print("threshold %.3f read from key '%s'" % (thr, tkey))
    if list(model.classes_) != [0, 1] or list(getattr(model, "feature_names_in_", config.ALL_FEATURES)) != list(config.ALL_FEATURES):
        sys.exit("model classes/feature order differ from config - aborting.")
    prob = model.predict_proba(df[config.ALL_FEATURES])[:, 1]
    df["aepds_prob_phishing"], df["aepds_pred"] = prob, (prob >= thr).astype(int)

    cols = META_COLS + list(config.ALL_FEATURES) + DIAG_COLS + PRED_COLS
    pubdf = df.reindex(columns=cols)
    bad = scan_df(pubdf, "live_dataset")
    if bad:
        sys.exit("URL/hostname-like text found in output columns %s - aborting, nothing written." % bad)

    (out / "data" / "collection_manifests").mkdir(parents=True)
    (out / "data" / "collection_diagnostics").mkdir(parents=True)
    (out / "results").mkdir()
    pubdf.to_csv(out / "data" / "live_dataset.csv", index=False)
        # Include the verified trained model.
    model_src = Path(args.model)
    model_dst = out / "models" / model_src.name
    model_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_src, model_dst)

    if sha256_file(model_src) != sha256_file(model_dst):
        raise RuntimeError("Model copy integrity check failed.")

    skipped = []
    def copy_checked(src, dst):
        if scan_text(src):
            skipped.append(str(src.relative_to(ROOT))); return
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
    for d, inf in day_info.items():
        base = ROOT / "data" / inf["archive"] / d
        copy_checked(base / "manifest.json", out / "data" / "collection_manifests" / (d + ".json"))
        copy_checked(base / "diagnostics.txt", out / "data" / "collection_diagnostics" / (d + ".txt"))
    rec = ROOT / "data" / "live_archive_day7_fixed" / "2026-11-14" / "seven_day_recall_analysis.txt"
    if rec.exists():
        copy_checked(rec, out / "results" / "seven_day_recall_analysis.txt")
    mdir = Path(config.MODELS_DIR)
    for rel in ["paired_test_predictions.csv", "paired_stats_results", "realistic_manipulation_results"]:
        p = mdir / rel
        files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file()) if p.exists() else []
        for q in files:
            if q.suffix.lower() == ".csv":
                if scan_df(pd.read_csv(q, low_memory=False), q.name):
                    skipped.append(str(q.relative_to(ROOT))); continue
                dst = out / "results" / q.relative_to(mdir); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(q, dst)
            else:
                copy_checked(q, out / "results" / q.relative_to(mdir))
    if skipped:
        print("NOT copied (URL-like text found, review manually): %s" % skipped)

    # data dictionary
    lines = ["# Data dictionary - data/live_dataset.csv", "",
             "All dataset columns are described in this data dictionary", "",
             "| column | description |", "|---|---|"]
    lines += ["| %s | %s |" % (c, DICTIONARY.get(c, "Description not yet provided")) for c in cols]
    (out / "DATA_DICTIONARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import sklearn
    info = {
        "built_utc": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
        "python": sys.version, "platform": platform.platform(),
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "rows": int(len(pubdf)), "train_rows": int((pubdf.split == "train").sum()), "test_rows": int((pubdf.split == "test").sum()),
        "label_counts": {str(k): int(v) for k, v in pubdf.label.value_counts().items()},
        "split_procedure": {"class": "sklearn.model_selection.StratifiedGroupKFold", "n_splits": N_SPLITS, "shuffle": True,
                            "random_state": SEED, "groups": "SHA-256 hex digest of urlparse(url).hostname.lower()",
                            "test_fold_index_0_based": TEST_FOLD, "row_order": "daily files concatenated in date order"},
        "split_check_vs_frozen_draft": split_check, "group_id_mode": args.group_id_mode,
        "model": {"file": (Path("models") / Path(args.model).name).as_posix(), "sha256": sha256_file(args.model), "type": type(model).__name__,
                  "classes": [int(c) for c in model.classes_], "threshold": thr, "threshold_source": Path(args.threshold_file).name},
        "extractor_file_sha256": sha256_file(ROOT / "src" / "feature_extractor.py"),
        "days": day_info,
        "failed_day7_archive": "data/live_archive/2026-11-14 (kept privately, excluded: fetch failure on every row)",
        "files_not_copied_url_like_text": skipped,
        "notes": ["Labels come from OpenPhish and Tranco and are not independently verified.",
                  "Duplicate URLs inside a day are retained; the grouped split prevents hostname leakage across train/test.",
                  "Five features are constant placeholders in the extractor.", "No raw URLs or hostnames are published."],
    }
    (out / "release_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")
    (out / "MANIFEST.sha256").write_text("\n".join("%s  %s" % (sha256_file(p), p.relative_to(out).as_posix()) for p in files) + "\n")
    print("\nWritten to %s: %d files + MANIFEST.sha256" % (out, len(files)))
    print("Data dictionary generated.")

if __name__ == "__main__":
    main()
