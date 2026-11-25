"""
AEPDS - READ-ONLY check: can the frozen live hostname split be reproduced by code?

The split in public_release_draft/data/live_hostname_split/ was not created by any
script in the project. This script rebuilds candidate splits in memory
(StratifiedGroupKFold, 5 folds, shuffle=True, random_state=42, grouped by hostname)
from the PRIVATE archives and compares each candidate TEST fold with the existing
public test.csv.

It writes NOTHING, uses NO network and never prints URLs or hostnames.

Run from the project root:
    python check_split_reproducibility.py | Tee-Object split_check.txt
"""
import sys
import warnings
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
SEED, N_SPLITS = 42, 5


def load_private():
    days = sorted(p.name for p in (ROOT / "data" / "live_archive").iterdir() if p.is_dir())
    frames = []
    for d in days:
        base = ROOT / "data" / "live_archive"
        fixed = ROOT / "data" / "live_archive_day7_fixed" / d
        if fixed.exists():                       # corrected day-7 replaces the failed one
            base = ROOT / "data" / "live_archive_day7_fixed"
        f = pd.read_csv(base / d / "live_features.csv", low_memory=False)
        u = pd.read_csv(base / d / "live_urls_private.csv", low_memory=False).drop_duplicates("url_sha256")
        m = f.merge(u[["url_sha256", "url"]], on="url_sha256", how="left")
        if len(m) != len(f):
            print("WARNING: merge changed row count for %s" % d)
        m["collection_day"] = d
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def host_variants(url):
    out = {}
    try:
        p = urlparse(str(url))
        h = (p.hostname or "").lower()
        out["hostname"] = h
        out["netloc"] = p.netloc.lower()
        out["hostname_no_www"] = h[4:] if h.startswith("www.") else h
    except Exception:
        out["hostname"] = out["netloc"] = out["hostname_no_www"] = ""
    return out


def registered_domain(urls):
    try:
        import tldextract
        ext = tldextract.TLDExtract(suffix_list_urls=())
        res = []
        for u in urls:
            e = ext(str(u))
            res.append((e.domain + "." + e.suffix) if e.suffix else e.domain)
        return res
    except Exception as e:
        print("  (tldextract variant skipped: %r)" % (e,))
        return None


def norm(df, cols):
    out = pd.DataFrame(index=df.index)
    for c in cols:
        s = df[c]
        n = pd.to_numeric(s, errors="coerce")
        isnum = n.notna() | s.isna()
        out[c] = np.where(isnum, n.map(lambda v: "nan" if pd.isna(v) else "%.6g" % v), s.astype(str))
    return list(map(tuple, out.values.tolist()))


def main():
    pub_path = ROOT / "public_release_draft" / "data" / "live_hostname_split"
    pub_test = pd.read_csv(pub_path / "test.csv", low_memory=False)
    pub_train = pd.read_csv(pub_path / "train.csv", low_memory=False)
    allp = load_private()
    print("private rows (days concatenated, day-7 = fixed archive): %d" % len(allp))
    print("public split rows: train=%d test=%d" % (len(pub_train), len(pub_test)))
    cols = [c for c in pub_test.columns if c in allp.columns]
    print("columns used to match rows: %d of %d public columns" % (len(cols), pub_test.shape[1]))
    keys_all = norm(allp, cols)
    keys_pub = Counter(norm(pub_test, cols))
    uniq = len(set(keys_all)) / max(len(keys_all), 1)
    print("fraction of private rows with a unique match key: %.3f%s" % (uniq, "" if uniq > 0.99 else "  (matching is ambiguous)"))
    y = allp["label"].astype(int).values

    variants = pd.DataFrame([host_variants(u) for u in allp["url"]])
    rd = registered_domain(allp["url"])
    if rd is not None:
        variants["registered_domain"] = rd

    import hashlib
    encodings = {
        "raw": lambda v: v.astype(str).values,
        "factorize(first-seen order)": lambda v: pd.factorize(v.astype(str))[0],
        "sha256": lambda v: np.array([hashlib.sha256(x.encode()).hexdigest() for x in v.astype(str)]),
        "sha1": lambda v: np.array([hashlib.sha1(x.encode()).hexdigest() for x in v.astype(str)]),
        "md5": lambda v: np.array([hashlib.md5(x.encode()).hexdigest() for x in v.astype(str)]),
    }
    # Why this matters: StratifiedGroupKFold orders groups by their sorted labels, so the SAME hostnames
    # labelled as raw text, integer codes or hash strings give DIFFERENT folds.
    print("\n%-17s %-28s %-7s %-9s %-5s %-6s %-9s %-9s %s" % ("hostname def", "group label encoding", "groups", "(chance)", "fold", "test", "labels", "matched", "verdict"))
    chance = len(pub_test) * len(pub_test) / len(y)
    exact = []
    for name in variants.columns:
        encs = encodings if name != "registered_domain" else {"raw": encodings["raw"]}
        for ename, fn in encs.items():
            g = fn(variants[name])
            ngroups = len(set(g.tolist()))
            try:
                splits = list(StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, g))
            except Exception as e:
                print("%-17s %-28s split failed: %r" % (name, ename, e))
                continue
            best = None
            for k, (tr, te) in enumerate(splits):
                matched = sum((Counter(keys_all[i] for i in te) & keys_pub).values())
                if best is None or matched > best[1]:
                    best = (k, matched, len(te), np.bincount(y[te], minlength=2))
            k, matched, nte, lab = best
            ok = (nte == len(pub_test) and matched == len(pub_test))
            if ok:
                exact.append((name + " / " + ename, k))
            print("%-17s %-28s %-7d %-9.0f %-5d %-6d %-9s %-9s %s" % (name, ename, ngroups, chance, k, nte, "%d/%d" % (lab[0], lab[1]),
                  "%d/%d" % (matched, len(pub_test)), "EXACT MATCH" if ok else ""))
    print("\nRESULT:")
    if exact:
        for n, k in exact:
            print("  reproduced exactly: group definition '%s', fold %d (StratifiedGroupKFold n_splits=5, shuffle=True, seed 42)" % (n, k))
        print("  -> the split can be published as code, no need to hand-map rows.")
    else:
        print("  NO candidate reproduces the frozen test set. The split cannot be regenerated from code here;")
        print("  the release must ship a row-to-split assignment file instead (built by matching rows).")
    print("\nRead-only: nothing written; URLs and hostnames never printed.")


if __name__ == "__main__":
    main()
