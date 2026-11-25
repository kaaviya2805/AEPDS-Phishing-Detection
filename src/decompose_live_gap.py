"""
AEPDS revision, Step 2a: decomposition of the static-to-live performance gap.
Phishing = positive class (label 1). The threshold is fixed; nothing is tuned on live data.

  A   UCI held-out test set, real features
  B1  A with the 5 placeholder features frozen at the constants the live extractor emits
  B2  B1 + simulated lookup failures (fallback -1) at failure rates observed on live data
        (v2 = fixed extractor; v1 = original extractor, i.e. what the bug would have done)
  C   live URLs (v2): page alive AND every lookup succeeded
  D   live URLs (v2): everything as collected, plus split by page alive / not alive

Run:
  python -m src.decompose_live_gap --v2_dirs data/live_archive/2026-11-08 ^
         --v1_dir data/live_archive_v1/2026-11-07
"""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from . import config, preprocessing

PLACEHOLDERS = {"web_traffic": 0, "Page_Rank": 0, "Google_Index": 1,
                "Links_pointing_to_page": 0, "Statistical_report": 1}
SIM = {"ok_domain_reg_length": "Domain_registeration_length", "ok_age_of_domain": "age_of_domain",
       "ok_abnormal_url": "Abnormal_URL", "ok_dns": "DNSRecord"}
LOOKUP_FLAGS = ["ok_ssl", "ok_domain_reg_length", "ok_age_of_domain", "ok_abnormal_url", "ok_dns"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load_days(dirs):
    frames = []
    for d in dirs:
        f = pd.read_csv(Path(d) / "live_features.csv")
        f["day"] = Path(d).name
        frames.append(f)
    df = (pd.concat(frames, ignore_index=True).sort_values("day").drop_duplicates("url_sha256", keep="first"))
    df["y"] = (df["label_source"] == "openphish_feed").astype(int)   # independent of the label column
    return df


def score(model, X, y, t):
    pred = (model.predict_proba(X[config.ALL_FEATURES])[:, 1] >= t).astype(int)
    y = np.asarray(y)
    tp = int(((y == 1) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    rl, rh = wilson(tp, tp + fn); fl, fh = wilson(fp, fp + tn)
    return dict(n_phish=tp + fn, n_legit=fp + tn,
                recall=tp / (tp + fn) if tp + fn else np.nan, recall_lo=rl, recall_hi=rh,
                fpr=fp / (fp + tn) if fp + tn else np.nan, fpr_lo=fl, fpr_hi=fh)


def fail_rates(df):
    return {c: {f: 1 - df.loc[df["y"] == c, f].astype(bool).mean() for f in SIM} for c in (0, 1)}


def simulate_failures(X, y, rates, seed):
    rng = np.random.default_rng(seed)
    Xs = X.reset_index(drop=True).copy()
    y = np.asarray(y)
    for flag, feat in SIM.items():
        p = np.where(y == 1, rates[1][flag], rates[0][flag])
        Xs.loc[rng.random(len(Xs)) < p, feat] = -1
    return Xs


def sim_score(model, X, y, t, rates, reps=20):
    rs, fs = [], []
    for s in range(reps):
        r = score(model, simulate_failures(X, y, rates, s), y, t)
        rs.append(r["recall"]); fs.append(r["fpr"])
    out = score(model, X, y, t)
    out.update(recall=np.mean(rs), recall_lo=np.percentile(rs, 2.5), recall_hi=np.percentile(rs, 97.5),
               fpr=np.mean(fs), fpr_lo=np.percentile(fs, 2.5), fpr_hi=np.percentile(fs, 97.5))
    return out


def fmt(r, k):
    return f"{100 * r[k]:5.1f} [{100 * r[k + '_lo']:5.1f}-{100 * r[k + '_hi']:5.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2_dirs", nargs="+", required=True)
    ap.add_argument("--v1_dir", default=None)
    ap.add_argument("--threshold", type=float, default=0.254)
    args = ap.parse_args()
    t = args.threshold
    model = joblib.load(Path(config.MODELS_DIR) / "stacking_model_verified.joblib")

    df = preprocessing.clean(preprocessing.load_raw())
    _, Xte, _, yte = preprocessing.get_train_test_split(df)
    Xte = Xte[config.ALL_FEATURES].reset_index(drop=True)
    yte = yte.reset_index(drop=True)
    XB1 = Xte.assign(**PLACEHOLDERS)

    live_all = load_days(args.v2_dirs)
    ok_rows = live_all["extract_error"].fillna("").eq("") & live_all[config.ALL_FEATURES].notna().all(axis=1)
    live = live_all[ok_rows].copy()
    print(f"v2 live rows: {len(live_all)} collected, {len(live)} scoreable "
          f"({len(live_all) - len(live)} had no feature vector)")
    live[LOOKUP_FLAGS] = live[LOOKUP_FLAGS].astype(bool)
    live["page_alive"] = live["page_alive"].astype(bool)
    complete = live["page_alive"] & live[LOOKUP_FLAGS].all(axis=1)

    rows = [("A   UCI test, real features", score(model, Xte, yte, t)),
            ("B1  A + 5 placeholders frozen", score(model, XB1, yte, t)),
            ("B2  B1 + lookup failures, v2 rates", sim_score(model, XB1, yte, t, fail_rates(live_all)))]
    if args.v1_dir:
        v1 = load_days([args.v1_dir])
        rows.append(("B2' B1 + lookup failures, v1 rates", sim_score(model, XB1, yte, t, fail_rates(v1))))
    rows += [("C   live, complete cases", score(model, live[complete], live.loc[complete, "y"], t)),
             ("D   live, all as collected", score(model, live, live["y"], t)),
             ("D1  live, page alive", score(model, live[live.page_alive], live.loc[live.page_alive, "y"], t)),
             ("D2  live, page not alive", score(model, live[~live.page_alive], live.loc[~live.page_alive, "y"], t))]

    print(f"\nthreshold = {t}; values are % with 95% interval (Wilson; B2 = 2.5-97.5 percentile of 20 simulations)")
    print(f"{'stage':38s}{'n_phish':>8s}{'n_legit':>8s}   {'recall':22s}{'false-positive rate':22s}")
    for name, r in rows:
        print(f"{name:38s}{r['n_phish']:8d}{r['n_legit']:8d}   {fmt(r, 'recall'):22s}{fmt(r, 'fpr'):22s}")

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame([{"stage": n, **r} for n, r in rows]).to_csv("results/decomposition_stages.csv", index=False)

    feats = [f for f in config.ALL_FEATURES if f not in PLACEHOLDERS]
    alive = live[live.page_alive]
    for cls, name in ((1, "phishing"), (0, "legitimate")):
        u = Xte.loc[yte == cls, feats].mean()
        l = alive.loc[alive["y"] == cls, feats].mean()
        d = pd.DataFrame({"UCI_mean": u, "live_mean": l})
        d["abs_diff"] = (d.UCI_mean - d.live_mean).abs()
        print(f"\nLargest mean shifts, {name} (UCI test vs live pages that are alive):")
        print(d.sort_values("abs_diff", ascending=False).head(8).round(3).to_string())
    print("\nSaved -> results/decomposition_stages.csv")


if __name__ == "__main__":
    main()