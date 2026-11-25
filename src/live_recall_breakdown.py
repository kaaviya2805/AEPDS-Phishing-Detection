import argparse
from pathlib import Path
import joblib, numpy as np, pandas as pd, tldextract
from . import config
from .decompose_live_gap import load_days


def reg_domain(url):
    e = tldextract.extract(url)
    return f"{e.domain}.{e.suffix}" if e.suffix else e.domain


def breakdown(d, col):
    rows = []
    for g, sub in d.groupby(col, observed=True, dropna=False):
        p, l = sub[sub["y"] == 1], sub[sub["y"] == 0]
        rows.append({col: g, "n_phish": len(p),
                     "recall_%": round(100 * p["pred"].mean(), 1) if len(p) else np.nan,
                     "n_legit": len(l),
                     "fpr_%": round(100 * l["pred"].mean(), 1) if len(l) else np.nan})
    print(f"\n--- by {col} ---")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2_dirs", nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=0.254)
    a = ap.parse_args()
    model = joblib.load(Path(config.MODELS_DIR) / "stacking_model_verified.joblib")

    d = load_days(a.v2_dirs)
    priv = pd.concat([pd.read_csv(Path(p) / "live_urls_private.csv") for p in a.v2_dirs]).drop_duplicates("url_sha256")
    d = d.merge(priv, on="url_sha256", how="left")
    d = d[d["extract_error"].fillna("").eq("") & d[config.ALL_FEATURES].notna().all(axis=1)].copy()
    d["page_alive"] = d["page_alive"].astype(bool)
    d["proba_phish"] = model.predict_proba(d[config.ALL_FEATURES])[:, 1]
    d["pred"] = (d["proba_phish"] >= a.threshold).astype(int)
    d["status_class"] = d["http_status"].apply(lambda s: "no response" if pd.isna(s) else f"{int(float(s)) // 100}xx")
    d["offsite"] = d["redirected_offsite"].astype(str).map({"True": "off-site", "False": "same-site"}).fillna("n/a")
    d["redirects"] = pd.cut(d["n_redirects"].astype(float), [-1, 0, 2, 100], labels=["0", "1-2", "3+"])
    d["tranco_band"] = pd.cut(d["tranco_rank"], [0, 1_000, 10_000, 100_000, 1_000_000],
                              labels=["1-1k", "1k-10k", "10k-100k", "100k-1M"])
    if "has_password_input" in d:
        d["password_form"] = d["has_password_input"].astype(str).replace({"nan": "not logged"})

    for col in ["page_alive", "status_class", "scheme", "offsite", "redirects", "tranco_band", "day"] + \
               (["password_form"] if "password_form" in d else []):
        breakdown(d, col)

    ap_ = d[(d["y"] == 1) & d["page_alive"]].copy()
    ap_["reg_domain"] = ap_["url"].apply(reg_domain)
    vc = ap_["reg_domain"].value_counts()
    print(f"\nAlive phishing pages: {len(ap_)}; distinct registered domains: {vc.size}; "
          f"top-5 domains hold {100 * vc.head(5).sum() / len(ap_):.1f}%")
    print(vc.head(10).to_string())
    print("\nP(phishing) quantiles, alive phishing:",
          ap_["proba_phish"].quantile([.1, .25, .5, .75, .9]).round(3).to_dict())


if __name__ == "__main__":
    main()