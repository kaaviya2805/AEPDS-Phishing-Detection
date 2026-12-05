#!/usr/bin/env python3
r"""
AEPDS - extra analyses for the revision (supervisor comments 1-5 and 7, cv test).
Run from the repository root with the Zenodo archive extracted into release/.
Nothing here needs the network. Results are written to revision_results/.

  python -m src.revision_analyses categories    # C1: extraction-status categories, per-category metrics
  python -m src.revision_analyses sensitivity   # C2: feature-wise fallback sensitivity (top-k features)
  python -m src.revision_analyses cv --folds 10 --repeats 3     # C3: repeated CV + corrected resampled t-test (slow)
  python -m src.revision_analyses cvtest --csv fold_scores.csv --a PSO_XGB --b AEPDS_stack   # C3: test on existing scores
  python -m src.revision_analyses grouped       # C4: random split vs hostname-grouped split (live data)
  python -m src.revision_analyses ci            # C5: 95% CIs, hostname-clustered bootstrap
  python -m src.revision_analyses timing --from-stack <name>                                   # C7: cost

Conventions: label 1 = phishing, 0 = legitimate; prediction = probability >= 0.254.
"""
import argparse
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy import stats

THRESHOLD = 0.254
SEED = 42
OK_COLS = ["ok_ssl", "ok_domain_reg_length", "ok_age_of_domain", "ok_abnormal_url", "ok_dns"]
OUT = "revision_results"


# ---------------------------------------------------------------- helpers
def features():
    from src import config
    return list(config.ALL_FEATURES)


def to_bool(s):
    return s.astype(str).str.strip().str.lower().map(
        {"true": True, "1": True, "1.0": True, "false": False, "0": False, "0.0": False})


def has_text(s):
    t = s.astype(str).str.strip().str.lower()
    return s.notna() & ~t.isin(["", "nan", "none", "[]", "{}", "0", "0.0", "false"])


def load(release):
    d = pd.read_csv(os.path.join(release, "data", "live_dataset.csv"), low_memory=False)
    rep = pd.read_csv(os.path.join(release, "data", "repeated_url_records.csv"))["record_id"].astype(int)
    return d, d[~d["record_id"].isin(rep)].copy()


def counts(y, p):
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(int)
    return (int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum()),
            int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum()))


def rates(tp, fp, fn, tn):
    rec = tp / (tp + fn) if tp + fn else np.nan
    pre = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * pre * rec / (pre + rec) if (pre == pre and rec == rec and pre + rec > 0) else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    return dict(recall=rec, precision=pre, f1=f1, fpr=fpr)


def metrics(y, p):
    tp, fp, fn, tn = counts(y, p)
    return dict(n=len(y), n_phish=tp + fn, n_legit=fp + tn, tp=tp, fp=fp, fn=fn, tn=tn, **rates(tp, fp, fn, tn))


def save(df, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    df.to_csv(path, index=False)
    print(f"\nsaved -> {path}")


def show(df, floats=3):
    with pd.option_context("display.width", 220, "display.max_columns", 50, "display.float_format",
                           lambda v: f"{v:.{floats}f}"):
        print(df.to_string(index=False))


# ---------------------------------------------------------------- C1
def categories(a):
    d, u = load(a.release)
    for name, df in (("all_records", d), ("unique_urls", u)):
        df = df.copy()
        print(f"\n=== basis: {name} ({len(df)} records) ===")
        if name == "all_records":
            for c in ("extract_error", "lookup_errors", "http_status"):
                print(f"  values in {c}: {df[c].astype(str).value_counts().head(6).to_dict()}")
        fetch_ok = to_bool(df["fetch_ok"]).fillna(False)
        status = pd.to_numeric(df["http_status"], errors="coerce")
        unavailable = ~fetch_ok | status.isna() | (status >= 400)
        failed = has_text(df["extract_error"])
        flags = pd.concat([to_bool(df[c]) for c in OK_COLS], axis=1)
        partial = (flags.eq(False).any(axis=1)) | has_text(df["lookup_errors"])
        cat = np.select([unavailable, failed, partial],
                        ["4 website unavailable / HTTP error", "3 extraction failed", "2 partial extraction (fallback used)"],
                        default="1 successful extraction")
        df["category"] = cat
        df["lookup_ok_share"] = flags.astype(float).mean(axis=1)
        pred = df["aepds_pred"].astype(int)
        rows = []
        groups = list(df.groupby("category")) + [("ALL", df)]
        clean = df[df["category"] == "1 successful extraction"]
        fb = df[df["category"] != "1 successful extraction"]
        groups += [("clean (cat 1)", clean), ("not clean (cat 2-4)", fb)]
        for k, g in groups:
            m = metrics(g["label"], g["aepds_pred"])
            m.update(category=k, pct_of_records=100 * len(g) / len(df),
                     lookup_success_rate=g["lookup_ok_share"].mean() if len(g) else np.nan)
            rows.append(m)
        t = pd.DataFrame(rows)[["category", "n", "pct_of_records", "n_phish", "n_legit", "recall", "precision", "f1",
                                "fpr", "lookup_success_rate"]]
        show(t)
        save(t, f"live_categories_{name}.csv")
    print("\nNote: categories are exclusive, assigned in the order 4, 3, 2, 1. Recall/precision are undefined (nan) when a"
          "\ncategory has no phishing / no predicted-phishing records. 'lookup_success_rate' = mean of the five ok_* flags."
          "\nCheck the 'values in ...' lines above: if extract_error / lookup_errors use another 'empty' marker, tell me.")


# ---------------------------------------------------------------- C2
def sensitivity(a):
    from sklearn.inspection import permutation_importance
    F = features()
    d, _ = load(a.release)
    model = joblib.load(os.path.join(a.release, "models", "stacking_model_verified.joblib"))
    X, y = d[F].copy(), d["label"].astype(int).to_numpy()

    def run(Xm):
        return metrics(y, (model.predict_proba(Xm[F])[:, 1] >= THRESHOLD).astype(int))

    base = run(X)
    const = [c for c in F if X[c].nunique() <= 1]
    cand = [c for c in F if c not in const]
    imp = permutation_importance(model, X[F], y, scoring="roc_auc", n_repeats=a.repeats, random_state=SEED, n_jobs=1)
    order = pd.Series(imp.importances_mean, index=F)[cand].sort_values(ascending=False)
    top = list(order.index[:a.top])
    print("Constant features excluded:", const)
    print("Top features (permutation importance, ROC-AUC drop on live data):")
    print(order.head(a.top).round(4).to_string())
    fills = {"0": 0.0, "-1": -1.0, "1": 1.0}
    rows = [dict(scenario="baseline (no change)", fallback="-", **{k: base[k] for k in ("recall", "precision", "f1", "fpr")})]
    for feat in top + ["ALL top-%d together" % a.top]:
        cols = top if feat.startswith("ALL") else [feat]
        for fn, fv in list(fills.items()) + [("mean", None)]:
            Xm = X.copy()
            for c in cols:
                Xm[c] = X[c].mean() if fv is None else fv
            m = run(Xm)
            rows.append(dict(scenario=feat, fallback=fn, **{k: m[k] for k in ("recall", "precision", "f1", "fpr")}))
    t = pd.DataFrame(rows)
    for k in ("recall", "precision", "f1", "fpr"):
        t["d_" + k] = t[k] - base[k]
    show(t[["scenario", "fallback", "recall", "precision", "f1", "fpr", "d_recall", "d_f1", "d_fpr"]])
    save(t, "feature_wise_fallback_sensitivity.csv")
    save(order.rename("perm_importance_auc_drop").reset_index().rename(columns={"index": "feature"}),
         "permutation_importance_live.csv")
    print("\nNote: each row replaces the feature for ALL 2,086 live records (threshold 0.254); 'mean' = mean of that feature in"
          "\nthe live data. The importance ranking is permutation importance of the released stacking model on the live data.")


# ---------------------------------------------------------------- C3
def cvtest(a):
    t = pd.read_csv(a.csv)
    x, y = t[a.a].to_numpy(float), t[a.b].to_numpy(float)
    dlt = y - x
    J = len(dlt)
    mean, sd = dlt.mean(), dlt.std(ddof=1)
    ratio = a.test_frac / (1 - a.test_frac)
    se_naive = sd / np.sqrt(J)
    se_corr = np.sqrt((1 / J + ratio) * sd ** 2)
    tn = mean / se_naive if se_naive > 0 else np.nan
    tc = mean / se_corr if se_corr > 0 else np.nan
    pn = 2 * stats.t.sf(abs(tn), J - 1)
    pc = 2 * stats.t.sf(abs(tc), J - 1)
    ci = (mean - stats.t.ppf(0.975, J - 1) * se_corr, mean + stats.t.ppf(0.975, J - 1) * se_corr)
    try:
        pw = stats.wilcoxon(x, y).pvalue
    except ValueError:
        pw = np.nan
    print(f"{a.b} minus {a.a}: n scores = {J}, test fraction = {a.test_frac}")
    print(f"mean difference            {mean:+.5f}")
    print(f"naive paired t-test        t = {tn:.3f}, p = {pn:.4f}   (assumes independent folds; too liberal)")
    print(f"corrected resampled t-test t = {tc:.3f}, p = {pc:.4f}   (Nadeau & Bengio 2003), 95% CI [{ci[0]:+.5f}, {ci[1]:+.5f}]")
    print(f"Wilcoxon signed-rank       p = {pw:.4f}   (same independence caveat)")
    print(f"effect size Cohen's dz     {mean / sd if sd > 0 else np.nan:.3f}   (mean difference / SD of differences)")
    print("\nInput: one row per fold (or per fold x repeat), one column per model, same folds for both models."
          "\nReport the corrected p-value and CI; present the naive tests only as exploratory.")


def nb_stats(x, y, test_frac):
    """Paired comparison of per-fold scores y vs x: naive t, Nadeau-Bengio corrected resampled t, Wilcoxon, Cohen's dz."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dlt = y - x
    J = len(dlt)
    mean, sd = dlt.mean(), dlt.std(ddof=1)
    ratio = test_frac / (1 - test_frac)
    se_naive, se_corr = sd / np.sqrt(J), np.sqrt((1 / J + ratio) * sd ** 2)
    tn = mean / se_naive if se_naive > 0 else np.nan
    tc = mean / se_corr if se_corr > 0 else np.nan
    q = stats.t.ppf(0.975, J - 1)
    try:
        pw = stats.wilcoxon(x, y).pvalue
    except ValueError:
        pw = np.nan
    return dict(n_scores=J, mean_diff=mean, t_naive=tn, p_naive=2 * stats.t.sf(abs(tn), J - 1),
                t_corrected=tc, p_corrected=2 * stats.t.sf(abs(tc), J - 1),
                ci_low=mean - q * se_corr, ci_high=mean + q * se_corr,
                cohens_dz=mean / sd if sd > 0 else np.nan, p_wilcoxon=pw)


def holm_adjust(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def cv_report(t, folds, models):
    """Corrected tests from a table of fold scores (columns = models)."""
    print("\nF1 per model (mean +- SD over", len(t), "folds):")
    for name in models:
        print(f"  {name:14s} {100 * t[name].mean():.2f} +- {100 * t[name].std(ddof=1):.2f}")
    pairs = [("aepds_stack", b) for b in models if b != "aepds_stack"] + [("pso_xgb", "default_xgb")]
    if "pso_xgb_sec3" in models:
        pairs += [("pso_xgb_sec3", "default_xgb"), ("aepds_stack", "pso_xgb_sec3")]
    pairs = list(dict.fromkeys(pairs))
    res = []
    for x, b in pairs:
        r = nb_stats(t[b], t[x], 1.0 / folds)   # test fraction of each fold = 1/folds
        r["comparison"] = f"{x} - {b}"
        res.append(r)
    out = pd.DataFrame(res)
    out["p_corrected_holm"] = holm_adjust(out["p_corrected"])
    out = out[["comparison", "n_scores", "mean_diff", "ci_low", "ci_high", "cohens_dz", "t_corrected", "p_corrected",
               "p_corrected_holm", "p_naive", "p_wilcoxon"]]
    print()
    show(out, 4)
    save(out, "cv_corrected_tests.csv")
    print(f"\nCorrected resampled t-test (Nadeau & Bengio): variance factor 1/{len(t)} + {1.0 / folds / (1 - 1.0 / folds):.4f} "
          f"(= n_test/n_train for {folds}-fold CV), {len(t) - 1} degrees of freedom; Holm over {len(out)} comparisons."
          "\nReport p_corrected_holm and the CI; p_naive and p_wilcoxon are the uncorrected tests (exploratory).")


def cv(a):
    path = os.path.join(OUT, "cv_fold_scores.csv")
    if a.from_scores:
        t = pd.read_csv(a.from_scores)
        models = [c for c in t.columns if c not in ("repeat", "fold")]
        print("recomputing the tests from", a.from_scores, "| models:", models)
        return cv_report(t, a.folds, models)
    from sklearn.base import clone
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from xgboost import XGBClassifier
    from src import config, preprocessing
    F = list(config.ALL_FEATURES)
    df = preprocessing.clean(preprocessing.load_raw())
    X, y = df[F], df["label"]
    st = joblib.load(os.path.join(a.release, "models", "stacking_model_verified.joblib"))
    xgb_base = st.named_estimators_["xgb"]
    print("AEPDS configuration cloned from the released model:", {n: type(e).__name__ for n, e in st.named_estimators_.items()},
          "| final estimator:", type(st.final_estimator_).__name__, "| internal cv:", st.get_params().get("cv"))
    print("PSO-XGBoost settings:", {k: xgb_base.get_params()[k] for k in
          ("learning_rate", "max_depth", "n_estimators", "subsample", "colsample_bytree", "min_child_weight", "gamma")})
    models = {
        "default_xgb": lambda: XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1),
        "pso_xgb": lambda: clone(xgb_base),
        "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "aepds_stack": lambda: clone(st),
    }
    if a.paper_params_json:
        import json
        bp = json.load(open(a.paper_params_json))["best_params"]
        models["pso_xgb_sec3"] = lambda: XGBClassifier(**bp, eval_metric="logloss", random_state=SEED, n_jobs=-1)
        print("extra model 'pso_xgb_sec3' (settings described in manuscript Section 3):", bp)
    rskf = RepeatedStratifiedKFold(n_splits=a.folds, n_repeats=a.repeats, random_state=SEED)
    rows, total = [], a.folds * a.repeats
    os.makedirs(OUT, exist_ok=True)
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        r = dict(repeat=i // a.folds + 1, fold=i % a.folds + 1)
        for name, make in models.items():
            m = make().fit(X.iloc[tr], y.iloc[tr])
            r[name] = f1_score(y.iloc[te], m.predict(X.iloc[te]))
        rows.append(r)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"  fold {i + 1}/{total} done", {k: round(v, 4) for k, v in r.items() if k not in ("repeat", "fold")}, flush=True)
    cv_report(pd.DataFrame(rows), a.folds, list(models))
    print(f"Fold scores saved in {path}.")


# ---------------------------------------------------------------- C4
def make_learner():
    try:
        from xgboost import XGBClassifier
        return "XGBoost(lr=0.084, depth=10, 329 trees)", lambda: XGBClassifier(
            learning_rate=0.084, max_depth=10, n_estimators=329, eval_metric="logloss", random_state=SEED, n_jobs=-1)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return "HistGradientBoosting (xgboost not installed)", lambda: HistGradientBoostingClassifier(random_state=SEED)


def grouped(a):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    F = features()
    d, _ = load(a.release)
    X, y, g = d[F], d["label"].astype(int).to_numpy(), d["group_id"].astype(str).to_numpy()
    lname, make = make_learner()
    print("learner:", lname, "| 5-fold, seed 42, threshold 0.5 (new models trained on live folds)")
    schemes = {"random split (StratifiedKFold)": StratifiedKFold(5, shuffle=True, random_state=SEED),
               "hostname-grouped (StratifiedGroupKFold)": StratifiedGroupKFold(5, shuffle=True, random_state=SEED)}
    rows = []
    for name, cv in schemes.items():
        oof = np.zeros(len(d))
        leak, per = [], []
        for tr, te in cv.split(X, y, g if "Group" in type(cv).__name__ else None):
            m = make().fit(X.iloc[tr], y[tr])
            p = m.predict_proba(X.iloc[te])[:, 1]
            oof[te] = p
            leak.append(np.isin(g[te], g[tr]).mean())
            per.append(metrics(y[te], (p >= 0.5).astype(int)))
        pooled = metrics(y, (oof >= 0.5).astype(int))
        rows.append(dict(scheme=name, recall=pooled["recall"], precision=pooled["precision"], f1=pooled["f1"],
                         fpr=pooled["fpr"], auc=roc_auc_score(y, oof),
                         recall_sd=np.nanstd([r["recall"] for r in per], ddof=1),
                         pct_test_records_with_host_in_train=100 * np.mean(leak)))
    t = pd.DataFrame(rows)
    show(t)
    save(t, "random_vs_grouped_live.csv")
    print("\nMetrics are pooled out-of-fold predictions. The last column is the share of validation records whose hostname"
          "\nalso appears in the training folds (about 0% for the grouped scheme). The UCI file has no hostnames, so this"
          "\ncomparison is only possible on the live data.")


# ---------------------------------------------------------------- C5
def ci(a):
    d, u = load(a.release)
    rng = np.random.default_rng(SEED)
    rows = []
    for name, df in (("all_records", d), ("unique_urls", u)):
        y, p = df["label"].astype(int).to_numpy(), df["aepds_pred"].astype(int).to_numpy()
        codes, uniq = pd.factorize(df["group_id"].astype(str))
        G = len(uniq)
        cnt = np.zeros((G, 4))
        for k, v in enumerate([(y == 1) & (p == 1), (y == 0) & (p == 1), (y == 1) & (p == 0), (y == 0) & (p == 0)]):
            cnt[:, k] = np.bincount(codes, weights=v.astype(float), minlength=G)
        obs = rates(*cnt.sum(0))
        boots = {k: np.empty(a.n_boot) for k in obs}
        for i in range(a.n_boot):
            w = np.bincount(rng.integers(0, G, G), minlength=G)
            r = rates(*(w @ cnt))
            for k in obs:
                boots[k][i] = r[k]
        tp, fp, fn, tn = cnt.sum(0)
        wil = {"recall": (tp, tp + fn), "fpr": (fp, fp + tn), "precision": (tp, tp + fp)}
        for k in ("recall", "precision", "f1", "fpr"):
            lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
            wl = wh = np.nan
            if k in wil:
                x, n = wil[k]
                z = 1.96
                c = (x / n + z * z / (2 * n)) / (1 + z * z / n)
                h = z * np.sqrt(x / n * (1 - x / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
                wl, wh = c - h, c + h
            rows.append(dict(basis=name, metric=k, estimate=obs[k], ci_low=lo, ci_high=hi,
                             wilson_low=wl, wilson_high=wh, n_clusters=G, n_records=len(df)))
    t = pd.DataFrame(rows)
    show(t)
    save(t, "live_metrics_with_ci.csv")
    print(f"\nMethod: percentile bootstrap, {a.n_boot} resamples of whole hostname clusters (group_id), seed 42. Wilson = "
          "\nURL-level interval treating records as independent, shown for comparison only. Clusters are hostnames, not"
          "\nregistered domains, so describe them as hostname-clustered.")


# ---------------------------------------------------------------- C7
def timing(a):
    import io
    F = features()
    d, _ = load(a.release)
    spath = os.path.join(a.release, "models", "stacking_model_verified.joblib")
    st = joblib.load(spath)
    if a.from_stack:
        xm, cols, label = st.named_estimators_[a.from_stack], F, f"standalone '{a.from_stack}' (base learner of the stack)"
        buf = io.BytesIO()
        joblib.dump(xm, buf)
        xmb = len(buf.getvalue()) / 1e6
    else:
        obj = joblib.load(a.xgb)
        xm, cols = (obj["model"], obj.get("selected_features", F)) if isinstance(obj, dict) else (obj, F)
        label, xmb = f"standalone XGBoost ({os.path.basename(a.xgb)})", os.path.getsize(a.xgb) / 1e6

    def bench(model, c, name, mb):
        X = d[c]
        model.predict_proba(X.iloc[:20])
        t0 = time.perf_counter()
        for _ in range(5):
            model.predict_proba(X)
        batch = (time.perf_counter() - t0) / 5
        one = X.iloc[:200]
        t0 = time.perf_counter()
        for i in range(len(one)):
            model.predict_proba(one.iloc[[i]])
        single = (time.perf_counter() - t0) / len(one)
        return dict(model=name, features=len(c), file_mb=mb,
                    batch_2086_ms=1000 * batch, per_record_ms_in_batch=1000 * batch / len(X), single_record_ms=1000 * single)

    t = pd.DataFrame([bench(xm, cols, label, xmb), bench(st, F, "AEPDS stacking", os.path.getsize(spath) / 1e6)])
    t["slowdown_vs_standalone"] = t["single_record_ms"] / t.loc[0, "single_record_ms"]
    show(t, 3)
    save(t, "inference_cost.csv")
    print("\nTimes are wall-clock on this computer (CPU, predict_proba only, without feature extraction); state the hardware.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("categories", "sensitivity", "grouped", "ci", "timing", "cvtest", "cv"):
        p = sub.add_parser(n)
        p.add_argument("--release", default="release")
        if n == "sensitivity":
            p.add_argument("--top", type=int, default=8)
            p.add_argument("--repeats", type=int, default=5)
        if n == "ci":
            p.add_argument("--n-boot", type=int, default=10000)
        if n == "timing":
            p.add_argument("--xgb", default="models/ammds_model.joblib")
            p.add_argument("--from-stack", default=None, help="name of the XGBoost base learner inside the stack")
        if n == "cv":
            p.add_argument("--folds", type=int, default=10)
            p.add_argument("--repeats", type=int, default=3)
            p.add_argument("--from-scores", default=None, help="skip training; recompute the tests from a saved cv_fold_scores.csv")
            p.add_argument("--paper-params-json", default=None,
                           help="PSO history json whose best_params are also evaluated (e.g. models/pso_history.json)")
        if n == "cvtest":
            p.add_argument("--csv", required=True)
            p.add_argument("--a", required=True)
            p.add_argument("--b", required=True)
            p.add_argument("--test-frac", type=float, default=0.1)
    a = ap.parse_args()
    {"categories": categories, "sensitivity": sensitivity, "grouped": grouped, "ci": ci,
     "timing": timing, "cvtest": cvtest, "cv": cv}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
