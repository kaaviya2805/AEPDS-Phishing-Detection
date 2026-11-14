"""
AEPDS - Rigorous statistical comparison: AEPDS vs standalone PSO-XGBoost,
both under the leak-free threshold procedure (Supervisor Round 4, #8).

Run (from project root):
    python -m src.rigorous_stat_comparison

Outputs (saved to models/):
    models/rigorous_stat_comparison.json
"""
import json
import os

import pandas as pd

import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar
from xgboost import XGBClassifier

from . import config, preprocessing

SEED = config.RANDOM_STATE
POS_LABEL = 1
VAL_FRAC = 0.20
N_BOOTSTRAP = 1000
FIXED_XGB_PARAMS = dict(learning_rate=0.084, max_depth=10, n_estimators=329,
                         eval_metric="logloss", random_state=SEED, n_jobs=-1)
OUT_JSON = os.path.join(config.MODELS_DIR, "rigorous_stat_comparison.json")


def build_stack():
    xgb = XGBClassifier(**FIXED_XGB_PARAMS)
    rf = RandomForestClassifier(random_state=SEED, n_jobs=-1)
    et = ExtraTreesClassifier(random_state=SEED, n_jobs=-1)
    meta = LogisticRegression(max_iter=1000, random_state=SEED)
    return StackingClassifier(estimators=[("xgb", xgb), ("rf", rf), ("et", et)],
                               final_estimator=meta, cv=5, stack_method="predict_proba", n_jobs=-1)


def tune_threshold(proba_val, y_val):
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.10, 0.901, 0.001):
        f1 = f1_score(y_val, (proba_val >= t).astype(int), pos_label=POS_LABEL, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def bootstrap_ci(y_true, y_pred, n=N_BOOTSTRAP, seed=SEED):
    rng = np.random.RandomState(seed)
    m = len(y_true)
    f1s = []
    for _ in range(n):
        idx = rng.randint(0, m, size=m)
        yt, yp = y_true[idx], y_pred[idx]
        if len(np.unique(yt)) < 2:
            continue
        f1s.append(f1_score(yt, yp, pos_label=POS_LABEL, zero_division=0))
    f1s = np.array(f1s)
    return float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5)), float(f1s.std())


def main():
    df = preprocessing.clean(preprocessing.load_raw())
    X_train_full, X_test, y_train_full, y_test = preprocessing.get_train_test_split(df)
    X_train_full, X_test = X_train_full[config.ALL_FEATURES], X_test[config.ALL_FEATURES]
    X_trainfit, X_val, y_trainfit, y_val = train_test_split(
        X_train_full, y_train_full, test_size=VAL_FRAC, random_state=SEED, stratify=y_train_full)
    y_test_arr = y_test.reset_index(drop=True).to_numpy()

    print("Fitting standalone PSO-XGBoost (leak-free)...")
    xgb = XGBClassifier(**FIXED_XGB_PARAMS)
    xgb.fit(X_trainfit, y_trainfit)
    proba_val_x = xgb.predict_proba(X_val)[:, POS_LABEL]
    t_xgb = tune_threshold(proba_val_x, y_val)
    proba_test_x = xgb.predict_proba(X_test)[:, POS_LABEL]
    pred_xgb = (proba_test_x >= t_xgb).astype(int)

    print("Fitting stacking ensemble (leak-free)...")
    stack = build_stack()
    stack.fit(X_trainfit, y_trainfit)
    proba_val_s = stack.predict_proba(X_val)[:, POS_LABEL]
    t_stack = tune_threshold(proba_val_s, y_val)
    proba_test_s = stack.predict_proba(X_test)[:, POS_LABEL]
    pred_stack = (proba_test_s >= t_stack).astype(int)
        # Export paired predictions for statistical validation
    def hash_domain(url):
        try:
            value = str(url).strip()
            if not value or value.lower() == "nan":
                return ""
            if "://" not in value:
                value = "//" + value
            domain = urlsplit(value).hostname
            if not domain:
                return ""
            return hashlib.sha256(domain.lower().encode()).hexdigest()
        except Exception:
            return ""


     # Export paired predictions for statistical validation
    paired_df = pd.DataFrame({
        "id": X_test.index.to_numpy(),
        "y_true": y_test_arr,
        "AEPDS_stack_prob": proba_test_s,
        "PSO_XGB_prob": proba_test_x
    })

    paired_path = os.path.join(config.MODELS_DIR, "paired_test_predictions.csv")
    paired_df.to_csv(paired_path, index=False)

    print(f"Paired predictions saved -> {paired_path}")
    print(f"Exported test samples: {len(paired_df)}")

    def metrics(y_pred):
        return {
            "threshold": round(float(t_xgb if y_pred is pred_xgb else t_stack), 3),
            "accuracy": round(float(accuracy_score(y_test_arr, y_pred)) * 100, 2),
            "precision": round(float(precision_score(y_test_arr, y_pred, pos_label=POS_LABEL)) * 100, 2),
            "recall": round(float(recall_score(y_test_arr, y_pred, pos_label=POS_LABEL)) * 100, 2),
            "f1": round(float(f1_score(y_test_arr, y_pred, pos_label=POS_LABEL)) * 100, 2),
        }

    xgb_metrics = metrics(pred_xgb)
    stack_metrics = metrics(pred_stack)

    print("Bootstrapping F1 CIs (1000 resamples each)...")
    xgb_lo, xgb_hi, xgb_std = bootstrap_ci(y_test_arr, pred_xgb)
    stack_lo, stack_hi, stack_std = bootstrap_ci(y_test_arr, pred_stack)

    # McNemar test: AEPDS-correct/PSO-wrong (b) vs PSO-correct/AEPDS-wrong (c)
    xgb_correct = (pred_xgb == y_test_arr)
    stack_correct = (pred_stack == y_test_arr)
    b = int(np.sum(stack_correct & ~xgb_correct))   # AEPDS right, XGB wrong
    c = int(np.sum(~stack_correct & xgb_correct))   # XGB right, AEPDS wrong
    table = [[0, b], [c, 0]]
    result = mcnemar(table, exact=True)

    print("\n===== RESULTS =====")
    print("PSO-XGBoost (leak-free):", xgb_metrics, f"F1 95% CI=[{xgb_lo*100:.2f}%, {xgb_hi*100:.2f}%]")
    print("AEPDS Stacking (leak-free):", stack_metrics, f"F1 95% CI=[{stack_lo*100:.2f}%, {stack_hi*100:.2f}%]")
    print(f"McNemar: AEPDS-correct/XGB-wrong={b}, XGB-correct/AEPDS-wrong={c}, "
          f"statistic={result.statistic:.4f}, p={result.pvalue:.4f}, "
          f"significant={'Yes' if result.pvalue < 0.05 else 'No'}")

    output = {
        "pso_xgboost_leakfree": {**xgb_metrics, "f1_ci_95": [round(xgb_lo*100,2), round(xgb_hi*100,2)],
                                  "f1_std": round(xgb_std*100, 2)},
        "aepds_stacking_leakfree": {**stack_metrics, "f1_ci_95": [round(stack_lo*100,2), round(stack_hi*100,2)],
                                     "f1_std": round(stack_std*100, 2)},
        "mcnemar_test": {"b_aepds_correct_xgb_wrong": b, "c_xgb_correct_aepds_wrong": c,
                          "statistic": round(float(result.statistic), 4),
                          "p_value": round(float(result.pvalue), 4),
                          "significant_at_0.05": bool(result.pvalue < 0.05)},
    }
    with open(OUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()