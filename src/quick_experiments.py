"""
AMMDS - Quick experiments (runs in minutes, not hours).

Tests four upgrade candidates against your current best model using FAST
methods (RandomizedSearchCV, not a full 30x100 PSO search), so you get a
quick read on what's actually worth investing more time in:

  1. Threshold tuning on the current XGBoost model (free, instant)
  2. Feature-selection trim, reusing the ALREADY-tuned XGBoost
     hyperparameters (no new PSO search -- just refit on fewer features)
  3. LightGBM -- a different gradient-boosting framework, quick search
  4. A small MLP neural network, quick search

    python -m src.quick_experiments

Anything that looks meaningfully better here is worth then tuning properly
(a full PSO search, or folding it into train_stacking.py as a 5th base
learner). This script is a fast filter, not a final answer -- treat its
numbers as "is this worth pursuing further", not as your reported result.
"""

import joblib
import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config, preprocessing
from .feature_selection import select_top_features


def threshold_tuning(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, proba)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-9)
    best_idx = np.argmax(f1s)
    default_f1 = f1_score(y_test, (proba >= 0.5).astype(int))
    print(f"  default threshold (0.5):  F1={default_f1:.4f}")
    print(f"  best threshold ({thresholds[best_idx]:.3f}):    F1={f1s[best_idx]:.4f}")
    return float(thresholds[best_idx]), float(f1s[best_idx])


def feature_trim_test(X_train, y_train, X_test, y_test, best_params, top_ns=(40, 50, 60, 70)):
    print("\n[quick] testing feature-selection trims (reusing existing tuned hyperparameters)...")
    _, ranking = select_top_features(X_train, y_train, top_n=max(top_ns))
    results = []
    for n in top_ns:
        feats = ranking["feature"].head(n).tolist()
        model = XGBClassifier(**best_params, eval_metric="logloss",
                               random_state=config.RANDOM_STATE, n_jobs=-1)
        model.fit(X_train[feats], y_train)
        pred = model.predict(X_test[feats])
        f1 = f1_score(y_test, pred)
        print(f"  top-{n} features: F1={f1:.4f}")
        results.append((n, f1))
    return results


def lightgbm_quick_test(X_train, y_train, X_test, y_test):
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        print("\n[quick] lightgbm not installed -- run: pip install lightgbm")
        return None
    print("\n[quick] quick RandomizedSearchCV for LightGBM (not a full PSO search)...")
    param_dist = {
        "num_leaves": [15, 31, 63, 127],
        "max_depth": [-1, 5, 8, 12],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15],
        "n_estimators": [200, 400, 600, 800],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.5, 0.7, 1.0],
        "min_child_samples": [5, 10, 20, 40],
    }
    base = LGBMClassifier(random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1)
    search = RandomizedSearchCV(base, param_dist, n_iter=20, scoring="f1", cv=5,
                                 random_state=config.RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    pred = search.best_estimator_.predict(X_test)
    f1 = f1_score(y_test, pred)
    print(f"  best CV F1={search.best_score_:.4f}   test F1={f1:.4f}")
    print(f"  best params: {search.best_params_}")
    return search.best_estimator_, f1


def mlp_quick_test(X_train, y_train, X_test, y_test):
    print("\n[quick] quick RandomizedSearchCV for a small neural network (MLP)...")
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(max_iter=500, random_state=config.RANDOM_STATE, early_stopping=True)),
    ])
    param_dist = {
        "mlp__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64), (128, 64, 32)],
        "mlp__alpha": [0.0001, 0.001, 0.01, 0.05],
        "mlp__learning_rate_init": [0.0005, 0.001, 0.003, 0.01],
    }
    search = RandomizedSearchCV(pipe, param_dist, n_iter=12, scoring="f1", cv=5,
                                 random_state=config.RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    pred = search.best_estimator_.predict(X_test)
    f1 = f1_score(y_test, pred)
    print(f"  best CV F1={search.best_score_:.4f}   test F1={f1:.4f}")
    print(f"  best params: {search.best_params_}")
    return search.best_estimator_, f1


def run():
    saved = joblib.load(config.MODEL_PATH)
    best_params = saved["best_params"]

    df = preprocessing.clean(preprocessing.load_raw())
    X_train, X_test, y_train, y_test = preprocessing.get_train_test_split(
        df, feature_columns=config.ALL_FEATURES)

    print("=" * 70)
    print("1. THRESHOLD TUNING (on current best single XGBoost model)")
    print("=" * 70)
    model = XGBClassifier(**best_params, eval_metric="logloss",
                           random_state=config.RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    threshold_tuning(model, X_test, y_test)

    print("\n" + "=" * 70)
    print("2. FEATURE SELECTION TRIM TEST")
    print("=" * 70)
    feature_trim_test(X_train, y_train, X_test, y_test, best_params)

    print("\n" + "=" * 70)
    print("3. LIGHTGBM (different gradient-boosting framework)")
    print("=" * 70)
    lightgbm_quick_test(X_train, y_train, X_test, y_test)

    print("\n" + "=" * 70)
    print("4. SIMPLE NEURAL NETWORK (MLP)")
    print("=" * 70)
    mlp_quick_test(X_train, y_train, X_test, y_test)

    print("\n" + "=" * 70)
    print("Compare all of the above against your current best: "
          "stacking ensemble, F1=96.48")
    print("=" * 70)


if __name__ == "__main__":
    run()
