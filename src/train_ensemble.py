"""
AMMDS - Ensemble training (XGBoost + RandomForest, soft voting).

Builds on the already PSO-tuned XGBoost model (loaded from models/ammds_model.joblib)
and blends it with a separately-tuned RandomForest by averaging predicted
probabilities. The blend weight is chosen using OUT-OF-FOLD cross-validation
on the training set only, so the test set stays untouched until evaluate.py
actually scores it.

Run this AFTER src/train.py has already produced models/ammds_model.joblib:

    python -m src.train_ensemble

Then evaluate it:

    python -m src.evaluate --ensemble

Note on explainability: src/explain.py's SHAP TreeExplainer works on the
single XGBoost model, not on this ensemble wrapper. The ensemble is meant
to push your benchmark numbers; for the live API / browser extension's
explanations, the single PSO-XGBoost model is still what's used (it's
already a strong, fully-explainable model on its own).
"""

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from . import config, preprocessing

ENSEMBLE_MODEL_PATH = config.MODEL_PATH.replace("ammds_model.joblib", "ammds_ensemble_model.joblib")


def tune_random_forest(X_train, y_train, cv_folds: int = config.CV_FOLDS) -> RandomForestClassifier:
    param_dist = {
        "n_estimators": [200, 300, 400, 600],
        "max_depth": [None, 10, 15, 20, 30],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
    }
    rf = RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=-1)
    search = RandomizedSearchCV(
        rf, param_dist, n_iter=12, scoring="f1", cv=cv_folds,
        random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"[ensemble] best RF params: {search.best_params_}  (CV F1={search.best_score_:.4f})")
    return search.best_estimator_


def find_best_blend_weight(xgb_model, rf_model, X_train, y_train, cv_folds: int = config.CV_FOLDS) -> float:
    """Out-of-fold soft-voting weight search; never touches the held-out test set."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.RANDOM_STATE)

    xgb_oof = cross_val_predict(xgb_model, X_train, y_train, cv=skf, method="predict_proba")[:, 1]
    rf_oof = cross_val_predict(rf_model, X_train, y_train, cv=skf, method="predict_proba")[:, 1]

    best_alpha, best_f1 = 0.5, -1.0
    for alpha in np.arange(0.0, 1.01, 0.05):
        blended = alpha * xgb_oof + (1 - alpha) * rf_oof
        preds = (blended >= 0.5).astype(int)
        f1 = f1_score(y_train, preds)
        if f1 > best_f1:
            best_f1, best_alpha = f1, alpha

    print(f"[ensemble] best blend weight alpha(xgb)={best_alpha:.2f}  out-of-fold F1={best_f1:.4f}")
    return best_alpha


class SoftVotingEnsemble:
    """Minimal wrapper: weighted average of two already-fitted models' predict_proba.
    alpha is the weight given to the XGBoost model; RandomForest gets (1 - alpha)."""

    def __init__(self, xgb_model, rf_model, alpha: float = 0.5):
        self.xgb_model = xgb_model
        self.rf_model = rf_model
        self.alpha = alpha

    def predict_proba(self, X):
        p_xgb = self.xgb_model.predict_proba(X)[:, 1]
        p_rf = self.rf_model.predict_proba(X)[:, 1]
        blended = self.alpha * p_xgb + (1 - self.alpha) * p_rf
        return np.column_stack([1 - blended, blended])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train_ensemble():
    saved = joblib.load(config.MODEL_PATH)
    selected_features = saved["selected_features"]
    best_params = saved["best_params"]

    df = preprocessing.clean(preprocessing.load_raw())
    X_train, X_test, y_train, y_test = preprocessing.get_train_test_split(df)
    X_train = X_train[selected_features]
    X_test = X_test[selected_features]

    print("[ensemble] re-fitting the PSO-tuned XGBoost on the training set...")
    xgb_model = XGBClassifier(**best_params, eval_metric="logloss",
                               random_state=config.RANDOM_STATE, n_jobs=-1)
    xgb_model.fit(X_train, y_train)

    print("[ensemble] tuning RandomForest...")
    rf_model = tune_random_forest(X_train, y_train)

    print("[ensemble] searching blend weight (out-of-fold, train-only)...")
    alpha = find_best_blend_weight(xgb_model, rf_model, X_train, y_train)

    ensemble = SoftVotingEnsemble(xgb_model, rf_model, alpha=alpha)

    joblib.dump({
        "model": ensemble,
        "selected_features": selected_features,
        "alpha": alpha,
        "xgb_params": best_params,
        "rf_params": rf_model.get_params(),
    }, ENSEMBLE_MODEL_PATH)
    print(f"[ensemble] saved -> {ENSEMBLE_MODEL_PATH}")

    return ensemble, X_test, y_test


if __name__ == "__main__":
    # Re-import by absolute package path before calling train_ensemble(). If this
    # file is executed directly (`python -m src.train_ensemble`), Python tags
    # SoftVotingEnsemble's module as "__main__", which breaks joblib.load() later
    # from a different entrypoint (e.g. `python -m src.evaluate --ensemble`),
    # since "__main__" means something different in that process. Re-importing
    # by dotted path here ensures the class is always pickled as "src.train_ensemble".
    from src.train_ensemble import train_ensemble as _train_ensemble
    _train_ensemble()
