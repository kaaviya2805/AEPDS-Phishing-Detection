"""
AMMDS - PSO-Optimized Heterogeneous Ensemble (with engineered trust features).

This is the proposed "new model" for AMMDS, going beyond train_stacking.py
in two concrete ways:

1. Three engineered features are added, built ONLY from the existing 30
   columns (no new data required):
     trust_score             = sum of "this looks legitimate" signals
     suspicious_score        = sum of "this looks fake" signals
     link_consistency_score  = sum of "do links/content match this page's
                                own domain" signals

2. Instead of a fixed logistic-regression meta-learner deciding how to
   combine the base learners (as in train_stacking.py), PSO -- the same
   optimizer already used to tune XGBoost's hyperparameters -- directly
   searches the BLEND WEIGHTS across four structurally different base
   learners (XGBoost, RandomForest, ExtraTrees, Logistic Regression) to
   maximize F1. This ties the whole pipeline's metaheuristic-optimization
   theme together end-to-end: PSO tunes the model, then PSO tunes how the
   models are combined.

The weight search uses OUT-OF-FOLD base-learner predictions (via
cross_val_predict), so PSO never sees a base learner's prediction on data
that base learner was trained on -- no leakage into the weight search.

Run AFTER src/train.py has produced models/ammds_model.joblib (its tuned
XGBoost hyperparameters are reused as one of the four base learners):

    python -m src.train_pso_stack

Then evaluate it:

    python -m src.evaluate --pso-stack

Explainability note: same caveat as the other ensemble/stacking scripts --
SHAP doesn't cleanly explain a multi-model weighted blend. This model is
for pushing benchmark numbers; the live API/extension keep using the
single PSO-XGBoost model so predictions stay explainable.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config, preprocessing
from .pso import ParticleSwarmOptimizer
from .train_ensemble import tune_random_forest

PSO_STACK_MODEL_PATH = config.MODEL_PATH.replace("ammds_model.joblib", "ammds_pso_stack_model.joblib")

TRUST_COLS = ["SSLfinal_State", "Domain_registeration_length", "age_of_domain", "DNSRecord"]
SUSPICIOUS_COLS = ["having_IP_Address", "Shortining_Service", "having_At_Symbol",
                    "Prefix_Suffix", "Abnormal_URL"]
CONSISTENCY_COLS = ["URL_of_Anchor", "Links_in_tags", "Request_URL", "SFH"]


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Adds trust_score, suspicious_score, link_consistency_score -- built
    purely from columns already in X, so this is safe to call on any
    DataFrame that has the standard 30 AMMDS feature columns."""
    X = X.copy()
    X["trust_score"] = X[[c for c in TRUST_COLS if c in X.columns]].sum(axis=1)
    X["suspicious_score"] = X[[c for c in SUSPICIOUS_COLS if c in X.columns]].sum(axis=1)
    X["link_consistency_score"] = X[[c for c in CONSISTENCY_COLS if c in X.columns]].sum(axis=1)

    return X


class PSOWeightedEnsemble:
    """Weighted average of N fitted models' predict_proba; weights found by PSO."""

    def __init__(self, models: dict, weights):
        self.models = models  # name -> fitted estimator
        names = list(models.keys())
        w = np.clip(np.asarray(weights, dtype=float), 0, None)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(w)) / len(w)
        self.weights = dict(zip(names, w))

    def predict_proba(self, X):
        blended = np.zeros(len(X))
        for name, model in self.models.items():
            blended += self.weights[name] * model.predict_proba(X)[:, 1]
        return np.column_stack([1 - blended, blended])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_base_learners(xgb_params: dict, rf_model: RandomForestClassifier):
    xgb = XGBClassifier(**xgb_params, eval_metric="logloss",
                         random_state=config.RANDOM_STATE, n_jobs=-1)
    extra_trees = ExtraTreesClassifier(n_estimators=400, random_state=config.RANDOM_STATE, n_jobs=-1)
    logistic = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE)),
    ])
    return {"xgb": xgb, "rf": rf_model, "extra_trees": extra_trees, "logistic": logistic}


def train_pso_stack():
    saved = joblib.load(config.MODEL_PATH)
    best_params = saved["best_params"]

    df = preprocessing.clean(preprocessing.load_raw())
    X_train, X_test, y_train, y_test = preprocessing.get_train_test_split(
        df, feature_columns=config.ALL_FEATURES)
    X_train = add_engineered_features(X_train)
    X_test = add_engineered_features(X_test)
    feature_columns = list(X_train.columns)

    print("[pso-stack] tuning the RandomForest base learner...")
    rf_model = tune_random_forest(X_train, y_train)

    base_learners = build_base_learners(best_params, rf_model)
    names = list(base_learners.keys())

    print("[pso-stack] computing out-of-fold probabilities for each base learner...")
    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    oof_probas = {}
    for name, model in base_learners.items():
        oof_probas[name] = cross_val_predict(
            model, X_train, y_train, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
        solo_f1 = f1_score(y_train, (oof_probas[name] >= 0.5).astype(int))
        print(f"  {name}: out-of-fold F1 alone = {solo_f1:.4f}")

    def fitness(raw_weights):
        w = np.clip(raw_weights, 0, None)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(w)) / len(w)
        blended = sum(w[i] * oof_probas[names[i]] for i in range(len(names)))
        preds = (blended >= 0.5).astype(int)
        return f1_score(y_train, preds)

    print("[pso-stack] running PSO to find the optimal blend weights...")
    pso = ParticleSwarmOptimizer(
        bounds=[(0.0, 1.0)] * len(names),
        n_particles=config.PSO_PARTICLES,
        max_iterations=config.PSO_MAX_ITERATIONS,
        inertia=config.PSO_INERTIA, cognitive=config.PSO_COGNITIVE, social=config.PSO_SOCIAL,
        random_state=config.RANDOM_STATE,
    )
    result = pso.optimize(fitness)
    best_weights = np.clip(result.best_position, 0, None)
    best_weights = best_weights / best_weights.sum()
    print(f"\n[pso-stack] best out-of-fold F1={result.best_score:.4f}")
    for name, w in zip(names, best_weights):
        print(f"  weight[{name}] = {w:.3f}")

    print("\n[pso-stack] refitting all base learners on the full training set...")
    for model in base_learners.values():
        model.fit(X_train, y_train)

    ensemble = PSOWeightedEnsemble(base_learners, best_weights)

    joblib.dump({
        "model": ensemble,
        "selected_features": feature_columns,
        "weights": dict(zip(names, best_weights.tolist())),
        "oof_f1": result.best_score,
    }, PSO_STACK_MODEL_PATH)
    print(f"[pso-stack] saved -> {PSO_STACK_MODEL_PATH}")

    return ensemble, X_test, y_test


if __name__ == "__main__":
    # Re-import by absolute package path (same reasoning as train_ensemble.py):
    # running this file directly via `python -m src.train_pso_stack` would
    # otherwise tag PSOWeightedEnsemble's module as "__main__", which breaks
    # joblib.load() later from a different entrypoint like `python -m src.evaluate`.
    from src.train_pso_stack import train_pso_stack as _train_pso_stack
    _train_pso_stack()
