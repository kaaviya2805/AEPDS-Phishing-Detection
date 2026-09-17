"""
AEPDS - Training pipeline.

    python -m src.train                 # full PSO search (30 particles x 100 iters)
    python -m src.train --quick         # fast smoke-test (8 particles x 6 iters)
    python -m src.train --no-select     # skip SHAP/LIME feature selection, use all 30 features

What it does, in order:
  1. load + clean the dataset, fix label semantics, 80/20 stratified split
  2. (optional) SHAP+LIME feature ranking -> keep top N features
  3. PSO search over XGBoost hyperparameters, fitness = mean 5-fold CV F1
     on the training set only (test set stays untouched until evaluate.py)
  4. train the final XGBoost model on the full training set with the best
     hyperparameters PSO found
  5. save model + metadata to models/
"""

import argparse
import json
import time

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from . import config, preprocessing
from .feature_selection import select_top_features, save_selected_features
from .pso import ParticleSwarmOptimizer

PARAM_NAMES = list(config.XGB_SEARCH_SPACE.keys())
BOUNDS = [config.XGB_SEARCH_SPACE[name] for name in PARAM_NAMES]


def decode_position(position: np.ndarray) -> dict:
    """Turn a raw PSO position vector into a valid XGBoost kwargs dict."""
    params = {}
    for name, value in zip(PARAM_NAMES, position):
        cast = config.PARAM_TYPES[name]
        params[name] = cast(round(value)) if cast is int else float(value)
    return params


def make_fitness_fn(X_train, y_train, cv_folds: int):
    """Returns a function: position -> mean CV F1, for PSO to maximize."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.RANDOM_STATE)

    def fitness(position: np.ndarray) -> float:
        params = decode_position(position)
        model = XGBClassifier(
            **params,
            eval_metric="logloss",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
        scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="f1", n_jobs=1)
        return float(scores.mean())

    return fitness


def train(quick: bool = False, select_features: bool = True, top_n: int = config.TOP_N_FEATURES,
          group_split: bool = False):
    t0 = time.time()

    # 1. data
    if group_split:
        X_train, X_test, y_train, y_test = preprocessing.load_and_split_group_aware()
    else:
        df = preprocessing.clean(preprocessing.load_raw())
        X_train, X_test, y_train, y_test = preprocessing.get_train_test_split(df)

    # 2. feature selection
    if select_features:
        selected, ranking = select_top_features(X_train, y_train, top_n=top_n)
        save_selected_features(selected, ranking)
        X_train_fs = X_train[selected]
        X_test_fs = X_test[selected]
    else:
        selected = config.ALL_FEATURES
        X_train_fs, X_test_fs = X_train, X_test

    # 3. PSO search
    n_particles = config.PSO_QUICK_PARTICLES if quick else config.PSO_PARTICLES
    max_iter = config.PSO_QUICK_MAX_ITERATIONS if quick else config.PSO_MAX_ITERATIONS
    print(f"\n[train] PSO search: {n_particles} particles x {max_iter} iterations "
          f"over {len(selected)} features {'(quick mode)' if quick else ''}")

    fitness_fn = make_fitness_fn(X_train_fs, y_train, cv_folds=config.CV_FOLDS)
    pso = ParticleSwarmOptimizer(
        bounds=BOUNDS,
        n_particles=n_particles,
        max_iterations=max_iter,
        inertia=config.PSO_INERTIA,
        cognitive=config.PSO_COGNITIVE,
        social=config.PSO_SOCIAL,
        random_state=config.RANDOM_STATE,
    )
    result = pso.optimize(fitness_fn)
    best_params = decode_position(result.best_position)
    print(f"\n[train] PSO finished. best CV F1={result.best_score:.4f}")
    print(f"[train] best hyperparameters: {json.dumps(best_params, indent=2)}")

    with open(config.PSO_HISTORY_PATH, "w") as f:
        json.dump({"best_params": best_params, "best_cv_f1": result.best_score,
                   "history": result.history}, f, indent=2)

    # 4. final model on full training set
    final_model = XGBClassifier(
        **best_params, eval_metric="logloss", random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    final_model.fit(X_train_fs, y_train)

    # 5. save
    joblib.dump({
        "model": final_model,
        "selected_features": selected,
        "best_params": best_params,
        "best_cv_f1": result.best_score,
    }, config.MODEL_PATH)
    print(f"\n[train] model saved -> {config.MODEL_PATH}")
    print(f"[train] total time: {time.time() - t0:.1f}s")

    return final_model, selected, X_test_fs, y_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AMMDS PSO-XGBoost model")
    parser.add_argument("--quick", action="store_true",
                         help="fast smoke-test PSO settings instead of the full 30x100 search")
    parser.add_argument("--no-select", dest="select_features", action="store_false",
                         help="skip SHAP/LIME feature selection, train on all 30 features")
    parser.add_argument("--top-n", type=int, default=config.TOP_N_FEATURES)
    parser.add_argument("--group-split", action="store_true",
                         help="keep all 11055 rows (no dedup) but split by duplicate-pattern "
                              "group so there's no leakage -- tests whether dedup throws away "
                              "useful frequency signal")
    args = parser.parse_args()

    train(quick=args.quick, select_features=args.select_features, top_n=args.top_n,
          group_split=args.group_split)
