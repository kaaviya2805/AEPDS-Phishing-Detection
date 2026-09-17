"""
AEPDS - Optuna (TPE/Bayesian) hyperparameter search comparison (Correction 7).

Replicates PSO's exact search space and fitness function:
    - search space: config.XGB_SEARCH_SPACE (7 XGBoost hyperparameters)
    - fitness: mean F1 over StratifiedKFold(config.CV_FOLDS, shuffle=True,
      random_state=config.RANDOM_STATE) cross-validation on the training set
    - fixed XGBoost settings: eval_metric="logloss", random_state=config.RANDOM_STATE

Deliberately uses a REDUCED trial budget (120 trials) vs PSO's ~3,030 total
evaluations (30 particles x 101 iterations including init), as agreed --
this is disclosed explicitly in the output and should be disclosed in the
paper too. Optuna's TPE sampler is more sample-efficient per-trial than
PSO, so a smaller budget is a standard, defensible comparison, not a
shortcut.

Uses ALL 30 features (config.ALL_FEATURES), matching what
train_stacking_verified.py and stacking_model_verified.joblib actually
use -- NOT the top-20 SHAP/LIME subset PSO's own search used by default
in train.py. This is a deliberate choice to stay consistent with the
verified/corrected pipeline (Corrections 3-6), and is disclosed here.

Run (from project root):
    python -m src.optuna_comparison --trials 120

Outputs (saved to models/):
    models/optuna_comparison_results.json
    models/optuna_optimization_history.png
    models/pso_vs_optuna_comparison.csv
"""

import argparse
import json
import os
import time

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from .. import config, preprocessing

optuna.logging.set_verbosity(optuna.logging.WARNING)  # keep console readable

RESULTS_JSON = os.path.join(config.MODELS_DIR, "optuna_comparison_results.json")
HISTORY_PLOT = os.path.join(config.MODELS_DIR, "optuna_optimization_history.png")
COMPARISON_CSV = os.path.join(config.MODELS_DIR, "pso_vs_optuna_comparison.csv")

# From your paper Section IV.C / IV.D (PSO-XGBoost individual model results)
PSO_REPORTED = {
    "learning_rate": 0.084,
    "max_depth": 10,
    "n_estimators": 329,
    "best_cv_f1": None,  # not explicitly in the paper as a CV score; left None
    "test_accuracy": 95.47,
    "test_precision": 96.77,
    "test_recall": 94.37,
    "test_f1": 95.59,
    "search_time_hours": 5,
    "total_evaluations": 30 * 101,  # 30 particles x (1 init + 100 iterations)
}


def objective(trial, X_train, y_train, skf):
    space = config.XGB_SEARCH_SPACE
    params = {
        "learning_rate": trial.suggest_float("learning_rate", *space["learning_rate"]),
        "max_depth": trial.suggest_int("max_depth", *[int(round(v)) for v in space["max_depth"]]),
        "n_estimators": trial.suggest_int("n_estimators", *[int(round(v)) for v in space["n_estimators"]]),
        "subsample": trial.suggest_float("subsample", *space["subsample"]),
        "colsample_bytree": trial.suggest_float("colsample_bytree", *space["colsample_bytree"]),
        "min_child_weight": trial.suggest_int("min_child_weight", *[int(round(v)) for v in space["min_child_weight"]]),
        "gamma": trial.suggest_float("gamma", *space["gamma"]),
    }
    model = XGBClassifier(
        **params, eval_metric="logloss", random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="f1", n_jobs=1)
    return float(scores.mean())


def main(n_trials: int):
    print("=" * 60)
    print("LOADING DATA (same pipeline as train_stacking_verified.py)")
    print("=" * 60)
    df = preprocessing.clean(preprocessing.load_raw())
    X_train, X_test, y_train, y_test = preprocessing.get_train_test_split(df)
    X_train = X_train[config.ALL_FEATURES]
    X_test = X_test[config.ALL_FEATURES]
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  (all 30 features)")

    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    print("\n" + "=" * 60)
    print(f"RUNNING OPTUNA TPE SEARCH ({n_trials} trials)")
    print("=" * 60)
    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    t0 = time.time()
    study.optimize(lambda trial: objective(trial, X_train, y_train, skf), n_trials=n_trials)
    search_time_s = time.time() - t0

    print(f"\nOptuna finished in {search_time_s:.1f}s ({search_time_s/60:.1f} min)")
    print(f"Best CV F1: {study.best_value:.4f}")
    print(f"Best hyperparameters: {json.dumps(study.best_params, indent=2)}")

    # -----------------------------------------------------------------
    # Train final XGBoost with Optuna's best hyperparameters, evaluate
    # on the SAME held-out test set used throughout Corrections 3-6.
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TRAINING FINAL XGBOOST WITH OPTUNA'S BEST HYPERPARAMETERS")
    print("=" * 60)
    final_model = XGBClassifier(
        **study.best_params, eval_metric="logloss", random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    final_model.fit(X_train, y_train)
    y_pred = final_model.predict(X_test)

    optuna_test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_test, y_pred)) * 100, 2),
        "recall": round(float(recall_score(y_test, y_pred)) * 100, 2),
        "f1": round(float(f1_score(y_test, y_pred)) * 100, 2),
    }
    print(f"Optuna-XGBoost test-set metrics: {json.dumps(optuna_test_metrics, indent=2)}")

    # -----------------------------------------------------------------
    # Optimization history plot
    # -----------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trial_values = [t.value for t in study.trials]
    running_best = np.maximum.accumulate(trial_values)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(trial_values) + 1), trial_values, "o", alpha=0.3,
              markersize=3, label="Trial CV F1")
    plt.plot(range(1, len(running_best) + 1), running_best, color="darkorange",
              lw=2, label="Best-so-far CV F1")
    if PSO_REPORTED.get("test_f1"):
        # Reference line: PSO's own final CV/test F1 isn't logged in the
        # paper as a CV score, so we mark its TEST F1 for visual reference.
        plt.axhline(y=PSO_REPORTED["test_f1"] / 100, color="gray", lw=1,
                     linestyle="--", label=f"PSO-XGBoost test F1 ({PSO_REPORTED['test_f1']}%, reference only)")
    plt.xlabel("Trial number")
    plt.ylabel("5-fold CV Mean F1")
    plt.title(f"Optuna (TPE) Optimization History - {n_trials} trials")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(HISTORY_PLOT, dpi=300)
    plt.close()
    print(f"\nSaved optimization history plot -> {HISTORY_PLOT}")

    # -----------------------------------------------------------------
    # Save comparison table
    # -----------------------------------------------------------------
    comparison_rows = [
        {
            "optimizer": "PSO (paper, Section IV.C/D)",
            "total_evaluations": PSO_REPORTED["total_evaluations"],
            "search_time": f"~{PSO_REPORTED['search_time_hours']} hours",
            "best_learning_rate": PSO_REPORTED["learning_rate"],
            "best_max_depth": PSO_REPORTED["max_depth"],
            "best_n_estimators": PSO_REPORTED["n_estimators"],
            "test_accuracy": PSO_REPORTED["test_accuracy"],
            "test_precision": PSO_REPORTED["test_precision"],
            "test_recall": PSO_REPORTED["test_recall"],
            "test_f1": PSO_REPORTED["test_f1"],
        },
        {
            "optimizer": f"Optuna TPE ({n_trials} trials)",
            "total_evaluations": n_trials,
            "search_time": f"{search_time_s/60:.1f} min",
            "best_learning_rate": round(study.best_params["learning_rate"], 4),
            "best_max_depth": study.best_params["max_depth"],
            "best_n_estimators": study.best_params["n_estimators"],
            "test_accuracy": optuna_test_metrics["accuracy"],
            "test_precision": optuna_test_metrics["precision"],
            "test_recall": optuna_test_metrics["recall"],
            "test_f1": optuna_test_metrics["f1"],
        },
    ]
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(COMPARISON_CSV, index=False)
    print(f"\nSaved comparison table -> {COMPARISON_CSV}")
    print("\n" + comparison_df.to_string(index=False))

    # -----------------------------------------------------------------
    # Full results JSON
    # -----------------------------------------------------------------
    output = {
        "feature_set_used": "all 30 features (config.ALL_FEATURES) -- "
                             "NOTE: differs from PSO's default top-20 SHAP/LIME "
                             "subset in train.py, chosen to match the deployed "
                             "verified pipeline instead (see Correction 7 notes)",
        "n_trials": n_trials,
        "search_time_seconds": round(search_time_s, 1),
        "best_cv_f1": round(study.best_value, 4),
        "best_hyperparameters": study.best_params,
        "test_set_metrics": optuna_test_metrics,
        "pso_reported_for_comparison": PSO_REPORTED,
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved full results -> {RESULTS_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=120,
                         help="number of Optuna trials (reduced budget vs PSO's ~3030 evaluations)")
    args = parser.parse_args()
    main(n_trials=args.trials)