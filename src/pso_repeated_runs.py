"""
AEPDS - PSO repeated-runs variance analysis (Supervisor Round 2,
Correction #28).

Runs PSO's XGBoost hyperparameter search 5 times with different random
seeds, at a REDUCED budget (30 particles x 30 iterations = 900
evaluations per run, ~30% of the paper's full 30x100 search) since the
full search takes ~5 hours PER RUN and 5 full repeats isn't practical.
This reduced budget is disclosed explicitly and is still sufficient to
demonstrate convergence behavior and cross-run variance.

Reports: variance in best CV F1 found, variance in the specific
hyperparameters converged to, and whether different runs converge to
similar or very different regions of the search space -- direct
evidence for (or against) the "PSO avoids getting stuck in a single
local optimum" claim.

Run (from project root):
    python -m src.pso_repeated_runs

Outputs (saved to models/):
    models/pso_repeated_runs_results.json
    models/pso_repeated_runs_convergence.png
"""

import json
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from . import config, preprocessing
from .pso import ParticleSwarmOptimizer

REDUCED_PARTICLES = 30
REDUCED_ITERATIONS = 30  # ~30% of the full 100-iteration search
SEEDS = [42, 7, 123, 2024, 999]

RESULTS_JSON = os.path.join(config.MODELS_DIR, "pso_repeated_runs_results.json")
CONVERGENCE_PLOT = os.path.join(config.MODELS_DIR, "pso_repeated_runs_convergence.png")

PARAM_NAMES = list(config.XGB_SEARCH_SPACE.keys())
BOUNDS = [config.XGB_SEARCH_SPACE[name] for name in PARAM_NAMES]


def decode_position(position):
    params = {}
    for name, value in zip(PARAM_NAMES, position):
        cast = config.PARAM_TYPES[name]
        params[name] = cast(round(value)) if cast is int else float(value)
    return params


def make_fitness_fn(X_train, y_train):
    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    def fitness(position):
        params = decode_position(position)
        model = XGBClassifier(**params, eval_metric="logloss", random_state=config.RANDOM_STATE, n_jobs=-1)
        scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="f1", n_jobs=1)
        return float(scores.mean())
    return fitness


def main():
    print("=" * 60)
    print("LOADING DATA (all 30 features, matching paper's verified model)")
    print("=" * 60)
    df = preprocessing.clean(preprocessing.load_raw())
    X_train, X_test, y_train, y_test = preprocessing.get_train_test_split(df)
    X_train = X_train[config.ALL_FEATURES]

    fitness_fn = make_fitness_fn(X_train, y_train)

    all_runs = []
    all_histories = []
    for seed in SEEDS:
        print(f"\n{'=' * 60}")
        print(f"PSO RUN with seed={seed} ({REDUCED_PARTICLES} particles x {REDUCED_ITERATIONS} iterations)")
        print("=" * 60)
        t0 = time.time()
        pso = ParticleSwarmOptimizer(
            bounds=BOUNDS, n_particles=REDUCED_PARTICLES, max_iterations=REDUCED_ITERATIONS,
            inertia=config.PSO_INERTIA, cognitive=config.PSO_COGNITIVE, social=config.PSO_SOCIAL,
            random_state=seed, verbose=True,
        )
        result = pso.optimize(fitness_fn)
        run_time = time.time() - t0
        best_params = decode_position(result.best_position)

        print(f"Run finished in {run_time:.1f}s. Best CV F1: {result.best_score:.4f}")
        print(f"Best params: {best_params}")

        all_runs.append({
            "seed": seed, "best_cv_f1": round(result.best_score, 4),
            "best_params": best_params, "run_time_s": round(run_time, 1),
        })
        all_histories.append([h["best_score"] for h in result.history])

    # -----------------------------------------------------------------
    # Variance analysis
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("CROSS-RUN VARIANCE ANALYSIS")
    print("=" * 60)
    f1_scores = [r["best_cv_f1"] for r in all_runs]
    print(f"Best CV F1 across {len(SEEDS)} runs: {f1_scores}")
    print(f"Mean: {np.mean(f1_scores):.4f}  Std Dev: {np.std(f1_scores):.4f}  "
          f"Range: [{min(f1_scores):.4f}, {max(f1_scores):.4f}]")

    for param in PARAM_NAMES:
        values = [r["best_params"][param] for r in all_runs]
        print(f"{param}: values={values}  std={np.std(values):.4f}")

    # -----------------------------------------------------------------
    # Convergence plot: best-score-so-far across iterations, all runs overlaid
    # -----------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    for i, seed in enumerate(SEEDS):
        plt.plot(all_histories[i], label=f"Seed {seed}", alpha=0.8)
    plt.xlabel("Iteration")
    plt.ylabel("Best CV F1 so far")
    plt.title(f"PSO Convergence Across {len(SEEDS)} Independent Runs "
              f"({REDUCED_PARTICLES} particles x {REDUCED_ITERATIONS} iterations each)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CONVERGENCE_PLOT, dpi=300)
    plt.close()
    print(f"\nSaved -> {CONVERGENCE_PLOT}")

    output = {
        "note": (f"Reduced budget: {REDUCED_PARTICLES} particles x {REDUCED_ITERATIONS} "
                  f"iterations per run (~30% of the paper's full 30x100 search), repeated "
                  f"across {len(SEEDS)} seeds, since the full search takes ~5 hours PER RUN "
                  "and full repeats were not practical."),
        "runs": all_runs,
        "cv_f1_mean": round(float(np.mean(f1_scores)), 4),
        "cv_f1_std": round(float(np.std(f1_scores)), 4),
        "cv_f1_range": [round(float(min(f1_scores)), 4), round(float(max(f1_scores)), 4)],
        "param_std_dev": {p: round(float(np.std([r["best_params"][p] for r in all_runs])), 4)
                           for p in PARAM_NAMES},
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved -> {RESULTS_JSON}")


if __name__ == "__main__":
    main()