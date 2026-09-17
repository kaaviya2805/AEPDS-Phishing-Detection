"""
AEPDS - Full re-implementation of all six literature baselines (baseline
honesty fix).

Table VIII claims these six baselines. This script actually implements
each one, replacing the earlier script that implemented "XGBoost + Bat
Algorithm" using Bayesian optimization (skopt.BayesSearchCV) instead of
a real Bat Algorithm -- a mislabeling this script corrects with a real,
from-scratch Bat Algorithm implementation, in the same spirit as your
existing pso.py.

All six baselines:
  1. XGBoost + Bat Algorithm (real Bat Algorithm, from scratch)
  2. SHAP Feature Selection Framework (RF on top-15 SHAP features)
  3. CNN + SVM + GWO (CNN feature extractor -> SVM, GWO-tuned)
  4. Hybrid Voting Ensemble (correlation feature selection + K-Means
     cluster feature + DT/RF/SVM/XGBoost soft voting)
  5. PSO + Random Forest (reuses pso.py's ParticleSwarmOptimizer)
  6. Hybrid Feature-Based SVM (SVM on all 30 features -- original
     paper's separate URL/hyperlink feature subset is not available
     here, disclosed explicitly)

All baselines use the SAME verified label convention (1 = phishing),
SAME train/test split (preprocessing.get_train_test_split, seed=42),
and SAME evaluation (accuracy/precision/recall/F1, pos_label=1) as
AEPDS itself, so Table VIII reflects one consistent protocol.

Metaheuristic search budgets (Bat, GWO, PSO here) are reduced relative
to AEPDS's own PSO search (15 agents x 20 iterations = 300 evaluations
each, vs. PSO-XGBoost's 3,030), since these are baseline comparisons,
not the paper's primary contribution -- disclosed in the output JSON.

Run (from project root):
    python -m src.baseline_reimplementations

Outputs (saved to models/):
    models/baseline_reimplementations_results.json
    models/baseline_reimplementations_results.csv
"""

import json
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import List, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

from . import config, preprocessing
from .pso import ParticleSwarmOptimizer

warnings.filterwarnings("ignore")

POS_LABEL = 1
SEED = config.RANDOM_STATE
CV_FOLDS = config.CV_FOLDS

RESULTS_JSON = os.path.join(config.MODELS_DIR, "baseline_reimplementations_results.json")
RESULTS_CSV = os.path.join(config.MODELS_DIR, "baseline_reimplementations_results.csv")

# Reduced metaheuristic budget for baselines (not the primary contribution)
N_AGENTS = 15
N_ITERATIONS = 20


# ===========================================================================
# From-scratch Bat Algorithm (Yang, 2010)
# ===========================================================================
@dataclass
class MetaheuristicResult:
    best_position: np.ndarray
    best_score: float
    history: List[dict] = field(default_factory=list)


class BatAlgorithm:
    def __init__(self, bounds, n_bats=N_AGENTS, max_iterations=N_ITERATIONS,
                 freq_min=0.0, freq_max=2.0, loudness=0.5, pulse_rate=0.5,
                 alpha=0.9, gamma=0.9, random_state=SEED, verbose=True):
        self.bounds = np.array(bounds, dtype=float)
        self.n_bats = n_bats
        self.max_iterations = max_iterations
        self.freq_min = freq_min
        self.freq_max = freq_max
        self.loudness0 = loudness
        self.pulse_rate0 = pulse_rate
        self.alpha = alpha
        self.gamma = gamma
        self.rng = np.random.default_rng(random_state)
        self.verbose = verbose
        self.dim = len(bounds)

    def _clip(self, x):
        return np.clip(x, self.bounds[:, 0], self.bounds[:, 1])

    def optimize(self, fitness_fn: Callable[[np.ndarray], float]) -> MetaheuristicResult:
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        span = hi - lo
        positions = lo + self.rng.random((self.n_bats, self.dim)) * span
        velocities = np.zeros((self.n_bats, self.dim))
        loudness = np.full(self.n_bats, self.loudness0)
        pulse_rate = np.full(self.n_bats, self.pulse_rate0)

        scores = np.array([fitness_fn(p) for p in positions])
        best_idx = int(np.argmax(scores))
        best_pos, best_score = positions[best_idx].copy(), scores[best_idx]

        history = [{"iteration": 0, "best_score": float(best_score)}]
        if self.verbose:
            print(f"[BAT] init best_f1={best_score:.4f}")

        for it in range(1, self.max_iterations + 1):
            for i in range(self.n_bats):
                freq = self.freq_min + (self.freq_max - self.freq_min) * self.rng.random()
                velocities[i] += (positions[i] - best_pos) * freq
                candidate = self._clip(positions[i] + velocities[i])

                if self.rng.random() > pulse_rate[i]:
                    eps = self.rng.uniform(-1, 1, self.dim)
                    candidate = self._clip(best_pos + eps * loudness.mean())

                candidate_score = fitness_fn(candidate)
                if candidate_score >= scores[i] and self.rng.random() < loudness[i]:
                    positions[i] = candidate
                    scores[i] = candidate_score
                    loudness[i] *= self.alpha
                    pulse_rate[i] = self.pulse_rate0 * (1 - np.exp(-self.gamma * it))

                if candidate_score > best_score:
                    best_score = candidate_score
                    best_pos = candidate.copy()

            history.append({"iteration": it, "best_score": float(best_score)})
            if self.verbose and it % max(1, self.max_iterations // 5) == 0:
                print(f"[BAT] iter {it}/{self.max_iterations} best_f1={best_score:.4f}")

        return MetaheuristicResult(best_position=best_pos, best_score=float(best_score), history=history)


# ===========================================================================
# From-scratch Grey Wolf Optimizer (Mirjalili et al., 2014)
# ===========================================================================
class GreyWolfOptimizer:
    def __init__(self, bounds, n_wolves=N_AGENTS, max_iterations=N_ITERATIONS,
                 random_state=SEED, verbose=True):
        self.bounds = np.array(bounds, dtype=float)
        self.n_wolves = n_wolves
        self.max_iterations = max_iterations
        self.rng = np.random.default_rng(random_state)
        self.verbose = verbose
        self.dim = len(bounds)

    def _clip(self, x):
        return np.clip(x, self.bounds[:, 0], self.bounds[:, 1])

    def optimize(self, fitness_fn: Callable[[np.ndarray], float]) -> MetaheuristicResult:
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        span = hi - lo
        positions = lo + self.rng.random((self.n_wolves, self.dim)) * span
        scores = np.array([fitness_fn(p) for p in positions])

        order = np.argsort(-scores)
        alpha_pos, alpha_score = positions[order[0]].copy(), scores[order[0]]
        beta_pos, beta_score = positions[order[1]].copy(), scores[order[1]]
        delta_pos, delta_score = positions[order[2]].copy(), scores[order[2]]

        history = [{"iteration": 0, "best_score": float(alpha_score)}]
        if self.verbose:
            print(f"[GWO] init best_f1={alpha_score:.4f}")

        for it in range(1, self.max_iterations + 1):
            a = 2 - it * (2 / self.max_iterations)
            for i in range(self.n_wolves):
                new_pos = np.zeros(self.dim)
                for d in range(self.dim):
                    r1, r2 = self.rng.random(), self.rng.random()
                    A1, C1 = 2 * a * r1 - a, 2 * r2
                    X1 = alpha_pos[d] - A1 * abs(C1 * alpha_pos[d] - positions[i, d])

                    r1, r2 = self.rng.random(), self.rng.random()
                    A2, C2 = 2 * a * r1 - a, 2 * r2
                    X2 = beta_pos[d] - A2 * abs(C2 * beta_pos[d] - positions[i, d])

                    r1, r2 = self.rng.random(), self.rng.random()
                    A3, C3 = 2 * a * r1 - a, 2 * r2
                    X3 = delta_pos[d] - A3 * abs(C3 * delta_pos[d] - positions[i, d])

                    new_pos[d] = (X1 + X2 + X3) / 3
                positions[i] = self._clip(new_pos)

            scores = np.array([fitness_fn(p) for p in positions])
            combined_pos = np.vstack([positions, [alpha_pos, beta_pos, delta_pos]])
            combined_scores = np.concatenate([scores, [alpha_score, beta_score, delta_score]])
            top3 = np.argsort(-combined_scores)[:3]
            alpha_pos, alpha_score = combined_pos[top3[0]].copy(), combined_scores[top3[0]]
            beta_pos, beta_score = combined_pos[top3[1]].copy(), combined_scores[top3[1]]
            delta_pos, delta_score = combined_pos[top3[2]].copy(), combined_scores[top3[2]]

            history.append({"iteration": it, "best_score": float(alpha_score)})
            if self.verbose and it % max(1, self.max_iterations // 5) == 0:
                print(f"[GWO] iter {it}/{self.max_iterations} best_f1={alpha_score:.4f}")

        return MetaheuristicResult(best_position=alpha_pos, best_score=float(alpha_score), history=history)


# ===========================================================================
# Shared evaluation helper
# ===========================================================================
def evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)) * 100, 2),
        "f1": round(float(f1_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)) * 100, 2),
    }


# ===========================================================================
# Baseline 1: XGBoost + Bat Algorithm
# ===========================================================================
def baseline_1_xgboost_bat(X_train, y_train, X_test, y_test):
    print("\n" + "=" * 60)
    print("BASELINE 1: XGBoost + Bat Algorithm")
    print("=" * 60)
    bounds = [(0.01, 0.3), (3, 10), (50, 400)]  # lr, max_depth, n_estimators
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    def fitness(pos):
        params = dict(learning_rate=float(pos[0]), max_depth=int(round(pos[1])),
                      n_estimators=int(round(pos[2])))
        model = XGBClassifier(**params, eval_metric="logloss", random_state=SEED, n_jobs=-1)
        return float(cross_val_score(model, X_train, y_train, cv=skf, scoring="f1", n_jobs=1).mean())

    t0 = time.time()
    bat = BatAlgorithm(bounds=bounds, verbose=True)
    result = bat.optimize(fitness)
    search_time = time.time() - t0

    best_params = dict(learning_rate=float(result.best_position[0]),
                        max_depth=int(round(result.best_position[1])),
                        n_estimators=int(round(result.best_position[2])))
    model = XGBClassifier(**best_params, eval_metric="logloss", random_state=SEED, n_jobs=-1)
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    print(f"Best params: {best_params}  |  Test metrics: {metrics}")

    return {
        "method": "XGBoost + Bat Algorithm", "year": 2025,
        "search_time_s": round(search_time, 1), "best_cv_f1": round(result.best_score, 4),
        "best_params": best_params, **metrics,
    }


# ===========================================================================
# Baseline 2: SHAP Feature Selection Framework (RF, top-15 SHAP features)
# ===========================================================================
def baseline_2_shap_rf(X_train, y_train, X_test, y_test):
    print("\n" + "=" * 60)
    print("BASELINE 2: SHAP Feature Selection Framework (RF, top-15)")
    print("=" * 60)
    import shap

    rf_base = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    rf_base.fit(X_train, y_train)

    explainer = shap.TreeExplainer(rf_base)
    shap_values = explainer.shap_values(X_train)
    if isinstance(shap_values, list):
        mean_shap = np.abs(shap_values[1]).mean(axis=0)
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        mean_shap = np.abs(shap_values).mean(axis=0)[:, 1]
    else:
        mean_shap = np.abs(shap_values).mean(axis=0)
    mean_shap = np.array(mean_shap).flatten()[:len(X_train.columns)]

    top_features = pd.DataFrame({"feature": X_train.columns, "importance": mean_shap}) \
        .sort_values("importance", ascending=False).head(15)["feature"].tolist()
    print(f"Top 15 SHAP features: {top_features}")

    t0 = time.time()
    rf_final = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    rf_final.fit(X_train[top_features], y_train)
    train_time = time.time() - t0

    metrics = evaluate(rf_final, X_test[top_features], y_test)
    print(f"Test metrics: {metrics}")

    return {
        "method": "SHAP Feature Selection Framework", "year": 2023,
        "train_time_s": round(train_time, 2), "top_features": top_features, **metrics,
    }


# ===========================================================================
# Baseline 3: CNN + SVM + GWO
# ===========================================================================
def baseline_3_cnn_svm_gwo(X_train, y_train, X_test, y_test):
    print("\n" + "=" * 60)
    print("BASELINE 3: CNN + SVM + GWO")
    print("=" * 60)
    import tensorflow as tf
    from tensorflow.keras import layers, models

    tf.random.set_seed(SEED)

    X_train_arr = X_train.to_numpy().astype("float32")[..., np.newaxis]  # (n, 30, 1)
    X_test_arr = X_test.to_numpy().astype("float32")[..., np.newaxis]
    y_train_arr = y_train.to_numpy()

    cnn = models.Sequential([
        layers.Input(shape=(X_train_arr.shape[1], 1)),
        layers.Conv1D(16, kernel_size=3, activation="relu", padding="same"),
        layers.Conv1D(8, kernel_size=3, activation="relu", padding="same"),
        layers.Flatten(),
        layers.Dense(32, activation="relu", name="embedding"),
        layers.Dense(1, activation="sigmoid"),
    ])
    cnn.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    print("Training CNN feature extractor...")
    cnn.fit(X_train_arr, y_train_arr, epochs=20, batch_size=32, verbose=0,
            validation_split=0.1)

    embedding_model = models.Model(inputs=cnn.inputs, outputs=cnn.get_layer("embedding").output)
    X_train_emb = embedding_model.predict(X_train_arr, verbose=0)
    X_test_emb = embedding_model.predict(X_test_arr, verbose=0)

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    def fitness(pos):
        C, gamma = float(pos[0]), float(pos[1])
        model = SVC(C=C, gamma=gamma, kernel="rbf", random_state=SEED)
        return float(cross_val_score(model, X_train_emb, y_train, cv=skf, scoring="f1", n_jobs=1).mean())

    bounds = [(0.1, 100.0), (0.0001, 1.0)]  # C, gamma
    t0 = time.time()
    gwo = GreyWolfOptimizer(bounds=bounds, verbose=True)
    result = gwo.optimize(fitness)
    search_time = time.time() - t0

    best_C, best_gamma = float(result.best_position[0]), float(result.best_position[1])
    svm = SVC(C=best_C, gamma=best_gamma, kernel="rbf", random_state=SEED)
    svm.fit(X_train_emb, y_train)
    metrics = evaluate(svm, X_test_emb, y_test)
    print(f"Best SVM params: C={best_C:.3f}, gamma={best_gamma:.5f}  |  Test metrics: {metrics}")

    return {
        "method": "CNN + SVM + GWO", "year": 2024,
        "search_time_s": round(search_time, 1), "best_cv_f1": round(result.best_score, 4),
        "best_params": {"C": round(best_C, 3), "gamma": round(best_gamma, 5)}, **metrics,
    }


# ===========================================================================
# Baseline 4: Hybrid Voting Ensemble (correlation FS + K-Means + voting)
# ===========================================================================
def baseline_4_hybrid_voting(X_train, y_train, X_test, y_test):
    print("\n" + "=" * 60)
    print("BASELINE 4: Hybrid Voting Ensemble (correlation FS + K-Means + voting)")
    print("=" * 60)

    corr = X_train.apply(lambda col: col.corr(y_train)).abs().sort_values(ascending=False)
    selected_features = corr.head(20).index.tolist()
    print(f"Top 20 correlation-selected features: {selected_features}")

    X_train_sel = X_train[selected_features].copy()
    X_test_sel = X_test[selected_features].copy()

    kmeans = KMeans(n_clusters=2, random_state=SEED, n_init=10)
    kmeans.fit(X_train_sel)
    X_train_sel["kmeans_cluster"] = kmeans.labels_
    X_test_sel["kmeans_cluster"] = kmeans.predict(X_test_sel[selected_features])

    dt = DecisionTreeClassifier(random_state=SEED)
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    svm = SVC(probability=True, random_state=SEED)
    xgb = XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1)

    voting = VotingClassifier(estimators=[("dt", dt), ("rf", rf), ("svm", svm), ("xgb", xgb)],
                               voting="soft", n_jobs=-1)
    t0 = time.time()
    voting.fit(X_train_sel, y_train)
    train_time = time.time() - t0

    metrics = evaluate(voting, X_test_sel, y_test)
    print(f"Test metrics: {metrics}")

    return {
        "method": "Hybrid Voting Ensemble", "year": 2024,
        "train_time_s": round(train_time, 2),
        "selected_features": selected_features, **metrics,
    }


# ===========================================================================
# Baseline 5: PSO + Random Forest (reuses your existing pso.py)
# ===========================================================================
def baseline_5_pso_rf(X_train, y_train, X_test, y_test):
    print("\n" + "=" * 60)
    print("BASELINE 5: PSO + Random Forest")
    print("=" * 60)
    bounds = [(50, 300), (3, 20), (2, 10), (1, 10)]  # n_est, max_depth, min_split, min_leaf
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    def fitness(pos):
        params = dict(n_estimators=int(round(pos[0])), max_depth=int(round(pos[1])),
                      min_samples_split=int(round(pos[2])), min_samples_leaf=int(round(pos[3])))
        model = RandomForestClassifier(**params, random_state=SEED, n_jobs=-1)
        return float(cross_val_score(model, X_train, y_train, cv=skf, scoring="f1", n_jobs=1).mean())

    t0 = time.time()
    pso = ParticleSwarmOptimizer(bounds=bounds, n_particles=N_AGENTS, max_iterations=N_ITERATIONS,
                                  random_state=SEED, verbose=True)
    result = pso.optimize(fitness)
    search_time = time.time() - t0

    best_params = dict(n_estimators=int(round(result.best_position[0])),
                        max_depth=int(round(result.best_position[1])),
                        min_samples_split=int(round(result.best_position[2])),
                        min_samples_leaf=int(round(result.best_position[3])))
    model = RandomForestClassifier(**best_params, random_state=SEED, n_jobs=-1)
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    print(f"Best params: {best_params}  |  Test metrics: {metrics}")

    return {
        "method": "PSO + Random Forest", "year": 2024,
        "search_time_s": round(search_time, 1), "best_cv_f1": round(result.best_score, 4),
        "best_params": best_params, **metrics,
    }


# ===========================================================================
# Baseline 6: Hybrid Feature-Based SVM (all 30 features -- disclosed limitation)
# ===========================================================================
def baseline_6_hybrid_svm(X_train, y_train, X_test, y_test):
    print("\n" + "=" * 60)
    print("BASELINE 6: Hybrid Feature-Based SVM")
    print("NOTE: original paper used a separate URL/hyperlink-specific feature")
    print("subset; that subset is not available here, so all 30 UCI-style")
    print("features are used instead, consistent with every other baseline.")
    print("=" * 60)

    t0 = time.time()
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED)
    svm.fit(X_train, y_train)
    train_time = time.time() - t0

    metrics = evaluate(svm, X_test, y_test)
    print(f"Test metrics: {metrics}")

    return {
        "method": "Hybrid Feature-Based SVM", "year": 2023,
        "train_time_s": round(train_time, 2),
        "limitation": ("Original paper's URL/hyperlink-specific feature subset not "
                        "available; all 30 UCI-style features used instead."),
        **metrics,
    }


# ===========================================================================
# Main
# ===========================================================================
def main():
    print("=" * 60)
    print("LOADING DATA (same split/convention as AEPDS)")
    print("=" * 60)
    df = preprocessing.clean(preprocessing.load_raw())
    X_train, X_test, y_train, y_test = preprocessing.get_train_test_split(df)
    X_train = X_train[config.ALL_FEATURES]
    X_test = X_test[config.ALL_FEATURES]
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    results = []
    results.append(baseline_1_xgboost_bat(X_train, y_train, X_test, y_test))
    results.append(baseline_2_shap_rf(X_train, y_train, X_test, y_test))
    try:
        results.append(baseline_3_cnn_svm_gwo(X_train, y_train, X_test, y_test))
    except ImportError:
        print("\n[WARNING] tensorflow not installed -- skipping Baseline 3 "
              "(CNN+SVM+GWO). Run 'pip install tensorflow' and re-run this "
              "script to include it.")
    results.append(baseline_4_hybrid_voting(X_train, y_train, X_test, y_test))
    results.append(baseline_5_pso_rf(X_train, y_train, X_test, y_test))
    results.append(baseline_6_hybrid_svm(X_train, y_train, X_test, y_test))

    print("\n" + "=" * 60)
    print("FINAL SUMMARY -- ALL BASELINES")
    print("=" * 60)
    summary_rows = [{"Method": r["method"], "Year": r["year"], "Accuracy (%)": r["accuracy"],
                      "Precision (%)": r["precision"], "Recall (%)": r["recall"], "F1 (%)": r["f1"]}
                     for r in results]
    df_summary = pd.DataFrame(summary_rows)
    print(df_summary.to_string(index=False))

    with open(RESULTS_JSON, "w") as f:
        json.dump({
            "note": ("All metaheuristic searches (Bat, GWO, PSO here) used a reduced "
                      f"budget of {N_AGENTS} agents x {N_ITERATIONS} iterations "
                      f"({N_AGENTS * N_ITERATIONS} evaluations each), smaller than "
                      "AEPDS's own PSO search (3,030 evaluations), since these are "
                      "baseline comparisons, not the paper's primary contribution."),
            "results": results,
        }, f, indent=2)
    df_summary.to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved -> {RESULTS_JSON}")
    print(f"Saved -> {RESULTS_CSV}")


if __name__ == "__main__":
    main()