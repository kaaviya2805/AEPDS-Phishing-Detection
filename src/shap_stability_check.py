"""
AEPDS - SHAP global ranking stability check (Supervisor Round 2,
Correction #22).

Repeats the model-agnostic global SHAP importance computation
(shap_global_importance.py, Correction 5) on 3 DIFFERENT random samples
of n=200 test instances (different seeds, disjoint where possible), then
computes Spearman rank correlation between each pair of runs for the
top-10 features -- empirical justification that n=200 gives a stable
ranking, not a lucky one-off.

Run (from project root):
    python -m src.shap_stability_check

Outputs (saved to models/):
    models/shap_stability_results.csv
    models/shap_stability_summary.json
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from . import config, preprocessing

VERIFIED_MODEL_PATH = os.path.join(config.MODELS_DIR, "stacking_model_verified.joblib")
RESULTS_CSV = os.path.join(config.MODELS_DIR, "shap_stability_results.csv")
SUMMARY_JSON = os.path.join(config.MODELS_DIR, "shap_stability_summary.json")

SAMPLE_SIZE = 200
BACKGROUND_SIZE = 50
POS_LABEL = 1
SEEDS = [42, 123, 777]  # 3 different random samples


def phishing_proba_fn(model):
    def f(X):
        X_df = pd.DataFrame(X, columns=config.ALL_FEATURES)
        return model.predict_proba(X_df)[:, POS_LABEL]
    return f


def compute_ranking(model, X_test, seed):
    rng = np.random.RandomState(seed)
    background_idx = rng.choice(len(X_test), size=min(BACKGROUND_SIZE, len(X_test)), replace=False)
    background = X_test.iloc[background_idx]
    remaining_idx = [i for i in range(len(X_test)) if i not in set(background_idx)]
    explain_idx = rng.choice(remaining_idx, size=min(SAMPLE_SIZE, len(remaining_idx)), replace=False)
    X_explain = X_test.iloc[explain_idx]

    f = phishing_proba_fn(model)
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.Explainer(f, masker, feature_names=config.ALL_FEATURES)
    shap_values = explainer(X_explain)

    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    ranking = pd.DataFrame({"feature": config.ALL_FEATURES, "mean_abs_shap": mean_abs_shap}) \
        .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    ranking["rank"] = ranking.index + 1
    return ranking


def main():
    print("=" * 60)
    print("LOADING MODEL + TEST SET")
    print("=" * 60)
    model = joblib.load(VERIFIED_MODEL_PATH)
    df = preprocessing.clean(preprocessing.load_raw())
    _, X_test, _, _ = preprocessing.get_train_test_split(df)
    X_test = X_test[config.ALL_FEATURES]

    rankings = {}
    for seed in SEEDS:
        print(f"\n{'=' * 60}")
        print(f"COMPUTING SHAP RANKING (seed={seed})")
        print("=" * 60)
        ranking = compute_ranking(model, X_test, seed)
        rankings[seed] = ranking
        print(ranking.head(10)[["rank", "feature", "mean_abs_shap"]].to_string(index=False))

    # -----------------------------------------------------------------
    # Build a combined table: feature -> rank in each run
    # -----------------------------------------------------------------
    combined = rankings[SEEDS[0]][["feature"]].copy()
    for seed in SEEDS:
        rank_map = dict(zip(rankings[seed]["feature"], rankings[seed]["rank"]))
        combined[f"rank_seed_{seed}"] = combined["feature"].map(rank_map)
    combined.to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved -> {RESULTS_CSV}")

    # -----------------------------------------------------------------
    # Spearman correlation between each PAIR of runs (all 30 features),
    # and top-10 overlap
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STABILITY METRICS")
    print("=" * 60)
    pairwise_correlations = {}
    top10_overlaps = {}
    for i in range(len(SEEDS)):
        for j in range(i + 1, len(SEEDS)):
            s1, s2 = SEEDS[i], SEEDS[j]
            rho, pval = spearmanr(combined[f"rank_seed_{s1}"], combined[f"rank_seed_{s2}"])
            pairwise_correlations[f"{s1}_vs_{s2}"] = {"spearman_rho": round(float(rho), 4),
                                                        "p_value": round(float(pval), 6)}
            print(f"Seed {s1} vs Seed {s2}: Spearman rho = {rho:.4f} (p={pval:.2e})")

            top10_s1 = set(rankings[s1].head(10)["feature"])
            top10_s2 = set(rankings[s2].head(10)["feature"])
            overlap = len(top10_s1 & top10_s2)
            top10_overlaps[f"{s1}_vs_{s2}"] = overlap
            print(f"  Top-10 feature overlap: {overlap}/10")

    mean_rho = np.mean([v["spearman_rho"] for v in pairwise_correlations.values()])
    mean_top10_overlap = np.mean(list(top10_overlaps.values()))
    print(f"\nMean pairwise Spearman rho: {mean_rho:.4f}")
    print(f"Mean top-10 overlap: {mean_top10_overlap:.1f}/10")

    summary = {
        "sample_size_per_run": SAMPLE_SIZE,
        "seeds_used": SEEDS,
        "pairwise_spearman_correlations": pairwise_correlations,
        "pairwise_top10_overlaps": top10_overlaps,
        "mean_spearman_rho": round(float(mean_rho), 4),
        "mean_top10_overlap": round(float(mean_top10_overlap), 1),
        "interpretation": ("A high mean Spearman rho (>0.9) and near-complete top-10 overlap "
                            "across independently-sampled runs indicates the n=200 global SHAP "
                            "ranking is stable and not an artifact of a single lucky sample."),
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {SUMMARY_JSON}")


if __name__ == "__main__":
    main()