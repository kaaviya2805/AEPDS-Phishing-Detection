"""
AEPDS - Ranked global SHAP feature importance table (Correction 5).

explain.py's shap.TreeExplainer only supports individual tree-based
models, not the StackingClassifier used by stacking_model_verified.joblib.
This script uses shap.Explainer in model-agnostic mode (wrapping
model.predict_proba directly) so it works correctly against the full
stacking ensemble, not just one of its base learners.

Computes global feature importance as the mean absolute SHAP value per
feature across a random sample of the held-out test set, ranks all 30
features, and saves a table (CSV) + bar chart (PNG).

Run (from project root):
    python -m src.shap_global_importance

Outputs (saved to models/):
    models/shap_global_feature_importance.csv
    models/shap_global_feature_importance.png
    models/shap_global_feature_importance.json
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config, preprocessing

VERIFIED_MODEL_PATH = os.path.join(config.MODELS_DIR, "stacking_model_verified.joblib")
CSV_OUT = os.path.join(config.MODELS_DIR, "shap_global_feature_importance.csv")
PLOT_OUT = os.path.join(config.MODELS_DIR, "shap_global_feature_importance.png")
JSON_OUT = os.path.join(config.MODELS_DIR, "shap_global_feature_importance.json")

SAMPLE_SIZE = 200      # how many test rows to explain (speed vs. stability trade-off)
BACKGROUND_SIZE = 50   # background reference set size for the explainer
RANDOM_STATE = config.RANDOM_STATE
POS_LABEL = 1  # phishing (verified convention)


def phishing_proba_fn(model):
    """Wrap predict_proba so the explainer only sees a single output:
    P(phishing). This gives us SHAP values in terms of 'what pushes the
    phishing probability up or down', which is the natural quantity to
    rank features by for this paper."""
    def f(X):
        X_df = pd.DataFrame(X, columns=config.ALL_FEATURES)
        return model.predict_proba(X_df)[:, POS_LABEL]
    return f


def main():
    print("=" * 60)
    print("LOADING MODEL + TEST SET")
    print("=" * 60)
    model = joblib.load(VERIFIED_MODEL_PATH)

    df = preprocessing.clean(preprocessing.load_raw())
    _, X_test, _, y_test = preprocessing.get_train_test_split(df)
    X_test = X_test[config.ALL_FEATURES]  # enforce exact column order model expects

    rng = np.random.RandomState(RANDOM_STATE)

    # Background set: a small random reference sample the explainer uses
    # as a baseline for "what is a typical input".
    background_idx = rng.choice(len(X_test), size=min(BACKGROUND_SIZE, len(X_test)), replace=False)
    background = X_test.iloc[background_idx]

    # Explanation set: a separate random sample to actually compute SHAP
    # values over (kept disjoint from background where possible for a
    # cleaner estimate).
    remaining_idx = [i for i in range(len(X_test)) if i not in set(background_idx)]
    explain_idx = rng.choice(remaining_idx, size=min(SAMPLE_SIZE, len(remaining_idx)), replace=False)
    X_explain = X_test.iloc[explain_idx]

    print(f"Background set size: {len(background)}")
    print(f"Explanation sample size: {len(X_explain)}")

    print("\n" + "=" * 60)
    print("RUNNING MODEL-AGNOSTIC SHAP EXPLAINER (this may take a few minutes)")
    print("=" * 60)
    f = phishing_proba_fn(model)
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.Explainer(f, masker, feature_names=config.ALL_FEATURES)
    shap_values = explainer(X_explain)

    # -----------------------------------------------------------------
    # Aggregate: mean absolute SHAP value per feature = global importance
    # -----------------------------------------------------------------
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    ranking = pd.DataFrame({
        "feature": config.ALL_FEATURES,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    ranking["rank"] = ranking.index + 1
    ranking = ranking[["rank", "feature", "mean_abs_shap"]]

    print("\n" + "=" * 60)
    print("RANKED GLOBAL SHAP FEATURE IMPORTANCE")
    print("=" * 60)
    print(ranking.to_string(index=False))

    ranking.to_csv(CSV_OUT, index=False)
    print(f"\nSaved ranked table -> {CSV_OUT}")

    with open(JSON_OUT, "w") as fjson:
        json.dump({
            "sample_size": len(X_explain),
            "background_size": len(background),
            "ranking": ranking.to_dict(orient="records"),
        }, fjson, indent=2)
    print(f"Saved JSON -> {JSON_OUT}")

    # -----------------------------------------------------------------
    # Bar chart (top 15 for readability)
    # -----------------------------------------------------------------
    top_n = 15
    top_ranking = ranking.head(top_n).iloc[::-1]  # reverse for horizontal bar (largest at top)

    plt.figure(figsize=(8, 6))
    plt.barh(top_ranking["feature"], top_ranking["mean_abs_shap"], color="steelblue")
    plt.xlabel("Mean |SHAP value| (impact on phishing probability)")
    plt.title(f"Global SHAP Feature Importance - Top {top_n} Features\n(AEPDS Stacking Ensemble)")
    plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=300)
    plt.close()
    print(f"Saved bar chart -> {PLOT_OUT}")


if __name__ == "__main__":
    main()