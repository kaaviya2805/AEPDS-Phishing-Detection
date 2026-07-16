"""
AMMDS - Feature Selection (the "SLA-FS" step).

Trains a quick baseline XGBoost model on ALL available features, then
ranks features by combining:
  1. mean |SHAP value|            (global, game-theoretic attribution)
  2. mean |LIME weight|           (averaged over a sample of local explanations)
into one combined importance score, and keeps the top N.

If `shap` / `lime` aren't installed (e.g. you're poking around before
running `pip install -r requirements.txt`), this falls back to the
XGBoost model's built-in gain-based importance so the pipeline still runs
end-to-end -- but install shap+lime for the real SLA-FS ranking described
in the project spec.
"""

import json
import warnings

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from . import config

LIME_SAMPLE_SIZE = 150  # number of training rows to average LIME weights over


def _shap_importance(model, X: pd.DataFrame) -> np.ndarray:
    import shap
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    # Binary classifier: shap_values may be a list [class0, class1] or a single array
    # depending on shap version; normalize to a single (n_samples, n_features) array.
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    return np.abs(shap_values).mean(axis=0)


def _lime_importance(model, X: pd.DataFrame, sample_size: int = LIME_SAMPLE_SIZE) -> np.ndarray:
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        training_data=X.values,
        feature_names=list(X.columns),
        class_names=["legitimate", "phishing"],
        discretize_continuous=False,
        mode="classification",
    )

    n = min(sample_size, len(X))
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = rng.choice(len(X), size=n, replace=False)

    weight_sums = np.zeros(X.shape[1])
    for i in idx:
        exp = explainer.explain_instance(
            X.values[i], model.predict_proba, num_features=X.shape[1]
        )
        local_weights = dict(exp.as_map()[1])  # {feature_index: weight} for class "phishing"
        for fidx, w in local_weights.items():
            weight_sums[fidx] += abs(w)
    return weight_sums / n


def rank_features(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Returns a DataFrame ranked by combined SHAP+LIME importance (descending)."""
    baseline = XGBClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.1,
        eval_metric="logloss", random_state=config.RANDOM_STATE,
    )
    baseline.fit(X, y)

    try:
        shap_imp = _shap_importance(baseline, X)
        lime_imp = _lime_importance(baseline, X)
        # Each importance vector is scaled to [0, 1] before combining so neither
        # method dominates just because of its raw numeric scale.
        shap_norm = shap_imp / (shap_imp.max() or 1)
        lime_norm = lime_imp / (lime_imp.max() or 1)
        combined = 0.5 * shap_norm + 0.5 * lime_norm
        method = "shap+lime"
    except ImportError as e:
        warnings.warn(
            f"shap/lime not available ({e}); falling back to XGBoost gain "
            f"importance. Run `pip install -r requirements.txt` for the real "
            f"SLA-FS ranking."
        )
        combined = baseline.feature_importances_
        method = "xgboost_gain_fallback"

    ranking = pd.DataFrame({
        "feature": X.columns,
        "importance": combined,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    ranking["method"] = method
    return ranking


def select_top_features(X: pd.DataFrame, y: pd.Series, top_n: int = config.TOP_N_FEATURES):
    ranking = rank_features(X, y)
    selected = ranking["feature"].head(top_n).tolist()
    print(f"[feature_selection] kept top {top_n}/{len(ranking)} features "
          f"(method={ranking['method'].iloc[0]})")
    print(ranking.head(top_n).to_string(index=False))
    return selected, ranking


def save_selected_features(selected, ranking, path=config.SELECTED_FEATURES_PATH):
    payload = {
        "selected_features": selected,
        "ranking": ranking.to_dict(orient="records"),
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[feature_selection] saved -> {path}")


if __name__ == "__main__":
    from . import preprocessing
    df = preprocessing.clean(preprocessing.load_raw())
    X = df[config.ALL_FEATURES]
    y = df["label"]
    selected, ranking = select_top_features(X, y)
    save_selected_features(selected, ranking)
