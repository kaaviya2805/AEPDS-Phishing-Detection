"""
AMMDS - Explainability layer.

Two things:
  1. global_summary()   -> SHAP summary plot across the whole test set
                            (models/shap_summary.png)
  2. explain_prediction()-> for ONE input row, returns the top-5 features
                            driving that specific prediction, in plain
                            English. This is what the Flask API and the
                            browser extension surface to the end user.
"""

import joblib
import numpy as np
import pandas as pd

from . import config


def _load():
    saved = joblib.load(config.MODEL_PATH)
    return saved["model"], saved["selected_features"]


def global_summary(X_test: pd.DataFrame, save_path: str = config.SHAP_SUMMARY_PATH):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    model, selected_features = _load()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test[selected_features])
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap.summary_plot(shap_values, X_test[selected_features], show=False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[explain] SHAP summary plot saved -> {save_path}")


def _phrase(feature: str, value, shap_value: float) -> str:
    # Clean, human-readable formatting without machine learning jargon
    if shap_value > 0:
        base = config.SUSPICIOUS_DESCRIPTIONS.get(feature, feature)
        return f"🚩 Warning: {base}."
    else:
        base = config.SAFE_DESCRIPTIONS.get(feature, feature)
        return f"✅ Safe: {base}."


def explain_prediction(feature_row: dict, top_k: int = 5) -> dict:
    """
    feature_row: dict of {feature_name: value} for ONE site, covering at
                 least the model's selected_features.
    Returns: {label, confidence, reasons: [str, ...]}
    """
    import shap

    model, selected_features = _load()
    x = pd.DataFrame([{f: feature_row.get(f, 0) for f in selected_features}])

    proba = model.predict_proba(x)[0]
    pred = int(np.argmax(proba))
    confidence = float(proba[pred])

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_row = shap_values[0]

    order = np.argsort(-np.abs(shap_row))[:top_k]
    reasons = [
        _phrase(selected_features[i], x.iloc[0, i], shap_row[i])
        for i in order
    ]

    return {
        "label": "phishing" if pred == 1 else "legitimate",
        "confidence": round(confidence, 4),
        "reasons": reasons,
    }


if __name__ == "__main__":
    from . import preprocessing
    df = preprocessing.clean(preprocessing.load_raw())
    _, X_test, _, _ = preprocessing.get_train_test_split(df)
    global_summary(X_test)

    sample = X_test.iloc[0].to_dict()
    print(explain_prediction(sample))