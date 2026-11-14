
"""
AEPDS - Flask API using verified stacking model with LIME explanations.
"""

import os
import json
import sys
import logging

import joblib
import numpy as np
import pandas as pd

from flask import Flask, jsonify, request
from flask_cors import CORS
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config, preprocessing
from src.feature_extractor import extract_features


# -------------------------------------------------------
# Load verified model and threshold
# -------------------------------------------------------

MODEL_PATH = os.path.join(
    config.MODELS_DIR, "stacking_model_verified.joblib"
)

THRESHOLD_PATH = os.path.join(
    config.MODELS_DIR, "verified_threshold.json"
)

model = joblib.load(MODEL_PATH)

with open(THRESHOLD_PATH, "r") as f:
    threshold_config = json.load(f)

PHISHING_THRESHOLD = float(
    threshold_config["phishing_threshold"]
)

if list(model.classes_) != [0, 1]:
    raise RuntimeError("Unexpected model class mapping.")

if model.n_features_in_ != len(config.ALL_FEATURES):
    raise RuntimeError("Model feature count mismatch.")


# -------------------------------------------------------
# Reconstruct the exact training partition
# -------------------------------------------------------

df = preprocessing.clean(preprocessing.load_raw())

X_train, X_test, y_train, y_test = (
    preprocessing.get_train_test_split(df)
)

X_train_fit, X_val, y_train_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)


# -------------------------------------------------------
# Initialize LIME
# -------------------------------------------------------

lime_explainer = LimeTabularExplainer(
    training_data=X_train_fit.to_numpy(dtype=float),
    feature_names=config.ALL_FEATURES,
    class_names=["Legitimate", "Phishing"],
    mode="classification",
    discretize_continuous=True,
    random_state=42
)


def lime_predict_proba(data):
    """Return probabilities in the verified class order [0, 1]."""

    X = pd.DataFrame(
        data,
        columns=config.ALL_FEATURES
    )

    return model.predict_proba(X)


# -------------------------------------------------------
# Flask application
# -------------------------------------------------------

app = Flask(__name__)
CORS(app)

app.logger.setLevel(logging.INFO)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": "stacking_model_verified",
        "features": len(config.ALL_FEATURES),
        "threshold": PHISHING_THRESHOLD,
        "explanation": "LIME"
    })


@app.route("/predict", methods=["POST"])
def predict():

    payload = request.get_json(silent=True) or {}
    url = payload.get("url", "")

    if not isinstance(url, str) or not url.strip():
        return jsonify({
            "error": "A valid URL is required."
        }), 400

    url = url.strip()

    try:

        # Extract the 30 model features
        features = extract_features(url)

        X = pd.DataFrame(
            [[features.get(name, 0) for name in config.ALL_FEATURES]],
            columns=config.ALL_FEATURES
        )

        # Model prediction
        probabilities = model.predict_proba(X)[0]

        legitimate_probability = float(probabilities[0])
        phishing_probability = float(probabilities[1])

        is_phishing = (
            phishing_probability >= PHISHING_THRESHOLD
        )

        predicted_class = 1 if is_phishing else 0

        label = (
            "phishing" if is_phishing
            else "legitimate"
        )

        confidence = (
            phishing_probability if is_phishing
            else legitimate_probability
        )

        # ------------------------------------------------
        # LIME local explanation
        # ------------------------------------------------

        reasons = []
        explanation_status = "available"

        try:

            explanation = lime_explainer.explain_instance(
                data_row=X.iloc[0].to_numpy(dtype=float),
                predict_fn=lime_predict_proba,
                labels=[predicted_class],
                num_features=5,
                num_samples=1000
            )

            lime_features = explanation.as_list(
                label=predicted_class
            )

            for condition, weight in lime_features:

                direction = (
                    "supports this prediction"
                    if weight > 0
                    else "opposes this prediction"
                )

                reasons.append({
                    "condition": condition,
                    "weight": round(float(weight), 4),
                    "direction": direction
                })

        except Exception:

            app.logger.exception(
                "LIME explanation generation failed"
            )

            explanation_status = "unavailable"

        return jsonify({

            "url": url,

            "label": label,

            "confidence": round(confidence, 4),

            "phishing_probability": round(
                phishing_probability, 4
            ),

            "legitimate_probability": round(
                legitimate_probability, 4
            ),

            "threshold": PHISHING_THRESHOLD,

            "reasons": reasons,

            "explanation_status": explanation_status,

            "explanation_method": "LIME"

        })

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed. Check API logs."
        }), 500


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
