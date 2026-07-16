"""
AMMDS - Flask API.

Serves the trained PSO-XGBoost model so the browser extension (or anything
else) can ask "is this URL phishing?" in real time.

Run:
    python -m api.app
Then:
    POST http://localhost:5000/predict   {"url": "https://example.com"}
    GET  http://localhost:5000/health
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, jsonify, request
from flask_cors import CORS

from src import explain
from src.feature_extractor import extract_features

app = Flask(__name__)
CORS(app)  # the browser extension calls this from a different origin


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    url = payload.get("url", "").strip()
    if not url:
        return jsonify({"error": "missing 'url' in request body"}), 400

    try:
        features = extract_features(url)
        result = explain.explain_prediction(features)
        result["url"] = url
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
