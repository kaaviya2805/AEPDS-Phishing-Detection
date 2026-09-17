"""
AEPDS - Single-URL prediction CLI.

    python -m src.predict https://example.com

Ties together: feature_extractor (live extraction) -> trained model -> explain
(top-5 plain-English reasons). This is the same logic the Flask API exposes.
"""

import argparse
import json

from . import config, explain
from .feature_extractor import extract_features


def predict_url(url: str) -> dict:
    features = extract_features(url)
    result = explain.explain_prediction(features)
    result["url"] = url
    result["features"] = features
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AEPDS single-URL prediction")
    parser.add_argument("url")
    args = parser.parse_args()

    output = predict_url(args.url)
    print(json.dumps(output, indent=2))
