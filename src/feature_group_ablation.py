"""
AEPDS - Feature-group ablation (Supervisor Round 4, #11).

Groups the 30 features into the paper's own 4 documented categories
(URL-based, domain-based, HTML/JS-based, external-service-based),
retrains the stacking ensemble with each group individually REMOVED,
and measures the F1 impact -- showing which feature category the model
actually depends on, complementing the SHAP-based per-feature ranking.

Run (from project root):
    python -m src.feature_group_ablation

Outputs (saved to models/):
    models/feature_group_ablation_results.json
"""
import json
import os

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

from . import config, preprocessing

SEED = config.RANDOM_STATE
POS_LABEL = 1
FIXED_XGB_PARAMS = dict(learning_rate=0.084, max_depth=10, n_estimators=329,
                         eval_metric="logloss", random_state=SEED, n_jobs=-1)
OUT_JSON = os.path.join(config.MODELS_DIR, "feature_group_ablation_results.json")

# Grouping matching the paper's Section III description of the 30 features.
FEATURE_GROUPS = {
    "URL-based": [
        "having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
        "double_slash_redirecting", "Prefix_Suffix", "having_Sub_Domain", "port",
        "HTTPS_token",
    ],
    "Domain-based": [
        "SSLfinal_State", "Domain_registeration_length", "age_of_domain",
        "DNSRecord", "Abnormal_URL",
    ],
    "HTML/JS-based": [
        "Favicon", "Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH",
        "Submitting_to_email", "Redirect", "on_mouseover", "RightClick",
        "popUpWidnow", "Iframe",
    ],
    "External-service-based": [
        "web_traffic", "Page_Rank", "Google_Index", "Links_pointing_to_page",
        "Statistical_report",
    ],
}


def build_stack():
    xgb = XGBClassifier(**FIXED_XGB_PARAMS)
    rf = RandomForestClassifier(random_state=SEED, n_jobs=-1)
    et = ExtraTreesClassifier(random_state=SEED, n_jobs=-1)
    meta = LogisticRegression(max_iter=1000, random_state=SEED)
    return StackingClassifier(estimators=[("xgb", xgb), ("rf", rf), ("et", et)],
                               final_estimator=meta, cv=5, stack_method="predict_proba", n_jobs=-1)


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_test, y_pred, pos_label=POS_LABEL)) * 100, 2),
        "recall": round(float(recall_score(y_test, y_pred, pos_label=POS_LABEL)) * 100, 2),
        "f1": round(float(f1_score(y_test, y_pred, pos_label=POS_LABEL)) * 100, 2),
    }


def main():
    df = preprocessing.clean(preprocessing.load_raw())
    X_train, X_test, y_train, y_test = preprocessing.get_train_test_split(df)

    all_grouped = sum(FEATURE_GROUPS.values(), [])
    missing = set(config.ALL_FEATURES) - set(all_grouped)
    if missing:
        print(f"WARNING: {len(missing)} features not assigned to any group: {missing}")

    results = {}

    print("Baseline: ALL 30 features")
    model = build_stack()
    model.fit(X_train[config.ALL_FEATURES], y_train)
    results["all_30_features_baseline"] = {
        "n_features": len(config.ALL_FEATURES),
        **evaluate(model, X_test[config.ALL_FEATURES], y_test),
    }
    print(results["all_30_features_baseline"])

    for group_name, group_feats in FEATURE_GROUPS.items():
        remaining = [f for f in config.ALL_FEATURES if f not in group_feats]
        print(f"\nRemoving group '{group_name}' ({len(group_feats)} features) "
              f"-> {len(remaining)} features remain")
        model = build_stack()
        model.fit(X_train[remaining], y_train)
        metrics = evaluate(model, X_test[remaining], y_test)
        f1_drop = results["all_30_features_baseline"]["f1"] - metrics["f1"]
        results[f"without_{group_name.replace('/', '_').replace(' ', '_')}"] = {
            "n_features_remaining": len(remaining), "removed_group": group_name,
            "removed_features": group_feats, **metrics,
            "f1_drop_from_baseline_pp": round(f1_drop, 2),
        }
        print(f"  {metrics}  (F1 drop: {f1_drop:+.2f} pp)")

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()