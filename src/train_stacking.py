"""
AEPDS
 - Stacking ensemble (meta-learner over diverse base classifiers).

Goes beyond the simple XGBoost+RandomForest soft-voting blend in
train_ensemble.py. That blend barely helped (alpha=0.95, meaning the
optimizer found RandomForest had almost nothing complementary to add) --
because XGBoost and RandomForest are both tree ensembles on the same
features, so they tend to get the same rows right and wrong.

This instead builds genuine stacked generalization: several STRUCTURALLY
DIFFERENT classifiers each make their own predictions --

    - XGBoost            (gradient-boosted trees, level-wise growth --
                           your PSO-tuned model)
    - LightGBM           (gradient-boosted trees, LEAF-WISE growth -- a
                           quick_experiments.py run showed this performs
                           comparably to XGBoost solo but grows trees
                           differently, which is exactly the kind of
                           "different mistakes" that makes stacking worth
                           doing -- skipped automatically if not installed)
    - RandomForest       (bagged trees, tuned separately)
    - ExtraTrees         (extra-randomized trees -- different bias/variance
                           profile than both of the above)
    - Logistic Regression (a LINEAR model -- the one genuinely different
                           kind of error pattern in this lineup)

-- and a meta-learner (logistic regression) learns how to weigh and
combine their predicted probabilities, trained on OUT-OF-FOLD predictions
(handled internally by sklearn's StackingClassifier via `cv=5`) so the
meta-learner never sees a base learner's prediction on data that base
learner was trained on. No leakage into the meta level.

Run AFTER src/train.py has produced modelsaepds/_model.joblib (we reuse
its PSO-tuned XGBoost hyperparameters as one of the base learners):

    python -m src.train_stacking

Then evaluate it:

    python -m src.evaluate --stacking

Explainability note: same caveat as train_ensemble.py -- SHAP's
TreeExplainer doesn't cleanly explain a multi-model stack. This is for
pushing your benchmark numbers; the live API/extension keep using the
single PSO-XGBoost model so predictions stay explainable.
"""

import joblib
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config, preprocessing
from .train_ensemble import tune_random_forest

STACKING_MODEL_PATH = config.MODEL_PATH.replace("aepds_model.joblib", "aepds_stacking_model.joblib")


def tune_lightgbm(X_train, y_train, cv_folds: int = config.CV_FOLDS):
    """Quick RandomizedSearchCV for a LightGBM base learner. Returns None
    (with a printed notice) if lightgbm isn't installed, so callers can
    skip it gracefully rather than crashing."""
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        print("[stacking] lightgbm not installed -- skipping it as a base learner "
              "(run `pip install lightgbm` to include it). Continuing with 4 base learners.")
        return None

    param_dist = {
        "num_leaves": [15, 31, 63, 127],
        "max_depth": [-1, 5, 8, 12],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15],
        "n_estimators": [200, 400, 600, 800],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.5, 0.7, 1.0],
        "min_child_samples": [5, 10, 20, 40],
    }
    base = LGBMClassifier(random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1)
    search = RandomizedSearchCV(base, param_dist, n_iter=20, scoring="f1", cv=cv_folds,
                                 random_state=config.RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"[stacking] best LightGBM params: {search.best_params_}  (CV F1={search.best_score_:.4f})")
    return search.best_estimator_


def build_base_estimators(xgb_params: dict, rf_model: RandomForestClassifier, lgbm_model=None):
    xgb = XGBClassifier(**xgb_params, eval_metric="logloss",
                         random_state=config.RANDOM_STATE, n_jobs=-1)

    extra_trees = ExtraTreesClassifier(
        n_estimators=400, random_state=config.RANDOM_STATE, n_jobs=-1,
    )

    # Logistic Regression needs scaled inputs to converge well; wrapping it
    # in a Pipeline lets StackingClassifier treat "scale + fit" as one estimator.
    logistic = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, C=1.0, random_state=config.RANDOM_STATE)),
    ])

    estimators = [
        ("xgb", xgb),
        ("rf", rf_model),
        ("extra_trees", extra_trees),
        ("logistic", logistic),
    ]
    if lgbm_model is not None:
        estimators.insert(1, ("lgbm", lgbm_model))
    return estimators


def train_stacking(use_lightgbm: bool = True):
    saved = joblib.load(config.MODEL_PATH)
    selected_features = saved["selected_features"]
    best_params = saved["best_params"]

    df = preprocessing.clean(preprocessing.load_raw())
    X = df[config.ALL_FEATURES]
    y = df["label"]

    print("X shape:", X.shape)
    print("\nClass distribution:")
    print(y.value_counts())
    X_train, X_test, y_train, y_test = preprocessing.get_train_test_split(df)
    X_train = X_train[selected_features]
    X_test = X_test[selected_features]

    lgbm_model = None
    if use_lightgbm:
        print("[stacking] tuning the LightGBM base learner...")
        lgbm_model = tune_lightgbm(X_train, y_train)
    else:
        print("[stacking] skipping LightGBM (--no-lightgbm)")

    estimators = build_base_estimators(best_params, rf_model, lgbm_model)

    print(f"[stacking] fitting StackingClassifier ({len(estimators)} base learners "
          f"+ logistic-regression meta-learner, {config.CV_FOLDS}-fold internal CV)...")
    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
        cv=config.CV_FOLDS,
        stack_method="predict_proba",
        n_jobs=-1,
        passthrough=False,
    )
    stack.fit(X_train, y_train)
    print("[stacking] fit complete.")

    joblib.dump({
        "model": stack,
        "selected_features": selected_features,
        "base_learners": [name for name, _ in estimators],
    }, STACKING_MODEL_PATH)
    print(f"[stacking] saved -> {STACKING_MODEL_PATH}")

    return stack, X_test, y_test


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train the AMMDS stacking ensemble")
    parser.add_argument("--no-lightgbm", action="store_true",
                         help="exclude LightGBM as a base learner -- testing showed it "
                              "slightly HURT this dataset's stacking result (96.48 -> 96.39 F1), "
                              "likely too similar to XGBoost's predictions to add complementary "
                              "signal despite the different tree-growth strategy")
    args = parser.parse_args()
    train_stacking(use_lightgbm=not args.no_lightgbm)
