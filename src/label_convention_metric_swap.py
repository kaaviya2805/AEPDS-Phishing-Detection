"""
AEPDS - Corrected label-convention impact experiment (fixes the flawed
"inverted training" version -- this instead shows the effect of
computing metrics against the WRONG positive class using an otherwise
correctly-trained model, which is the actual bug found earlier in
train_stacking_verified.py).

Run (from project root):
    python -m src.label_convention_metric_swap
"""
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
from . import config, preprocessing

SEED = config.RANDOM_STATE
FIXED_XGB_PARAMS = dict(learning_rate=0.084, max_depth=10, n_estimators=329,
                         eval_metric="logloss", random_state=SEED, n_jobs=-1)

df = preprocessing.clean(preprocessing.load_raw())
X_train, X_test, y_train, y_test = preprocessing.get_train_test_split(df)
X_train, X_test = X_train[config.ALL_FEATURES], X_test[config.ALL_FEATURES]

model = XGBClassifier(**FIXED_XGB_PARAMS)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

for pos_label, label_name in [(1, "CORRECT (1=phishing)"), (0, "WRONG (0 assumed = phishing)")]:
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
    print(f"{label_name}: acc={acc*100:.2f}% prec={prec*100:.2f}% rec={rec*100:.2f}% f1={f1*100:.2f}%")