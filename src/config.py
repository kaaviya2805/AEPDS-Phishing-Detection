"""
AEPDS - Central configuration.

Holds file paths, the dataset's feature schema, and the PSO / XGBoost
search-space settings used by training. Keeping these in one place means
train.py, feature_selection.py, explain.py and the Flask API all agree on
feature order and naming -- this matters a lot because XGBoost predicts
on raw feature *order*, not names.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT_DIR, "data", "phishing_data.csv")
MENDELEY_DATA_PATH = os.path.join(ROOT_DIR, "data", "mendeley_phishing.csv")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "aepds_model.joblib")
SELECTED_FEATURES_PATH = os.path.join(MODELS_DIR, "selected_features.json")
METRICS_PATH = os.path.join(MODELS_DIR, "evaluation_report.json")
PSO_HISTORY_PATH = os.path.join(MODELS_DIR, "pso_history.json")
SHAP_SUMMARY_PATH = os.path.join(MODELS_DIR, "shap_summary.png")

# ---------------------------------------------------------------------------
# Feature schema (the 30 engineered features in the UCI Phishing dataset)
# ---------------------------------------------------------------------------
ALL_FEATURES = [
    "having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
    "double_slash_redirecting", "Prefix_Suffix", "having_Sub_Domain", "SSLfinal_State",
    "Domain_registeration_length", "Favicon", "port", "HTTPS_token", "Request_URL",
    "URL_of_Anchor", "Links_in_tags", "SFH", "Submitting_to_email", "Abnormal_URL",
    "Redirect", "on_mouseover", "RightClick", "popUpWidnow", "Iframe", "age_of_domain",
    "DNSRecord", "web_traffic", "Page_Rank", "Google_Index", "Links_pointing_to_page",
    "Statistical_report",
]

TARGET_COLUMN = "Result"

# IMPORTANT - verified label semantics (see README "Label semantics" section):
#   Result == -1  ->  phishing
#   Result ==  1  ->  legitimate
# We re-map this to the conventional ML convention {1 = phishing, 0 = legitimate}
# everywhere past preprocessing.py, so every downstream module just sees 0/1
# with 1 = phishing.
RAW_PHISHING_VALUE = -1
RAW_LEGITIMATE_VALUE = 1

# Human-readable explanation snippets for explain.py. Two dicts -- one for
# when a feature's raw value is in its "suspicious" state, one for when
# it's in its "safe" state -- because the same feature column (e.g.
# SSLfinal_State) can be the top reason for either a phishing OR a
# legitimate verdict, and needs different wording each way. explain.py's
# _phrase() picks the right dict based on each prediction's SHAP direction.
SUSPICIOUS_DESCRIPTIONS = {
    "having_IP_Address": "URL uses a raw IP address instead of a domain name",
    "URL_Length": "Unusually long URL, often used to hide the real destination",
    "Shortining_Service": "URL was created with a link-shortening service",
    "having_At_Symbol": "URL contains an '@' symbol (can hide the real domain)",
    "double_slash_redirecting": "URL path contains '//' that silently redirects elsewhere",
    "Prefix_Suffix": "Domain name contains a suspicious '-' prefix/suffix",
    "having_Sub_Domain": "URL has an unusually deep or suspicious sub-domain structure",
    "SSLfinal_State": "HTTPS/SSL certificate is missing, self-signed, or untrusted",
    "Domain_registeration_length": "Domain was registered very recently / for a very short period",
    "Favicon": "Site's favicon is loaded from a different domain than the page itself",
    "port": "Site uses a non-standard network port",
    "HTTPS_token": "The word 'https' is stuffed into the domain text itself (fake trust signal)",
    "Request_URL": "Most images/scripts on the page are loaded from other domains",
    "URL_of_Anchor": "Most links on the page point to a different domain than the page itself",
    "Links_in_tags": "Meta/script/link tags mostly reference external domains",
    "SFH": "Login form submits data to a blank page or a different domain",
    "Submitting_to_email": "Page submits form data directly to an email address",
    "Abnormal_URL": "URL does not match the domain's registered WHOIS information",
    "Redirect": "Page goes through an unusually high number of redirects",
    "on_mouseover": "Page changes the status bar text on mouse-over to fake a link target",
    "RightClick": "Right-click is disabled on the page (common phishing trick)",
    "popUpWidnow": "Page uses pop-up windows with text input fields",
    "Iframe": "Page uses an invisible iframe overlay",
    "age_of_domain": "Domain is very new (younger than 6 months)",
    "DNSRecord": "No valid DNS record could be found for the domain",
    "web_traffic": "Site has little to no recorded web-traffic ranking",
    "Page_Rank": "Site has a very low page-rank / authority score",
    "Google_Index": "Site is not indexed by Google",
    "Links_pointing_to_page": "Very few external sites link to this page",
    "Statistical_report": "Domain/IP appears on known phishing statistical report hostlists",
}

SAFE_DESCRIPTIONS = {
    "having_IP_Address": "URL uses a proper domain name, not a raw IP",
    "URL_Length": "URL is a normal, short length",
    "Shortining_Service": "URL is not from a link-shortening service",
    "having_At_Symbol": "URL has no '@' symbol hiding the real domain",
    "double_slash_redirecting": "URL doesn't silently redirect via '//'",
    "Prefix_Suffix": "Domain name has no suspicious '-' prefix/suffix",
    "having_Sub_Domain": "URL has a normal, shallow sub-domain structure",
    "SSLfinal_State": "Has a valid, trusted HTTPS/SSL certificate",
    "Domain_registeration_length": "Domain is registered for a long period",
    "Favicon": "Site's favicon is loaded from its own domain",
    "port": "Site uses a standard network port",
    "HTTPS_token": "Domain name doesn't fake trust by stuffing in the word 'https'",
    "Request_URL": "Most images/scripts are loaded from the site's own domain",
    "URL_of_Anchor": "Most links on the page point back to the same domain",
    "Links_in_tags": "Meta/script/link tags mostly reference the site's own domain",
    "SFH": "Login form submits data back to the same domain",
    "Submitting_to_email": "Page does not submit form data directly to an email address",
    "Abnormal_URL": "URL matches the domain's registered WHOIS information",
    "Redirect": "Page goes through a normal, low number of redirects",
    "on_mouseover": "Page doesn't fake the status bar on mouse-over",
    "RightClick": "Right-click works normally on the page",
    "popUpWidnow": "Page doesn't use suspicious pop-ups with input fields",
    "Iframe": "Page doesn't use invisible iframe overlays",
    "age_of_domain": "Domain has existed for a while (6+ months)",
    "DNSRecord": "Domain has a valid DNS record",
    "web_traffic": "Site has a healthy recorded web-traffic ranking",
    "Page_Rank": "Site has a reasonable page-rank / authority score",
    "Google_Index": "Site is indexed by Google",
    "Links_pointing_to_page": "A healthy number of external sites link to this page",
    "Statistical_report": "Domain/IP is not on known phishing statistical report hostlists",
}

# ---------------------------------------------------------------------------
# Train / split settings
# ---------------------------------------------------------------------------
TEST_SIZE = 0.20
RANDOM_STATE = 42
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# Feature selection (SHAP + LIME ranking -> keep top N)
# ---------------------------------------------------------------------------
TOP_N_FEATURES = 20  # of the 30 available, matches the spec's "trim noisy features" idea

# ---------------------------------------------------------------------------
# PSO settings (matches the project's experiment-setup slide)
# ---------------------------------------------------------------------------
PSO_PARTICLES = 30
PSO_MAX_ITERATIONS = 100
PSO_INERTIA = 0.7
PSO_COGNITIVE = 1.5
PSO_SOCIAL = 1.5

# "Quick" mode for fast local smoke-testing in VS Code before committing to
# the full 30x100 run (which can take a long time on a CPU-only laptop).
PSO_QUICK_PARTICLES = 8
PSO_QUICK_MAX_ITERATIONS = 6

# Search space for XGBoost hyperparameters PSO optimizes over.
# Each entry: (low, high). Integer params are rounded inside pso.py's
# decode step (see train.py: PARAM_TYPES).
XGB_SEARCH_SPACE = {
    "learning_rate": (0.01, 0.3),
    "max_depth": (3, 10),
    "n_estimators": (50, 400),
    "subsample": (0.5, 1.0),
    "colsample_bytree": (0.5, 1.0),
    "min_child_weight": (1, 10),
    "gamma": (0.0, 5.0),
}

PARAM_TYPES = {
    "learning_rate": float,
    "max_depth": int,
    "n_estimators": int,
    "subsample": float,
    "colsample_bytree": float,
    "min_child_weight": int,
    "gamma": float,
}
