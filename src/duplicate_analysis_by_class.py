"""
AEPDS - Duplicate analysis breakdown by class (Supervisor Round 3, Comment #12).

Answers: are duplicates concentrated in one class? Are there duplicate URLs
(same URL) vs duplicate feature vectors (different URLs, identical 30
features)? Are there any conflicting-label duplicates (identical features,
different labels)?

Run (from project root):
    python -m src.duplicate_analysis_by_class
"""
import pandas as pd
from . import config, preprocessing

raw = preprocessing.load_raw()
print(f"Total raw rows: {len(raw)}")

feature_cols = config.ALL_FEATURES
label_col = config.TARGET_COLUMN

# 1. Duplicates by class (exact feature+label duplicates, current methodology)
dedup_cols = feature_cols + [label_col]
dup_mask = raw.duplicated(subset=dedup_cols, keep=False)
dup_rows = raw[dup_mask]
print(f"\nTotal rows involved in exact feature+label duplication: {len(dup_rows)}")
print("Breakdown by class (raw Result value):")
print(dup_rows[label_col].value_counts())

# 2. Duplicate GROUPS (how many distinct patterns repeat, and how often)
group_sizes = raw.groupby(dedup_cols).size()
repeated_groups = group_sizes[group_sizes > 1]
print(f"\nNumber of distinct feature+label patterns that repeat: {len(repeated_groups)}")
print(f"Largest duplicate group size: {repeated_groups.max()}")
print(f"Mean duplicate group size: {repeated_groups.mean():.2f}")

# 3. Conflicting-label duplicates: identical FEATURES but DIFFERENT labels
feature_only_groups = raw.groupby(feature_cols)[label_col].nunique()
conflicting = feature_only_groups[feature_only_groups > 1]
print(f"\nFeature vectors with CONFLICTING labels (same 30 features, different Result): {len(conflicting)}")
if len(conflicting) > 0:
    print("These rows have identical features but inconsistent labels -- "
          "worth disclosing as a data-quality caveat regardless of count.")

# 4. Was this dataset row-level (no URL column) -- clarify hash methodology
print(f"\nColumns available for dedup: {list(raw.columns)}")
print("Note: this UCI dataset provides only the 30 engineered features + Result "
      "-- no raw URL column is present, so 'duplicate' here necessarily means "
      "'identical feature vector', not 'identical URL string'. Near-duplicate "
      "(similar-but-not-identical feature vectors) analysis is a separate, "
      "harder question not addressed by exact-match hashing.")