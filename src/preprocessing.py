"""
AEPDS - Preprocessing.

Loads the phishing dataset CSV (87-feature Hannousse & Yahiouche dataset),
fixes label semantics so '1' always means phishing, drops duplicate
FEATURE PATTERNS (ignoring the per-row-unique `url` column), and produces
a stratified 80/20 train/test split.
"""

import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit

from . import config


def load_raw(path: str = config.DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(config.ALL_FEATURES + [config.TARGET_COLUMN]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df


def clean(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Drop exact duplicate rows and remap the label to {0, 1} with 1=phishing."""
    df = df.copy()

    if drop_duplicates:
        before = len(df)
        # Scope duplicate-checking to the feature + label columns only --
        # this dataset includes a `url` column that's unique per row, which
        # would otherwise mask genuine duplicate FEATURE PATTERNS (the
        # actual thing we care about for leakage purposes).
        dedup_cols = [c for c in config.ALL_FEATURES + [config.TARGET_COLUMN] if c in df.columns]
        df = df.drop_duplicates(subset=dedup_cols).reset_index(drop=True)
        removed = before - len(df)
        if removed:
            print(f"[preprocessing] removed {removed} duplicate-pattern rows "
                  f"({before} -> {len(df)})")

    # Verified mapping (see README): raw Result == -1 -> phishing, 1 -> legitimate.
    df["label"] = (df[config.TARGET_COLUMN] == config.RAW_PHISHING_VALUE).astype(int)
    return df


def get_train_test_split(df: pd.DataFrame, feature_columns=None):
    """Stratified 80/20 split. Returns X_train, X_test, y_train, y_test (DataFrames/Series)."""
    feature_columns = feature_columns or config.ALL_FEATURES
    X = df[feature_columns]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def load_and_split(path: str = config.DATA_PATH, feature_columns=None):
    """Convenience one-shot: load -> clean -> split."""
    df = clean(load_raw(path))
    X_train, X_test, y_train, y_test = get_train_test_split(df, feature_columns)
    print(f"[preprocessing] total={len(df)}  train={len(X_train)}  test={len(X_test)}  "
          f"phishing_rate={df['label'].mean():.3f}")
    return X_train, X_test, y_train, y_test


def get_group_aware_split(df: pd.DataFrame, feature_columns=None):
    """
    Split by duplicate-pattern GROUP, not by individual row.

    This dataset has ~2,600 feature+label patterns that repeat (up to 25
    times each). A plain random 80/20 split can place copies of the same
    pattern in both train and test, which leaks: the model has effectively
    already seen that exact row during training. This split guarantees
    every copy of a pattern lands entirely in train OR entirely in test,
    while still using ALL rows (unlike clean(drop_duplicates=True), which
    discards the frequency information duplicates carry).
    """
    feature_columns = feature_columns or config.ALL_FEATURES
    group_key = df[feature_columns + ["label"]].astype(str).agg("-".join, axis=1)
    gss = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)
    train_idx, test_idx = next(gss.split(df, groups=group_key))

    X_train = df.iloc[train_idx][feature_columns]
    X_test = df.iloc[test_idx][feature_columns]
    y_train = df.iloc[train_idx]["label"]
    y_test = df.iloc[test_idx]["label"]
    return X_train, X_test, y_train, y_test


def load_and_split_group_aware(path: str = config.DATA_PATH, feature_columns=None):
    """Like load_and_split, but keeps every row (no deduplication) and splits
    by duplicate-group instead, so there's no leakage despite keeping
    duplicates. Use this to test whether duplicate rows carry useful
    frequency signal that flat deduplication throws away."""
    raw = load_raw(path)
    raw["label"] = (raw[config.TARGET_COLUMN] == config.RAW_PHISHING_VALUE).astype(int)
    X_train, X_test, y_train, y_test = get_group_aware_split(raw, feature_columns)
    print(f"[preprocessing] group-aware split (no dedup): total={len(raw)}  "
          f"train={len(X_train)}  test={len(X_test)}  phishing_rate={raw['label'].mean():.3f}")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    df = clean(load_raw())
    print(df["label"].value_counts())
    print(df.describe().T[["mean", "std", "min", "max"]])
