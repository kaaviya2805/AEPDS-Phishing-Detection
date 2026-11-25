#!/usr/bin/env python3
"""
AEPDS paired statistical comparison:
- Exact two-sided McNemar tests
- Paired bootstrap confidence intervals for metric differences
- Holm correction across McNemar comparisons

Input CSV:
    y_true, <model1>_prob, <model2>_prob, ...
Optional columns:
    id, domain

Labels: 1 = phishing, 0 = legitimate.
Thresholds must be selected using validation data and frozen before test evaluation.

If a usable domain column is present, whole domains are resampled.
If domain is absent, each row is an independent resampling unit.
Missing domain values are treated as individual rows, not one shared cluster.

Example:
python paired_stats.py --csv release/results/paired_test_predictions.csv ^
  --reference AEPDS_stack ^
  --threshold AEPDS_stack=0.254 ^
  --threshold PSO_XGB=0.202 ^
  --n-boot 10000 --seed 42 --out results/statistical_results
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest


METRIC_NAMES = ["accuracy", "recall", "precision", "f1", "fpr"]


def calculate_metrics(y_true, y_pred):
    """Calculate binary classification metrics; undefined rates become NaN."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    total = tp + fn + fp + tn
    accuracy = (tp + tn) / total if total else np.nan
    recall = tp / (tp + fn) if (tp + fn) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    fpr = fp / (fp + tn) if (fp + tn) else np.nan

    if np.isfinite(precision) and np.isfinite(recall):
        denom = precision + recall
        f1 = 2 * precision * recall / denom if denom > 0 else 0.0
    else:
        f1 = np.nan

    return {
        "accuracy": accuracy,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "fpr": fpr,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }


def exact_mcnemar(y_true, pred_reference, pred_model):
    """
    Exact two-sided McNemar test.
    b: reference correct, model incorrect.
    c: reference incorrect, model correct.
    """
    ref_correct = pred_reference == y_true
    model_correct = pred_model == y_true

    b = int(np.sum(ref_correct & ~model_correct))
    c = int(np.sum(~ref_correct & model_correct))
    discordant = b + c

    p_value = (
        1.0
        if discordant == 0
        else float(binomtest(b, discordant, p=0.5, alternative="two-sided").pvalue)
    )
    return b, c, p_value


def holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values, returned in original order."""
    p_values = np.asarray(p_values, dtype=float)
    if p_values.size == 0:
        return np.array([], dtype=float)
    if np.any(~np.isfinite(p_values)):
        raise ValueError("Cannot apply Holm correction: a p-value is not finite.")

    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running_max = 0.0
    m = len(p_values)

    for rank, original_index in enumerate(order):
        candidate = (m - rank) * p_values[original_index]
        running_max = max(running_max, candidate)
        adjusted[original_index] = min(1.0, running_max)

    return adjusted


def make_resampling_groups(df):
    """
    Return integer cluster codes and a description of the resampling unit.

    - No domain column: row-level resampling.
    - Domain column with values: resample non-missing domains as clusters.
    - Missing domain values: each missing-domain row becomes its own cluster.
    - Entirely empty domain column: row-level resampling.
    """
    n_rows = len(df)

    if "domain" not in df.columns or df["domain"].notna().sum() == 0:
        return np.arange(n_rows), "row"

    domain_values = df["domain"].astype("string").str.strip()
    valid = domain_values.notna() & domain_values.ne("")

    # Give each missing/blank domain row a unique group identifier.
    group_values = []
    for row_index, value in enumerate(domain_values):
        if valid.iloc[row_index]:
            group_values.append("domain:" + str(value))
        else:
            group_values.append("missing_domain_row:" + str(row_index))

    codes, _ = pd.factorize(group_values, sort=False)
    return codes, "domain_cluster_with_missing_rows_individual"


def paired_cluster_bootstrap(
    y_true, pred_reference, pred_model, group_codes, n_boot, rng
):
    """Paired bootstrap: both models use exactly the same sampled rows."""
    unique_codes = np.unique(group_codes)
    rows_by_group = [
        np.flatnonzero(group_codes == code) for code in unique_codes
    ]
    n_groups = len(rows_by_group)

    differences = {name: np.full(n_boot, np.nan) for name in METRIC_NAMES}

    for iteration in range(n_boot):
        selected_groups = rng.integers(0, n_groups, size=n_groups)
        sampled_indices = np.concatenate(
            [rows_by_group[group_index] for group_index in selected_groups]
        )

        ref_metrics = calculate_metrics(
            y_true[sampled_indices], pred_reference[sampled_indices]
        )
        model_metrics = calculate_metrics(
            y_true[sampled_indices], pred_model[sampled_indices]
        )

        for name in METRIC_NAMES:
            differences[name][iteration] = (
                model_metrics[name] - ref_metrics[name]
            )

    return differences


def parse_thresholds(threshold_arguments):
    thresholds = {}
    for item in threshold_arguments:
        if "=" not in item:
            raise ValueError(
                f"Invalid threshold '{item}'. Use MODEL_NAME=VALUE."
            )
        model_name, value = item.split("=", 1)
        model_name = model_name.strip()
        if not model_name:
            raise ValueError(f"Invalid threshold argument: '{item}'")
        threshold = float(value)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                f"Threshold for {model_name} must be between 0 and 1."
            )
        thresholds[model_name] = threshold
    return thresholds


def main():
    parser = argparse.ArgumentParser(
        description="Paired McNemar and bootstrap comparison for AEPDS."
    )
    parser.add_argument("--csv", required=True, help="CSV with shared test rows.")
    parser.add_argument("--reference", required=True, help="Reference model name.")
    parser.add_argument(
        "--threshold",
        action="append",
        default=[],
        help="Frozen validation threshold, e.g. AEPDS_stack=0.254. Repeat per model.",
    )
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", default="results/statistical_results",
        help="Output directory."
    )
    args = parser.parse_args()

    if args.n_boot < 1000:
        raise ValueError(
            "Use at least 1000 bootstrap resamples; 10000 is recommended."
        )

    df = pd.read_csv(args.csv)
    if df.empty:
        raise ValueError("Input CSV contains no rows.")
    if "y_true" not in df.columns:
        raise ValueError("CSV must contain a 'y_true' column.")

    probability_columns = [c for c in df.columns if c.endswith("_prob")]
    models = [c[:-5] for c in probability_columns]

    if len(models) < 2:
        raise ValueError("CSV must contain probability columns for at least two models.")
    if len(models) != len(set(models)):
        raise ValueError("Duplicate model probability columns were found.")
    if args.reference not in models:
        raise ValueError(
            f"Reference '{args.reference}' not found. Available models: {models}"
        )

    thresholds = parse_thresholds(args.threshold)
    unknown_threshold_models = sorted(set(thresholds) - set(models))
    if unknown_threshold_models:
        raise ValueError(
            f"Thresholds supplied for models absent from CSV: {unknown_threshold_models}"
        )

    y_series = pd.to_numeric(df["y_true"], errors="coerce")
    if y_series.isna().any():
        raise ValueError("'y_true' contains missing or non-numeric values.")
    y = y_series.to_numpy(dtype=int)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("'y_true' must contain only 0 (legitimate) and 1 (phishing).")
    if len(np.unique(y)) != 2:
        raise ValueError("The test set must contain both classes (0 and 1).")

    probabilities = {}
    predictions = {}
    for model in models:
        column = model + "_prob"
        p = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(p).all():
            raise ValueError(f"'{column}' contains missing or non-finite probabilities.")
        if ((p < 0) | (p > 1)).any():
            raise ValueError(f"'{column}' contains probabilities outside [0, 1].")

        threshold = thresholds.get(model, 0.5)
        probabilities[model] = p
        predictions[model] = (p >= threshold).astype(int)

    group_codes, resampling_unit = make_resampling_groups(df)
    n_clusters = int(len(np.unique(group_codes)))
    rng = np.random.default_rng(args.seed)

    reference_prediction = predictions[args.reference]
    reference_metrics = calculate_metrics(y, reference_prediction)

    result_rows = []
    for model in models:
        if model == args.reference:
            continue

        model_prediction = predictions[model]
        model_metrics = calculate_metrics(y, model_prediction)

        b, c, mcnemar_p = exact_mcnemar(
            y, reference_prediction, model_prediction
        )

        bootstrap_differences = paired_cluster_bootstrap(
            y_true=y,
            pred_reference=reference_prediction,
            pred_model=model_prediction,
            group_codes=group_codes,
            n_boot=args.n_boot,
            rng=rng,
        )

        row = {
            "reference": args.reference,
            "model": model,
            "threshold_reference": thresholds.get(args.reference, 0.5),
            "threshold_model": thresholds.get(model, 0.5),
            "n_test_rows": int(len(y)),
            "n_phishing": int(y.sum()),
            "n_legitimate": int((y == 0).sum()),
            "n_resampling_units": n_clusters,
            "resampling_unit": resampling_unit,
            "mcnemar_b_reference_correct_model_wrong": b,
            "mcnemar_c_reference_wrong_model_correct": c,
            "mcnemar_exact_two_sided_p": mcnemar_p,
        }

        for metric_name in METRIC_NAMES:
            values = bootstrap_differences[metric_name]
            finite_values = values[np.isfinite(values)]

            if finite_values.size == 0:
                ci_low, ci_high = np.nan, np.nan
            else:
                ci_low, ci_high = np.percentile(
                    finite_values, [2.5, 97.5]
                )

            row[f"{metric_name}_reference"] = reference_metrics[metric_name]
            row[f"{metric_name}_model"] = model_metrics[metric_name]
            row[f"{metric_name}_difference_model_minus_reference"] = (
                model_metrics[metric_name] - reference_metrics[metric_name]
            )
            row[f"{metric_name}_difference_ci95_low"] = float(ci_low)
            row[f"{metric_name}_difference_ci95_high"] = float(ci_high)
            row[f"{metric_name}_valid_bootstrap_replicates"] = int(
                finite_values.size
            )

        result_rows.append(row)

    results = pd.DataFrame(result_rows)
    results["mcnemar_holm_adjusted_p"] = holm_adjust(
        results["mcnemar_exact_two_sided_p"].to_numpy()
    )

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "paired_comparison.csv")
    json_path = os.path.join(args.out, "paired_comparison.json")

    results.to_csv(csv_path, index=False)

    output = {
        "input_csv": os.path.abspath(args.csv),
        "n_test_rows": int(len(y)),
        "n_bootstrap_resamples_requested": int(args.n_boot),
        "seed": int(args.seed),
        "reference_model": args.reference,
        "thresholds": {
            model: float(thresholds.get(model, 0.5)) for model in models
        },
        "resampling_unit": resampling_unit,
        "n_resampling_units": n_clusters,
        "bootstrap_difference_direction": "model minus reference",
        "confidence_interval": "percentile 95% CI",
        "holm_correction_applied_to": "McNemar p-values across model comparisons",
        "results": results.replace({np.nan: None}).to_dict(orient="records"),
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, allow_nan=False)

    display_columns = [
        "model",
        "mcnemar_b_reference_correct_model_wrong",
        "mcnemar_c_reference_wrong_model_correct",
        "mcnemar_exact_two_sided_p",
        "mcnemar_holm_adjusted_p",
        "f1_difference_model_minus_reference",
        "f1_difference_ci95_low",
        "f1_difference_ci95_high",
    ]
    print(results[display_columns].to_string(index=False))
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")
    print(f"Resampling unit: {resampling_unit} ({n_clusters} units)")


if __name__ == "__main__":
    main()
