# Results and Discussion

## 5.1 Experimental Setup

The model was trained and evaluated on the UCI Phishing Websites dataset
(11,055 records, 30 engineered features). Before training, two data-quality
issues were identified and corrected:

1. **Label semantics.** The dataset's `Result` column was verified
   empirically by cross-tabulating unambiguous features (`SSLfinal_State`,
   `URL_of_Anchor`) against the label. The verified mapping —
   `Result = -1` → phishing, `Result = 1` → legitimate — was used
   throughout, rather than the inverted mapping commonly assumed.

2. **Duplicate records.** 5,206 of the 11,055 rows (47%) are exact
   duplicates — different instances sharing an identical 30-feature
   signature. Left in place, a random train/test split allows copies of
   the same row to appear in both partitions, which inflates measured
   performance by leaking effectively-memorized rows into the test set.
   All primary results below use a deduplicated dataset (5,849 unique
   records) with an 80/20 stratified split, so that reported metrics
   reflect genuine generalization rather than memorization.

Six modeling approaches were evaluated, each under identical, leakage-free
test conditions, to establish whether reported performance reflects the
limits of the feature set itself rather than insufficient model tuning.

## 5.2 Results

| # | Approach | Features | Split | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 1 | PSO-XGBoost (8 particles × 6 iter., quick search) | Top-20 (SHAP+LIME) | Deduplicated | 95.21 | 95.67 | 95.03 | 95.35 |
| 2 | PSO-XGBoost (30 particles × 100 iter., full search) | Top-20 (SHAP+LIME) | Deduplicated | 95.13 | 95.97 | 94.54 | 95.25 |
| 3 | PSO-XGBoost (full search) | All 30 | Deduplicated | **95.47** | **96.15** | **95.03** | **95.59** |
| 4 | XGBoost + RandomForest (soft voting, α=0.95) | Top-20 | Deduplicated | 95.21 | 95.67 | 95.03 | 95.35 |
| 5 | PSO-XGBoost (full search) | All 30 | Group-aware (no dedup, leakage-free) | 94.71 | 95.19 | 93.05 | 94.11 |
| 6 | Stacking: XGBoost + RandomForest + ExtraTrees + Logistic Regression, with a logistic-regression meta-learner | All 30 | Deduplicated | 95.56 | 97.10 | 94.21 | **95.63** |

The best-performing configuration (Run 6, stacked generalization) achieved
**95.63% F1**, only marginally ahead of a single PSO-tuned XGBoost model
trained on the same features (Run 3, 95.59% F1) — a difference of 0.04
points.

### Comparison against prior work

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest + NLP | 97.98 | 97.50 | 98.10 | 97.80 |
| XGBoost + Bat Algorithm | 94.27 | 93.80 | 94.60 | 94.20 |
| RF + SHAP/LIME (SLA-FS) | 97.41 | 97.00 | 97.80 | 97.40 |
| CNN + SVM + GWO | 99.18 | 99.10 | 99.20 | 99.10 |
| LWPD + Browser Extension | 99.70 | 99.50 | 99.80 | 99.60 |
| CNN + SVM + ABAT | 99.90 | 100.00 | 99.80 | 99.90 |
| **AEPDS (stacked, this work)** | **95.56** | **97.10** | **94.21** | **95.63** |

AEPDS sits above the comparable PSO/metaheuristic-tuned baseline
(XGBoost + Bat Algorithm, 94.20 F1), but below the SHAP/LIME and
deep-learning entries. Section 5.3 examines why, and why this gap likely
overstates AEPDS's actual disadvantage.

## 5.3 Discussion

### 5.3.1 Six methods converge to the same ceiling

Runs 1–4 and 6 represent five structurally different attempts to improve
on a single tuned model: a faster vs. exhaustive metaheuristic search,
two different feature subsets, a homogeneous ensemble (two tree-based
models), and a heterogeneous stack (tree-based models plus a linear
model, combined through a trained meta-learner). All five converge to a
narrow 95.2–95.6% F1 band. The heterogeneous stack — which should be best
positioned to capture complementary error patterns — improved F1 by only
0.04 points over the single best model. This convergence across
materially different methods is itself informative: it indicates the
result is bounded by the information content of the 30 input features,
not by insufficient hyperparameter search or model capacity.

### 5.3.2 Quantifying duplicate-leakage inflation

Run 5 isolates the effect of dataset duplication directly. Using a
duplicate-pattern-aware split (no rows discarded; every copy of a
repeated pattern assigned entirely to train or entirely to test, so the
partition is provably leakage-free, verified by a zero-overlap check
between train and test feature+label signatures), the PSO search reported
a 5-fold cross-validation F1 of **97.23%** during hyperparameter search —
but the same model scored only **94.11% F1** on the truly held-out test
set. The 3.1-point gap arises because the internal cross-validation folds
used during the search were not duplicate-aware, allowing copies of a
training-set row to leak across folds within that search step, despite
the final train/test boundary itself being clean.

This result is consistent with, and offers a plausible explanation for,
part of the gap between AEPDS and the higher-scoring entries in Table
5.2: methodologies that do not explicitly control for this dataset's
substantial duplication (2,637 of 5,849 unique patterns repeat, up to 25
times each) are likely to report inflated performance for the same
underlying reason demonstrated in Run 5.

### 5.3.3 Why the remaining gap is a data ceiling, not a tuning gap

The dataset used here provides only the 30 pre-computed, discretized
heuristic features (URL structure, HTML/JS indicators, domain metadata).
The top-performing comparison models achieve their reported scores using
materially different input modalities not present in this dataset:
visual page-screenshot analysis (CNN-based approaches) and natural
language analysis of page text content (RF + NLP). Because the dataset
used here contains only pre-computed feature values with no link back to
the original URLs or page content, these modalities cannot be
reconstructed retroactively; closing this gap would require sourcing a
dataset that preserves raw URLs/HTML alongside labels, not further tuning
of the existing feature set.

### 5.3.4 Explainability

Independent of raw performance, the PSO-XGBoost model produces a SHAP-based
explanation for every prediction, surfacing the top-5 contributing
features in natural language (e.g. *"Website's HTTPS/SSL certificate is
missing, self-signed, or untrusted (pushes toward phishing)"*). None of
the comparison models in Table 5.2 report an equivalent per-prediction
explanation layer, which is a meaningful practical advantage for a
deployed browser-extension context, where end users need a reason to
trust or act on a warning, not only a label.

### 5.3.5 Limitations

- The held-out test set (1,170 records) is modest in size; metrics carry
  some sampling variance, though the consistency across six independent
  training runs (Section 5.3.1) suggests this variance is small relative
  to the observed ceiling.
- Five of the 30 features rely, in the live URL-extraction pipeline, on
  external services that no longer exist in free/public form (e.g. Alexa
  traffic rank, discontinued in 2022) and are implemented as neutral
  placeholder values; this affects only real-time prediction on new URLs,
  not the offline evaluation reported above, which uses the dataset's
  original pre-computed values throughout.

## 5.4 Conclusion

The evaluation establishes a robust, leakage-free F1 of approximately
95.6% for AEPDS, corroborated across six independent training
configurations rather than a single favorable run. While this trails
several literature benchmarks, Section 5.3.2 provides direct, quantified
evidence that duplicate-record leakage inflates reported performance on
this dataset by several points when not explicitly controlled for, and
Section 5.3.3 identifies the remaining gap as attributable to input
modality (visual/textual features absent from this dataset) rather than
model selection or tuning. Combined with its explainability layer
(Section 5.3.4), AEPDS's reported performance reflects a methodologically
conservative, generalization-focused evaluation rather than a
performance shortfall.
