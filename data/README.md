# Data dictionary

Diagnosis is coded 1 for alopecia areata (AA) and 0 for healthy control. "Development" is GSE212447 (4 AA, 3 healthy) and "external" is GSE316832 (12 lesional AA, 11 healthy; 7 non-lesional AA biopsies in secondary analyses). These files are outputs of the study's pipeline and contain no expression data.

## Models

| Code | Model |
|---|---|
| CACE | Composition and state terms, count-based reliability weight |
| A1 | Composition only |
| A2 | State only |
| A3 | CACE with a 20-cell threshold instead of the weight (hard gate) |
| A4 | CACE with a single penalty |
| A5 | Hard gate and single penalty |
| A6 | CACE with unassigned cells as an additional type |
| B1 | XGBoost on individual cells |
| B4 | Logistic regression on cell-type pseudobulk |
| F2 | Logistic regression on composition and pseudobulk, nested choice of penalty |
| B6 | Deep Sets, mean of five seeds |

## Files

| File | Content |
|---|---|
| `external_predictions.csv` | Probability of AA (`p_AA`) and class at 0.5 (`pred`) for each external donor and model; `true` is the diagnosis |
| `external_legacyQC_predictions.csv` | The same without the 500-UMI floor (sensitivity analysis) |
| `external_metrics.csv`, `external_legacyQC_metrics.csv` | Metrics written by the external runs. Their permutation *p* values come from a different random run than those in `consolidated_metrics.csv` and differ slightly; the article uses the consolidated file |
| `external_cace_contributions_by_biopsy.csv` | Logit of each external biopsy split into intercept, composition, state, and state by cell type, for CACE, A1, A2 and A3. Empty cells mean that the term is not in the model |
| `cace_decomposition_saved.csv` | The same split for CACE in both cohorts, without cell types. Development rows are held-out donors, in the order of `development_heldout_probabilities.csv` |
| `development_heldout_probabilities.csv` | Held-out probabilities of the seven development donors, two decimals |
| `development_summary.csv` | Development comparison, ablations, penalty sensitivity, cell sampling and composition interventions, as reported by the development run. `direct_delta_logit`: composition input replaced; `resampled_net_delta_logit`: cells resampled, net of the resampling offset |
| `consolidated_metrics.csv` | Metrics with 95% donor-bootstrap intervals (`_CI_lo`, `_CI_hi`), one-sided permutation *p* for AUROC and its Holm adjustment over eight models. Protocols: `development_LODO`, `frozen_external`, `sensitivity_QC`, `secondary_nonlesional`. `CONST_*` are constant predictions |
| `consolidated_paired_comparisons.csv` | Paired differences between models with bootstrap intervals and Holm-adjusted *p*; exploratory |
| `paired_model_probabilities_per_patient.csv` | Probabilities for lesional and non-lesional biopsies of six patients |
| `paired_model_probabilities.csv` | Summary of those six pairs with exact sign and Wilcoxon tests |
| `composition_effects.csv` | Mean cell-type fractions (`mean_A` for the first group named in `contrast`, `mean_B` for the second), difference in percentage points, Hedges' *g* on fractions and on centred log-ratios (`g_CLR`), permutation *p*, Benjamini-Hochberg *q* |
| `lineage_proxy_effects.csv` | The same for fractions of cells positive for lineage markers |
| `module_effects.csv` | Hedges' *g* of AA versus healthy for each cell type and gene module in both cohorts. Empty where too few biopsies have at least 20 cells of the type |
| `aitchison_distance_to_dev_controls.csv` | Aitchison distance of each biopsy's composition from the development controls |
| `pseudobulk_variance_cohort_vs_disease.csv` | Median variance explained per gene by cohort, and by diagnosis given cohort, with a permutation reference |
| `pseudobulk_disease_signature_comparison.csv` | Agreement of gene-level AA effects between cohorts |
| `experiment_leave_pair_out_margins.csv` | Retraining experiment: difference in logit, composition term and state term between the case and the control of each left-out pair. `run`: `within_GSE316832` (132 pairs), `within_GSE316832_called_only` (without the six control libraries deposited without cell calling, 60 pairs), `within_GSE212447` (12 pairs) |
| `experiment_reversed_transfer_scores.csv` | Scores of the seven development donors under models trained on GSE316832, with (`reversed_transfer`) and without (`reversed_transfer_called_only`) those six libraries |
| `experiment_results.json` | Results as written by `experiments/run_experiments.py`, including the permutation *p* values |
| `sample_labels.csv`, `gse212447_control_types.csv` | Diagnosis, donor and control type of every GEO sample, built from the GEO records by `experiments/build_sample_tables.py` |

## Donor names

Donor numbers in GSE316832 are taken from the public GEO file names; the prefixes `AA_Patient_` and `CTRL_` state the diagnosis (`AA_Patient_328` is `LS328` and `NL328` in GEO, `CTRL_586` is `CON586`). Donor names in GSE212447 are the GEO sample titles without the ending `_scRNA`.
