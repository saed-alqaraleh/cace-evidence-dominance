# Reproducibility and provenance

## Scope

| Result | Source in this repository |
|---|---|
| External performance of all eight models, with and without the UMI floor | Recomputed from donor-level predictions |
| Pairwise audit, rank bounds, reference distributions, attenuation and amplitude paths, location analysis, donor influence, state evidence by cell type, precision planning | Recomputed from donor-level predictions and logit contributions |
| External AUROC, Brier and log-loss intervals and permutation *p* values | Recomputed in `tests/` with the study's own functions and seeds; identical to the recorded values |
| Retraining within GSE316832 and reversed transfer | Recomputed from saved pair margins and donor scores. The retraining *p* values require refitting and are produced by `experiments/run_experiments.py` |
| All figures and result tables | Generated from `data/` and the recomputed statistics |
| Composition, module, marker-fraction and pseudobulk effects; development ablations and sensitivity analyses; non-lesional metrics; paired contrasts between models | Saved summary values |

## Workflows

| Workflow | Input | Command |
|---|---|---|
| Statistics, tables and figures | Included | `python reproduce.py` |
| Tests | Included | `python -m pytest tests` |
| Preprocessing, annotation, CACE and the refitting experiments | Public GEO files, about 1 GB | [`experiments/README.md`](../experiments/README.md) |
| Model code on simulated data | None | [`pipeline/README.md`](../pipeline/README.md) |

The saved-results workflow is verified automatically on Python 3.13. The raw-data workflow is separate: it provides preprocessing, annotation, four CACE variants and the refitting experiments, with numerical checks against the recorded logits and pair counts. The reference-model and secondary-run source code is included in `pipeline/`; their saved predictions and metrics are used by the self-contained workflow without refitting. The original experiments used Python 3.12.3. See [the GEO instructions](../experiments/README.md) for their environment and inputs.

Figures use the Liberation Sans font (`fonts-liberation` on Debian and Ubuntu).

## Source data

| Cohort | Source | Primary evaluation |
|---|---|---|
| Development | [GSE212447](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212447) — Ober-Reynolds et al., *Nature Genetics* (2023), [DOI](https://doi.org/10.1038/s41588-023-01445-4) | 4 AA, 3 punch controls |
| External | [GSE316832](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE316832) — Hu et al., *Journal of Allergy and Clinical Immunology* (2026), [DOI](https://doi.org/10.1016/j.jaci.2026.02.014) | 12 lesional AA, 11 healthy controls |

The original expression matrices are distributed by GEO, not redistributed here. Sample identifiers and diagnosis labels in the derived tables are based on the source records. Cite the original studies when using their data. See the [data dictionary](../data/README.md) for the included variables, secondary biopsies and controls.

## Results overview

![AUROC of composition-only, state-only and combined models under frozen transfer and within-cohort leave-pair-out refitting](../figures/overview.png)

*AUROC with 95% donor-bootstrap intervals, for the separately fitted composition-only and state-only models and their combined model. The left panel uses frozen cross-cohort scores; the right panel uses post hoc within-cohort leave-pair-out results. These are model comparisons, distinct from ranking the individual terms of the full model. In the frozen full model, the state term alone orders 98/132 case–control pairs (AUROC 0.742); the separately fitted state-only model has AUROC 0.758.*

## Evaluation protocol

| Time | Event | Record |
|---|---|---|
| 17 November 2026, 23:52:23 | Test of the evaluation code on development donors | `pipeline/external_rehearsal_config.json` |
| 17 November 2026, 23:59:07 | Protocol frozen: configuration, gene modules, marker panels and script checksums | `pipeline/cace_frozen_protocol.json` |
| 18 November 2026, 00:06:27 | External evaluation completed; computation time 280.5 s | `pipeline/external_config.json` |

The original evaluation script verifies the checksum of every frozen file before scoring and stops if an external result already exists. The original freeze and evaluation records are preserved; a new reproduction uses a fresh protocol record for the publication copies of the scripts. Eight models were scored under this protocol, with the composition-only and state-only models specified in advance as interpretation arms.

The rank bounds, the pairwise audit and the other analyses in `analysis/` that extend the recorded metrics are post hoc and use the saved scores. The two refitting experiments, run on 29 December 2026 with unchanged settings, are also post hoc.

## Research provenance and AI assistance

The original experiments and original model training were conducted by Abdulrahman Basil Jiean. Saed Alqaraleh used Claude (Anthropic) and ChatGPT (OpenAI) for secondary analysis, drafting, editing, visualization and reproducibility support. Claude assisted in writing the secondary-analysis and verification code and executing the post hoc refitting experiments under Saed Alqaraleh's direction. The authors remain responsible for the scientific design, interpretation, code and reported results.
