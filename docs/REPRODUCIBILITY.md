# Reproducibility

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

Run from the public GEO files, the pipeline reproduces the recorded external logits of the four CACE variants (primary, hard gate, composition only, state only) exactly, and the development predictions at their reported precision. The code of the reference models (XGBoost, pseudobulk, concatenation, Deep Sets) and of the secondary runs is included in `pipeline/`; their saved predictions and metrics are used here without a new run.

Figures use the Liberation Sans font (`fonts-liberation` on Debian and Ubuntu).

## Evaluation protocol

| Time | Event | Record |
|---|---|---|
| 17 November 2026, 23:52:23 | Test of the evaluation code on development donors | `pipeline/external_rehearsal_config.json` |
| 17 November 2026, 23:59:07 | Protocol frozen: configuration, gene modules, marker panels and script checksums | `pipeline/cace_frozen_protocol.json` |
| 18 November 2026, 00:06:27 | External evaluation completed; computation time 280.5 s | `pipeline/external_config.json` |

The evaluation script verifies the checksum of every frozen file before scoring and stops if an external result already exists. Eight models were scored under this protocol, with the composition-only and state-only models specified in advance as interpretation arms.

The rank bounds, the pairwise audit and the other analyses in `analysis/` that extend the recorded metrics are post hoc and use the saved scores. The two refitting experiments, run on 29 December 2026 with unchanged settings, are also post hoc.
