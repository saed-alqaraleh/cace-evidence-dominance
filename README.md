# Evidence dominance in single-cell classification of alopecia areata

**Exact rank bounds · Pairwise evidence audit · Frozen cross-cohort evaluation**

[![Reproduce](https://github.com/saed-alqaraleh/cace-evidence-dominance/actions/workflows/reproduce.yml/badge.svg?branch=main)](https://github.com/saed-alqaraleh/cace-evidence-dominance/actions/workflows/reproduce.yml) [![Code: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE) [![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-blue)](LICENSE-DATA)

Research software and data for the article *Decomposing Composition and Cell-State Evidence Under Cross-Cohort Shift in Alopecia Areata Single-Cell Classification* by Abdulrahman Basil Jiean and Saed Alqaraleh.

A single-cell classifier can rank patients by which cells are present (composition) or by what those cells express (state). When both sources agree in the development cohort, the internal score cannot show which one governs the decision or whether that one transfers. **This work measures evidence dominance exactly**: it separates each patient's logit into a composition term and a state term, bounds the effect that either term can have on the ranking, and audits every case–control pair on which the two disagree.

## Research at a glance

The model was developed on 7 scalp donors (GSE212447) and applied unchanged to 23 independent donors (GSE316832).

| Question | Evidence |
|---|---|
| Which term orders the patients? | The combined score follows composition in **245 of 253** external donor pairs. This can be measured before diagnoses are examined. |
| How much can each term change the ranking? | Over all 1,352,078 allocations of diagnoses, adding state changes AUROC by at most **0.061**; adding composition changes it by up to **0.606**. |
| Which term decides when they conflict? | The terms conflict on 67 of 132 case–control pairs, and composition decides **63** of them. |
| Which evidence transfers? | The state term reaches an external AUROC of **0.742**, against 0.553 for the full model. Its T-cell part alone reaches **0.848**. |
| Does retraining restore composition? | Within the external cohort, composition alone gives 0.402 and state alone **0.727** (one-sided permutation *p* = 0.080); composition reverses 38 correct state orderings. |

![AUROC of composition, state and both terms under transfer and retraining](figures/overview.png)

*AUROC with 95% donor-bootstrap intervals. Left: models trained on GSE212447 and applied to GSE316832. Right: models retrained within GSE316832 with leave-pair-out cross-validation.*

## Framework

```mermaid
flowchart LR
 X[Single cells of one patient] --> N[Cell-type counts]
 X --> G[Gene modules within each type]
 N --> C[Composition term C]
 G --> S[State term S]
 N -. reliability weight .-> S
 C --> L[Logit = intercept + C + S]
 S --> L
 L --> A[Pairwise audit: agreement, conflict, control]
 L --> B[Exact rank bounds]
```

CACE (Composition-Aware Cell-type Evidence) is an additive logistic model. Composition enters as centred log-ratios of cell-type counts, and state as scores of seven immune gene modules within each cell type, weighted by the number of cells that support them.

- **Rank bounds.** For fixed scores, the change in AUROC caused by adding a term is a function of the rank shifts it produces. Sorting those shifts gives the exact largest and smallest change over all allocations of diagnoses.
- **Pairwise audit.** Each case–control pair is classified by whether the two terms agree and, if they conflict, by which term decides the order.
- **Reference distributions.** Reassigning composition at random gives the share of conflicts decided by a term unrelated to diagnosis.

## Quick start

Python 3.12 or later. No data download or GPU is needed.

```bash
git clone https://github.com/saed-alqaraleh/cace-evidence-dominance.git
cd cace-evidence-dominance
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
python -m pytest tests
```

`reproduce.py` recomputes the statistics, tables and figures from the saved donor-level scores, compares them with `reference/`, and checks 189 values reported in the article. Results are written to `output/`. Each command takes about a minute.

## Repository guide

| Path | Content |
|---|---|
| `analysis/` | Statistics, rank bounds, pairwise audit, tables and figures |
| `experiments/` | Retraining within the external cohort and reversed transfer, with the steps from the public GEO files |
| `pipeline/` | Study code: preprocessing, annotation, model, baselines, protocol freeze and external evaluation |
| `data/` | Donor-level scores, logit contributions and summary statistics |
| `reference/` | Expected statistics and tables |
| `tests/` | Data consistency, file integrity, independent recomputation and model tests |

- [Reproducibility: scope, workflows and evaluation protocol](docs/REPRODUCIBILITY.md)
- [Article-to-code map for every figure and table](docs/PAPER_MAP.md)
- [Data dictionary](data/README.md)

## Source data

The single-cell data are public in the Gene Expression Omnibus: [GSE212447](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212447) (Ober-Reynolds et al., *Nature Genetics* 2023, [doi:10.1038/s41588-023-01445-4](https://doi.org/10.1038/s41588-023-01445-4)) and [GSE316832](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE316832) (Hu et al., *Journal of Allergy and Clinical Immunology* 2026, [doi:10.1016/j.jaci.2026.02.014](https://doi.org/10.1016/j.jaci.2026.02.014)). Please cite these studies when using the derived data. The repository contains derived scores and statistics, and no expression data.

## Citation

Citation metadata are in [CITATION.cff](CITATION.cff); GitHub shows them under "Cite this repository".

## Licence

Code is released under the [MIT License](LICENSE). Files in `data/`, `reference/` and `figures/` are released under [CC BY 4.0](LICENSE-DATA). The software is intended for research use.
