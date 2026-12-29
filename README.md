# Evidence dominance in single-cell classification of alopecia areata

**Exact rank bounds · Pairwise evidence auditing · Cross-cohort evaluation**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25765537.svg)](https://doi.org/10.5281/zenodo.25765537) [![Reproducibility](https://github.com/saed-alqaraleh/cace-evidence-dominance/actions/workflows/reproduce.yml/badge.svg?branch=main)](https://github.com/saed-alqaraleh/cace-evidence-dominance/actions/workflows/reproduce.yml) [![Python](https://img.shields.io/badge/Python-3.13-blue)](requirements.txt) [![Code: MIT](https://img.shields.io/badge/Code-MIT-blue)](LICENSE) [![Derived data: CC BY 4.0](https://img.shields.io/badge/Derived%20data-CC%20BY%204.0-blue)](LICENSE-DATA)

Research code and derived data accompanying *Decomposing Composition and Cell-State Evidence Under Cross-Cohort Shift in Alopecia Areata Single-Cell Classification* by Abdulrahman Basil Jiean and Saed Alqaraleh, Mutah University.

Patient-level classifiers built from single-cell measurements can draw on two distinct sources of evidence: the relative abundance of cell types and transcriptional states within those types. CACE (Composition-Aware Cell-type Evidence) makes these sources explicit in an additive model, enabling precise analysis of which evidence governs patient rankings and how that evidence behaves across cohorts.

## Research at a glance

The frozen evaluation trains on seven scalp donors and scores 23 independent donors (12 AA and 11 healthy controls).

| Research finding | Quantitative evidence |
|---|---|
| Composition governs the combined ranking | The full score follows composition in **245 of 253** external donor pairs. |
| Exact rank bounds expose unequal influence | Across 1,352,078 allocations of 12 case labels, adding state changes AUROC by at most **0.061** in absolute value; adding composition changes it by up to **0.606**. |
| Composition resolves conflicting evidence | The terms disagree on 67 of 132 case–control pairs; composition determines **63 of 67** conflicts. |
| Cell state retains informative external rankings | The full model's state term orders 98 of 132 case–control pairs (AUROC **0.742**), versus 73 for the combined score (0.553). The separately fitted state-only model reaches **0.758**. |
| Cell-type contributions localize ranking evidence | In a post hoc decomposition, the T-cell contribution within CACE reaches AUROC **0.848**. |
| Within-cohort refitting reveals a similar pattern | Post hoc leave-pair-out refitting yields AUROC **0.727** for state alone, 0.402 for composition alone and 0.477 for the combined model. |

![Donor-level AUROC under frozen cross-cohort transfer and within-cohort leave-pair-out refitting](figures/overview.png)

*AUROC with 95% donor-bootstrap intervals. Left: models fitted in the development cohort and applied unchanged to the external cohort. Right: models refitted within the external cohort as a post hoc analysis. Component-based rankings in the table refer to the terms of the full model, whereas the figure compares separately fitted models. The state-only external result is exploratory (Holm-adjusted p = 0.149).*

The complete predictions, uncertainty estimates, sensitivity analyses and refitting results are available in the [derived data](data/README.md) and [reproducibility guide](docs/REPRODUCIBILITY.md).

## Framework

```mermaid
flowchart LR
    X[Patient single-cell profiles] --> N[Cell-type composition]
    X --> G[Within-type gene modules]
    N --> C[Composition evidence]
    G --> S[Cell-state evidence]
    N -. Cell-count reliability .-> S
    C --> L[Combined patient score]
    S --> L
    L --> A[Pairwise evidence audit]
    L --> B[Exact rank bounds]
```

- **Exact rank bounds:** determine the maximum and minimum change in AUROC induced by a score component over every allocation of case labels of a fixed size.
- **Pairwise evidence audit:** identify agreement, conflict and decision dominance between composition and cell state.
- **Cross-cohort evaluation:** examine frozen predictions, sensitivity to sample processing, donor influence and complementary refitting experiments.

## Quick start

The self-contained reproduction workflow uses Python 3.13 (verified in GitHub Actions). Neither raw expression data nor a GPU is required.

```bash
git clone https://github.com/saed-alqaraleh/cace-evidence-dominance.git
cd cace-evidence-dominance
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
python -m pytest tests
```

The CPU workflow checks **189 reference values**, verifies the derived statistics and tables, and regenerates **18 figures** in `output/`. The **24 automated tests** cover data consistency, file integrity, model behavior and independent numerical calculations. The [SHA-256 inventory](SHA256SUMS) records the released file bytes.

## Repository structure

| Directory | Contents |
|---|---|
| [`analysis/`](analysis/) | Statistical analyses, rank bounds, pairwise auditing and visualization |
| [`data/`](data/README.md) | Donor-level predictions, component contributions and derived results |
| [`experiments/`](experiments/README.md) | GEO-to-results workflow and post hoc refitting |
| [`pipeline/`](pipeline/README.md) | Preprocessing, annotation, model training and frozen evaluation |
| [`reference/`](reference/) | Reference numerical outputs |
| [`tests/`](tests/) | Reproducibility and consistency checks |

For detailed instructions, evaluation records and data provenance, see the [reproducibility guide](docs/REPRODUCIBILITY.md).

## Citation and licence

Version 1.0.1 is archived on Zenodo: [doi:10.5281/zenodo.25765537](https://doi.org/10.5281/zenodo.25765537). Citation metadata are available in [`CITATION.cff`](CITATION.cff) and [`CITATION.bib`](CITATION.bib).

The original software is licensed under [MIT](LICENSE), and the released derived data and figures under [CC BY 4.0](LICENSE-DATA). Please cite this repository and the source studies when reusing the evidence. The repository contains research code and derived analytical outputs, not the manuscript or original expression matrices.
