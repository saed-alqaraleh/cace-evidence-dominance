# Evidence dominance in single-cell classification of alopecia areata

**Exact rank bounds · Pairwise evidence auditing · Cross-cohort evaluation**

[![Reproducibility](https://github.com/saed-alqaraleh/cace-evidence-dominance/actions/workflows/reproduce.yml/badge.svg?branch=main)](https://github.com/saed-alqaraleh/cace-evidence-dominance/actions/workflows/reproduce.yml) [![Python](https://img.shields.io/badge/Python-3.13-blue)](requirements.txt) [![Code: MIT](https://img.shields.io/badge/Code-MIT-blue)](LICENSE) [![Derived data: CC BY 4.0](https://img.shields.io/badge/Derived%20data-CC%20BY%204.0-blue)](LICENSE-DATA)

Research code and derived data accompanying *Decomposing Composition and Cell-State Evidence Under Cross-Cohort Shift in Alopecia Areata Single-Cell Classification* by Abdulrahman Basil Jiean and Saed Alqaraleh, Mutah University.

## Overview

Patient-level classifiers built from single-cell measurements can draw on two distinct sources of evidence: the relative abundance of cell types and transcriptional states within those types. CACE (Composition-Aware Cell-type Evidence) makes these sources explicit in an additive model, enabling precise analysis of how they interact when predictions move between cohorts.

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

The frozen evaluation trains on seven development donors and scores 23 independent donors. In the external cohort, the combined score follows the composition ordering in 245 of 253 donor pairs. Composition determines 63 of the 67 case–control conflicts between the two terms. Across all 1,352,078 allocations of 12 case labels, adding state can change AUROC by at most 0.061 in absolute value, whereas adding composition can change it by up to 0.606. These quantities describe the observed scores, not a guarantee of future diagnostic performance.

The complete results, including state-only models, uncertainty estimates and the post hoc refitting experiments, are available in the [derived data](data/README.md) and [reproducibility guide](docs/REPRODUCIBILITY.md).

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

The workflow checks 189 reference values, verifies the derived statistics and tables, and regenerates 18 figures in `output/`. The automated tests additionally check data consistency, file integrity, model behavior and independent numerical calculations.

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

Citation metadata are available in [`CITATION.cff`](CITATION.cff) and [`CITATION.bib`](CITATION.bib).

The original software is licensed under [MIT](LICENSE), and the released derived data and figures under [CC BY 4.0](LICENSE-DATA). The repository is intended for research use.
