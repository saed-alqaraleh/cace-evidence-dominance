# Article-to-code map

Outputs are written to `output/figures` and `output/tables` by `python reproduce.py`.

## Figures

| Article | Content | Script | Output |
|---|---|---|---|
| Figure 1 | Model, evidence sources and cohorts | `analysis/figure1.py` | `fig1_overview` |
| Figure 2 | Development predictions and terms | `analysis/make_figures.py` | `fig2_development` |
| Figure 3 | Ranking and probability quality under transfer | `analysis/make_figures.py` | `fig3_transfer` |
| Figure 4 | Rank bounds and pairwise audit | `analysis/make_figures.py` | `fig4_audit` |
| Figure 5 | Composition in both cohorts | `analysis/make_figures.py` | `fig5_composition` |
| Figure 6 | State evidence by module and cell type | `analysis/make_figures.py` | `fig6_state` |
| Figures S1–S10 | Quality-control sensitivity, donor influence, rank agreement, marker fractions, contrasts, term spread, module direction, audit influence, rank bounds, donor-level behaviour | `analysis/make_figures.py` | `figS1_qc` to `figS10_donors` |
| Graphical abstract | Summary | `analysis/graphical_abstract.py` | `graphical_abstract` |

## Tables

| Article | Content | Source | Output |
|---|---|---|---|
| Table 3 | Development and external performance | `analysis/make_tables.py` | `perf.tex` |
| Table 4 | Pairwise evidence audit | `analysis/derive_statistics.py` | `results/derived_statistics.json` |
| Tables S6–S12 | External and development performance, quality-control sensitivity, contrasts, location analysis, audit, rank bounds | `analysis/make_tables.py` | `S_ext`, `S_dev`, `S_qc`, `S_pairs`, `S_loc`, `S_audit`, `S_bounds` |
| Tables S13–S16 | Composition, state by cell type, gene-level comparison, modules | `analysis/make_tables.py` | `S_comp`, `S_state`, `S_gene`, `S_mod` |
| Table S17 | Precision planning | `analysis/derive_statistics.py` | `results/derived_statistics.json` |
| Table S18 | Development sensitivity | Saved values | `data/development_summary.csv` |
| Table S19 | Non-lesional biopsies | `analysis/make_tables.py` | `S_nl` |
| Tables S21, S22 | Retraining within GSE316832; reversed transfer | `analysis/derive_experiments.py` | `results/experiments.json` |

Gene modules, marker panels and fixed settings (Tables S1–S3) are recorded in `pipeline/cace_frozen_protocol.json`.
