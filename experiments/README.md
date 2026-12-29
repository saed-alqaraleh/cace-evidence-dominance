# Refitting experiments

Two post hoc experiments refit CACE, its composition-only and state-only models and, in the second, its hard-gate variant. All settings are those of the frozen protocol, and the design was fixed before fitting.

| Experiment | Design | Output |
|---|---|---|
| Retraining within GSE316832 | Leave-pair-out cross-validation: each of the 132 case–control pairs is ordered by a model trained on the other 21 donors, which avoids the intercept bias of pooled leave-one-out scores. 5,000 donor-bootstrap samples; 500 label permutations with refitting | `data/experiment_leave_pair_out_margins.csv` |
| Reversed transfer | Models trained on the 23 donors of GSE316832 and scored on the 7 donors of GSE212447. Exact *p* over the 35 label allocations | `data/experiment_reversed_transfer_scores.csv` |

Both are repeated without the six control libraries deposited without cell calling. The retraining result is summarized in the main README. Reversed transfer is inconclusive: the order of the models depends on these six libraries.

| Script | Purpose |
|---|---|
| `build_sample_tables.py` | Builds the two sample tables from the GEO records and arranges the matrices for the pipeline |
| `check_recorded_logits.py` | Compares the external logits of four CACE variants with the recorded values |
| `run_experiments.py` | Runs both experiments and development cross-validation with the final cell types |
| `check_second_implementation.py` | Repeats the leave-pair-out counts with an independent implementation of the model |

## From GEO to results

The downloads take about 1 GB. Install the versions in `requirements.txt` in a separate environment; the packages needed directly are scanpy, anndata, NumPy, pandas, SciPy, scikit-learn, joblib and matplotlib. Run from the top folder of the repository:

```bash
export AA_ROOT=$PWD/output/geo_run GEO=$PWD/output/geo
for s in GSE212nnn/GSE212447 GSE316nnn/GSE316832; do
  g=$(basename $s); mkdir -p $GEO/$g
  curl https://ftp.ncbi.nlm.nih.gov/geo/series/$s/suppl/${g}_RAW.tar | tar x -C $GEO/$g
  curl https://ftp.ncbi.nlm.nih.gov/geo/series/$s/soft/${g}_family.soft.gz | gunzip > $GEO/$g.soft
done
python experiments/build_sample_tables.py $AA_ROOT $GEO
python pipeline/code/phase32_preprocess_each.py GSE212447 GSE316832
python pipeline/code/phase54_annotate_celltypes.py GSE212447
python pipeline/code/phase54_annotate_celltypes.py GSE316832
python experiments/check_recorded_logits.py pipeline/code data/external_cace_contributions_by_biopsy.csv
python experiments/run_experiments.py pipeline/code output/experiments 500
python experiments/check_second_implementation.py pipeline/code data/external_cace_contributions_by_biopsy.csv
```

After preprocessing, GSE212447 has 74,688 cells and GSE316832 has 57,582. The last argument of `run_experiments.py` is the number of label permutations; with 0 it takes well under a minute.
