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

The downloads take about 1 GB. Use a separate environment from the saved-results workflow (the original study used Python 3.12.3). `requirements.txt` in this directory records the versions used for the CACE refitting environment. The commands below use the public GEO matrices and the fixed study parameters; they do not change the original archived results. Run from the repository root in Bash:

```bash
python3.12 -m venv .venv-geo
source .venv-geo/bin/activate
python -m pip install -r experiments/requirements.txt
```

To run the original Deep Sets reference-model code as well, install the CPU build of PyTorch in this environment:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

The original PyTorch version is not recorded in the included frozen environment record. Record the installed version when rerunning that baseline. The CACE workflow below does not require PyTorch.

```bash
set -euo pipefail
export AA_ROOT="$PWD/output/geo_run" GEO="$PWD/output/geo"
mkdir -p "$AA_ROOT/outputs/audit" "$GEO"
# Two original audit utilities resolve data relative to their script location.
# Keep the publication scripts together under the expected src/ path.
mkdir -p "$AA_ROOT/src"
cp -a pipeline/code/. "$AA_ROOT/src/"
for s in GSE212nnn/GSE212447 GSE316nnn/GSE316832; do
  g=$(basename "$s"); mkdir -p "$GEO/$g"
  curl --fail --show-error --location https://ftp.ncbi.nlm.nih.gov/geo/series/$s/suppl/${g}_RAW.tar | tar x -C "$GEO/$g"
  curl --fail --show-error --location https://ftp.ncbi.nlm.nih.gov/geo/series/$s/soft/${g}_family.soft.gz | gunzip > "$GEO/$g.soft"
done
python experiments/build_sample_tables.py "$AA_ROOT" "$GEO"
python "$AA_ROOT/src/phase32_preprocess_each.py" GSE212447 GSE316832
python "$AA_ROOT/src/phase54_annotate_celltypes.py" GSE212447
python "$AA_ROOT/src/phase54_annotate_celltypes.py" GSE316832
python experiments/check_recorded_logits.py "$AA_ROOT/src" data/external_cace_contributions_by_biopsy.csv
python experiments/run_experiments.py "$AA_ROOT/src" output/experiments 500
python experiments/check_second_implementation.py "$AA_ROOT/src" data/external_cace_contributions_by_biopsy.csv
```

After preprocessing, GSE212447 has 74,688 cells and GSE316832 has 57,582. The last argument of `run_experiments.py` is the number of label permutations; with 0 it takes well under a minute.

The numerical verification commands terminate with a nonzero exit code if donor/biopsy keys, recorded logits (absolute tolerance `1e-5`), AUROC, rounded development predictions, or independent leave-pair-out counts disagree. The tolerance accommodates minor floating-point changes between environments; it does not alter any result or model parameter. The saved-results CI tests the verification helper without downloading GEO.
