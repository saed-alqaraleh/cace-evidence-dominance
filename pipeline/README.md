# Study code

Code and records of the original experiments: preprocessing, cell-type annotation, CACE, baselines, protocol freeze and external evaluation.

The 17 scripts listed in `cace_frozen_protocol.json` were checksummed when the protocol was frozen. The published scripts differ from those originals in comments, docstrings and message text only; their syntax trees are otherwise identical, and they reproduce the recorded external logits. `code_manifest.json` gives the original and the published SHA-256 of every script and the kind of edit.

## Records

| File | Content |
|---|---|
| `cace_frozen_protocol.json` | Frozen configuration, gene modules, marker panels and script hashes (17 November 2026, 23:59:07) |
| `external_rehearsal_config.json` | Test of the evaluation code on development donors only, before the freeze (17 November 2026, 23:52:23) |
| `code_manifest.json` | Original and published checksums of the scripts |
| `external_config.json` | Primary external evaluation; record written after scoring (18 November 2026, 00:06:27) |
| `external_legacyQC_config.json` | Prespecified sensitivity run without the 500-UMI floor |
| `external_nonles_config.json` | Secondary run on non-lesional biopsies (22 November 2026) |

## Scripts

| Script | Purpose | Frozen |
|---|---|---|
| `prep_utils.py`, `lodo_utils.py`, `stage2_lib.py`, `external_data.py`, `external_lib.py` | Shared functions | yes |
| `cace_lib.py` | CACE model, features, decomposition and interventions | yes |
| `phase32_preprocess_each.py` | Quality control and gene harmonization for each data set | yes |
| `phase85_make_legacy_alias.py`, `phase84_cell_quality.py`, `phase80_gse316832_prepare.py` | Sensitivity data set, label-free quality distributions, gene compatibility | yes |
| `phase54_annotate_celltypes.py` | Marker-based cell-type annotation | yes |
| `phase43_lodo_xgboost.py`, `phase63_baselines_lodo.py`, `phase64_fusion_investigation.py`, `phase65_B6_deepsets.py` | Reference models, leave one donor out | yes |
| `phase70_cace_main.py` | CACE, penalty sensitivity and ablations | yes |
| `phase71_cace_robustness.py`, `phase72_cace_perturbation.py`, `phase73_cace_report.py` | Cell sampling, composition interventions, development summary | no |
| `phase82_verification_signoff.py`, `phase74_freeze_protocol.py` | Data sign-off and protocol freeze | no |
| `phase81_external_eval.py` | External evaluation | yes |
| `phase86_nonlesional_alias.py`, `phase92_nonlesional_paired.py` | Non-lesional and paired analyses | no |
| `phase90_crosscohort_posthoc.py`, `phase91_paired_stats.py` | Post hoc cohort comparison and paired model differences | no |

## Run on simulated data

The development experiments run on simulated data. Results go to the folder in `AA_ROOT`:

```bash
pip install tabulate
export AA_ROOT=$PWD/output/synthetic
python pipeline/code/phase70_cace_main.py --synthetic
python pipeline/code/phase71_cace_robustness.py --synthetic
python pipeline/code/phase72_cace_perturbation.py --synthetic
```

## Run from GEO

[`experiments/README.md`](../experiments/README.md) gives the commands for preprocessing (`phase32`), annotation (`phase54`) and CACE. The project folder is set with `AA_ROOT`; it holds one folder per sample in `data/<GSE>/<GSM>/` and the two sample tables in `outputs/prep/`.

Complete order: `phase85`, `phase32` and `phase54` for GSE212447, GSE316832 and GSE316832_legacyQC; `phase43`, `phase63`, `phase64`, `phase65`; `phase70` to `phase73`; `phase80`, `phase84`; `phase82`, `phase74`, `phase81`, and `phase81 --ext GSE316832_legacyQC`; `phase86`, `phase81 --ext GSE316832_nonles`, `phase92`, `phase91`, `phase90`. A new run creates its own sign-off and protocol file. `phase84` and `phase85` expect the scripts in `src/` inside the project folder. `phase73` adds the reference models when `stage2_final_predictions.csv` is present.

The recorded runs used Python 3.12.3, NumPy 2.5.4, pandas 3.1.0, SciPy 1.18.1 and scikit-learn 1.9.1. The scripts also use scanpy, anndata, xgboost, torch and tabulate; `experiments/requirements.txt` lists tested versions for the GEO workflow.
