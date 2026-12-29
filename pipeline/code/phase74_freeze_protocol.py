"""
Phase 74 — write the FROZEN evaluation protocol file (code hashes + configuration).
It records sha256 of every script that defines the model, the features and the evaluation,
the primary configuration, the module lists and the annotation parameters. The file is never overwritten.
It does not read GSE316832 and does not make predictions.
Usage: python src/phase74_freeze_protocol.py
"""
import os, sys, json, hashlib, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cace_lib import MODULES, PRIMARY, MODULE_HASH, RES, PREP, env_info

SRC = os.path.dirname(os.path.abspath(__file__))
FILES = ["cace_lib.py", "external_lib.py", "external_data.py", "phase81_external_eval.py", "phase70_cace_main.py", "phase54_annotate_celltypes.py",
         "phase63_baselines_lodo.py", "phase64_fusion_investigation.py", "phase65_B6_deepsets.py", "phase43_lodo_xgboost.py", "stage2_lib.py", "lodo_utils.py",
         "prep_utils.py", "phase32_preprocess_each.py", "phase80_gse316832_prepare.py", "phase84_cell_quality.py", "phase85_make_legacy_alias.py"]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
out = dict(frozen_on=datetime.datetime.now().isoformat(timespec="seconds"),
           code_sha256={f: sha(os.path.join(SRC, f)) for f in FILES if os.path.exists(os.path.join(SRC, f))},
           missing_files=[f for f in FILES if not os.path.exists(os.path.join(SRC, f))],
           records_sha256={f: sha(os.path.join(SRC, "..", f)) for f in ["Freeze_Decision_Record.md", "Module_Review_Record.md"] if os.path.exists(os.path.join(SRC, "..", f))},
           spec_sha256=sha(os.path.join(SRC, "..", "CACE_Technical_Specification_v2.md")) if os.path.exists(os.path.join(SRC, "..", "CACE_Technical_Specification_v2.md")) else None,
           cace=dict(primary=PRIMARY, alpha=0.5, min_cells=20, min_type_frac=0.5, min_prop=0.005, unassigned="U1 exclude", threshold=0.5, module_hash=MODULE_HASH, modules=MODULES),
           annotation_config=json.load(open(f"{PREP}/GSE212447_annotation_config.json")),
           qc_policy="GSE316832: total-UMI floor 500 on all samples (phase32 MIN_COUNTS); legacy min_genes-only preprocessing = sensitivity dataset GSE316832_legacyQC", mast_policy="population with <3 detectable frozen markers is removed from the type axis of both cohorts for every model (external_data.disabled_types)", comparators=["A3 (CACE without reliability weighting)", "B1", "B4", "F2 (nested C)", "B6 (5 seeds)"], interpretation_only=["A1 composition-only", "A2 state-only"], training_cohort="GSE212447, all 7 donors",
           primary_endpoint="GSE316832: lesional AA vs control, donor-level; non-lesional reported separately",
           env=env_info(), rule="no item may change after GSE316832 is first scored")
p = f"{RES}/cace_frozen_protocol.json"
if os.path.exists(p): raise SystemExit(f"[!] {p} already exists — a frozen protocol is never overwritten")
json.dump(out, open(p, "w"), indent=1); print(f"[✓] frozen protocol written: {p}\n    missing files: {out['missing_files']}")
