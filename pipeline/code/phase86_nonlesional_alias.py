"""Phase 86 — build the SECONDARY dataset `GSE316832_nonles`: healthy controls + NON-LESIONAL AA biopsies of GSE316832, produced from the
already-processed primary files (same QC, same annotation, same cells; nothing is re-processed). In this alias the non-lesional biopsies carry the class label
"AA_lesional" ONLY so that the frozen, unmodified phase81 code treats them as the positive class; the file and this note record that the label means
"non-lesional AA (affected-class) vs healthy control". Then run:  python src/phase81_external_eval.py --ext GSE316832_nonles
Usage: python src/phase86_nonlesional_alias.py"""
import os, sys, json, shutil, pandas as pd, numpy as np, anndata as ad
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lodo_utils import PREP
BASE, A = "GSE316832", "GSE316832_nonles"
ct = pd.read_csv(f"{PREP}/{BASE}_celltypes.csv"); h = ad.read_h5ad(f"{PREP}/{BASE}_clean.h5ad")
keep = h.obs.condition.isin(["CTRL", "AA_nonlesional"]).values; print("cells kept:", int(keep.sum()), h.obs[keep].condition.value_counts().to_dict())
s = h[keep].copy(); s.obs["condition"] = s.obs.condition.replace({"AA_nonlesional": "AA_lesional"}).astype(str); s.obs["dataset"] = A; s.obs["donor"] = s.obs.donor.astype(str).str.replace(BASE + ":", A + ":", regex=False)
s.write_h5ad(f"{PREP}/{A}_clean.h5ad")
prov = json.load(open(f"{PREP}/{BASE}_clean.h5ad.provenance.json")); prov.update(dataset=A, note="secondary analysis: controls + non-lesional AA; non-lesional carries the label AA_lesional only as the positive class of the frozen code", derived_from=BASE)
json.dump(prov, open(f"{PREP}/{A}_clean.h5ad.provenance.json", "w"), indent=1)
ct2 = ct[ct.obs_name.isin(s.obs_names)].copy(); assert (ct2.obs_name.values == np.array(s.obs_names)).all(); ct2.to_csv(f"{PREP}/{A}_celltypes.csv", index=False)
cfg = json.load(open(f"{PREP}/{BASE}_annotation_config.json")); cfg["dataset"] = A; json.dump(cfg, open(f"{PREP}/{A}_annotation_config.json", "w"), indent=1)
p = f"{PREP}/sample_labels.csv"; lab = pd.read_csv(p)
if (lab.dataset == A).any(): print("[i] labels already present")
else:
    shutil.copy(p, p + ".bak_before_nonles"); e = lab[(lab.dataset == BASE) & lab.condition.isin(["CTRL", "AA_nonlesional"])].copy(); e["dataset"] = A
    e["condition"] = e.condition.replace({"AA_nonlesional": "AA_lesional"}); pd.concat([lab, e]).to_csv(p, index=False); print(f"[✓] {len(e)} label rows added")
print(f"[✓] {A} ready")
