"""Build the sample tables from the GEO records and link the matrices into the pipeline layout.
Usage: python build_sample_tables.py AA_ROOT GEO_DIR
GEO_DIR holds GSE212447.soft and GSE316832.soft (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=<GSE>&targ=all&form=text&view=brief)
and the unpacked <GSE>_RAW.tar files in GEO_DIR/GSE212447/ and GEO_DIR/GSE316832/."""

import os, re, glob, csv, sys

R, G = [os.path.abspath(p) for p in sys.argv[1:3]]
os.makedirs(f"{R}/outputs/prep", exist_ok=True)
rows = []
ct = []
soft = {}
for g in ("GSE212447", "GSE316832"):
    cur = None
    for l in open(f"{G}/{g}.soft", errors="replace"):
        if l.startswith("^SAMPLE"):
            cur = l.split("=")[1].strip()
            soft[cur] = dict(ch=[])
        elif cur and l.startswith("!Sample_title"):
            soft[cur]["title"] = l.split("=", 1)[1].strip()
        elif cur and l.startswith("!Sample_characteristics"):
            soft[cur]["ch"].append(l.split("=", 1)[1].strip())
for g in ("GSE212447", "GSE316832"):
    for f in sorted(glob.glob(f"{G}/{g}/*_matrix.mtx.gz")):
        gsm, t = re.match(r"(GSM\d+)_(.+)_matrix", os.path.basename(f)).groups()
        s = soft[gsm]
        txt = " ".join(s["ch"])
        if g == "GSE212447":
            st = re.search(r"disease state: (\S+)", txt)[1]
            cond = "AA_lesional" if st == "AA" else "CTRL"
            donor = t
            assert t.startswith(st)
            if cond == "CTRL":
                ct.append((gsm, cond, {"C_PB": "punch", "C_SD": "surgical"}[st], "yes"))
        else:
            st = re.search(r"cell type: (.+?) genotype", txt)[1]
            p, n = re.match(r"([A-Z]+)(\d+)$", t).groups()
            cond, lab, pre = {
                "CON": ("CTRL", "Healthy Control", "CTRL_"),
                "LS": ("AA_lesional", "Lesional", "AA_Patient_"),
                "NL": ("AA_nonlesional", "Nonlesional", "AA_Patient_"),
            }[p]
            assert st == lab, (gsm, t, st)
            donor = pre + n
        rows.append((g, gsm, t, cond, donor, "yes"))
        dd = f"{R}/data/{g}/{gsm}"
        os.makedirs(dd, exist_ok=True)
        for x in glob.glob(f"{G}/{g}/{gsm}_*"):
            y = f"{dd}/{os.path.basename(x)}"
            if not os.path.exists(y):
                os.symlink(x, y)
w = csv.writer(open(f"{R}/outputs/prep/sample_labels.csv", "w"))
w.writerow("dataset gsm title condition donor verified".split())
w.writerows(rows)
w = csv.writer(open(f"{R}/outputs/prep/gse212447_control_types.csv", "w"))
w.writerow("gsm condition control_type verified".split())
w.writerows(ct)
print(f"{len(rows)} samples")
