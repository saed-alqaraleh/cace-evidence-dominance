"""Phase 82 — write the GSE316832 verification sign-off (required by phase81). All four confirmations must be given explicitly by a person.
python src/phase82_verification_signoff.py --confirmed-by "NAME" --identities --biopsies --labels --cell-counts --notes "text" """
import os, sys, json, datetime
ROOT = os.path.expanduser(os.environ.get("AA_ROOT", "~/alopecia-sc")); AUD = f"{ROOT}/outputs/audit"; os.makedirs(AUD, exist_ok=True)
a = sys.argv; flag = lambda k: k in a; val = lambda k: a[a.index(k) + 1] if k in a else ""
need = {"--identities": "identities_confirmed", "--biopsies": "biopsy_relationships_confirmed", "--labels": "labels_confirmed", "--cell-counts": "cell_counts_reconciled"}
missing = [k for k in need if not flag(k)]
if missing or not val("--confirmed-by"): raise SystemExit(f"[!] not written: give --confirmed-by and all of {list(need)} (missing: {missing})")
p = f"{AUD}/GSE316832_verification_signoff.json"
if os.path.exists(p): raise SystemExit(f"[!] {p} already exists")
json.dump({**{v: True for v in need.values()}, "confirmed_by": val("--confirmed-by"), "date": datetime.date.today().isoformat(), "notes": val("--notes")}, open(p, "w"), indent=1)
print(f"[✓] {p}")
