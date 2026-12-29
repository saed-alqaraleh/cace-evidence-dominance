"""Regenerate every derived statistic, table and figure, then compare them with reference/.
Usage: python reproduce.py [output folder]   (default: output/)"""

import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else REPO / "output"
TOL = 1e-9
FIGURES = [
    "fig1_overview",
    "fig2_development",
    "fig3_transfer",
    "fig4_audit",
    "fig5_composition",
    "fig6_state",
    "figS1_qc",
    "figS2_influence",
    "figS3_rank_agreement",
    "figS4_marker_fractions",
    "figS5_contrasts",
    "figS6_spread_path",
    "figS7_module_direction",
    "figS8_audit_influence",
    "figS9_rank_bounds",
    "figS10_donors",
    "graphical_abstract",
    "overview",
]


def run(name):
    t = time.time()
    r = subprocess.run(
        [sys.executable, str(REPO / "analysis" / f"{name}.py"), str(OUT)],
        capture_output=True,
        text=True,
        env={**os.environ, "MPLBACKEND": "Agg"},
    )
    print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} {name} ({time.time() - t:.0f} s)", flush=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-4000:])
    return r


def flat(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{path}/{i}")
    else:
        yield path, x


def load(p):
    if p.suffix == ".json":
        return dict(flat(json.loads(p.read_text())))
    d = pd.read_csv(p)
    return {f"{c}/{i}": v for c in d for i, v in enumerate(d[c].tolist())}


def same(a, b):
    if a.keys() != b.keys():
        return False
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    return all(
        (pd.isna(a[k]) and pd.isna(v)) or abs(a[k] - v) <= TOL if num(v) and num(a[k]) else a[k] == v
        for k, v in b.items()
    )


def compare():
    bad = []
    for ref in sorted((REPO / "reference" / "results").iterdir()):
        new = OUT / "results" / ref.name
        if not new.exists() or not same(load(new), load(ref)):
            bad.append(f"results/{ref.name}")
    for ref in sorted((REPO / "reference" / "tables").iterdir()):
        new = OUT / "tables" / ref.name
        if not new.exists() or new.read_text() != ref.read_text():
            bad.append(f"tables/{ref.name}")
    bad += [f"figures/{f}.pdf" for f in FIGURES if not (OUT / "figures" / f"{f}.pdf").exists()]
    return bad


def main():
    for name in (
        "derive_statistics",
        "derive_transfer_controls",
        "derive_rank_bounds",
        "derive_experiments",
    ):  # the second reads output of the first
        if run(name).returncode:
            return 1
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        done = list(
            pool.map(
                run,
                (
                    "make_tables",
                    "figure1",
                    "make_figures",
                    "graphical_abstract",
                    "overview_figure",
                    "check_reported_values",
                ),
            )
        )
    print(done[-1].stdout.strip())
    bad = compare()
    print(
        "MISMATCH: " + ", ".join(bad)
        if bad
        else f"All derived statistics and tables agree with reference/; all {len(FIGURES)} figures were drawn."
    )
    return int(bool(bad) or any(r.returncode for r in done))


if __name__ == "__main__":
    sys.exit(main())
