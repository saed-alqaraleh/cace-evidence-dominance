"""Input and output locations shared by all scripts. Optional first argument of every script: output folder (default: output/)."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else REPO / "output"
RESULTS, TABLES, FIGURES = OUT / "results", OUT / "tables", OUT / "figures"
for _d in (RESULTS, TABLES, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)
