"""Regenerate every manuscript figure, table and number macro from archived artifacts.

Steps (none fits a model; all inputs are artifacts under ``results/``):

1. ``scripts/figures/extract.py --all``: artifacts to figure data
   (``shared/figures/data/<figure>.json`` with provenance);
2. ``scripts/figures/render.py --all``: figure data to PDF and PNG in the
   house style, with a provenance sidecar per figure;
3. ``scripts/tables/build_tables.py``: result tables and
   ``shared/generated/results_macros.tex``;
4. ``scripts/figures/schematic_claim_map.py``: the claim-to-evidence map
   drawn from the experiment registry.

Generated trees are written in the paper package and mirrored into the book
package and ``docs/assets/figures`` (``scripts/_paths.py``).

Usage::

    python scripts/generate_all_figures.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    steps = [
        [sys.executable, str(ROOT / "scripts" / "figures" / "extract.py"), "--all"],
        [sys.executable, str(ROOT / "scripts" / "figures" / "render.py"), "--all"],
        [sys.executable, str(ROOT / "scripts" / "tables" / "build_tables.py")],
        [sys.executable, str(ROOT / "scripts" / "figures" / "schematic_claim_map.py")],
    ]
    for cmd in steps:
        print("[run]", " ".join(Path(c).name if i else c for i, c in enumerate(cmd)))
        subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
