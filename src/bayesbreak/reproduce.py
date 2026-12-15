"""Regenerate the manuscript figures, tables and number macros from archived artifacts.

``bayesbreak.reproduce.reproduce()`` runs, in a source checkout, the same
steps as ``scripts/generate_all_figures.py``: extract figure data from the
artifacts under ``results/``, render the figures, build the tables and the
number macros, and draw the claim-to-evidence map. No model is fitted; the
experiments themselves are run by the registered runners ``scripts/run_*.py``.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

STEPS = {
    "figures": (("scripts", "figures", "extract.py"), ("scripts", "figures", "render.py")),
    "tables": (("scripts", "tables", "build_tables.py"),),
    "schematics": (("scripts", "figures", "schematic_claim_map.py"),),
}


def _project_root() -> pathlib.Path:
    # ``reproduce.py`` lives at ``src/bayesbreak/reproduce.py``; root is two up.
    return pathlib.Path(__file__).resolve().parents[2]


def reproduce(target: str = "all") -> None:
    """Regenerate figures, tables or both.

    Parameters
    ----------
    target : {"figures", "tables", "all"}
    """

    root = _project_root()
    if not (root / "scripts" / "figures" / "extract.py").exists():
        raise FileNotFoundError(
            "reproduce() needs a source checkout of the repository (scripts/ and results/)"
        )
    names = {"figures": ["figures"], "tables": ["tables"], "all": ["figures", "tables", "schematics"]}[target]
    for name in names:
        for parts in STEPS[name]:
            cmd = [sys.executable, str(root.joinpath(*parts))]
            if parts[-1] in ("extract.py", "render.py"):
                cmd.append("--all")
            print("[reproduce]", " ".join(parts), flush=True)
            subprocess.run(cmd, check=True, cwd=root)
