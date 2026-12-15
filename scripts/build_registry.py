"""Write the manuscript-element registry and check it against both packages.

``results/registry.json`` maps every figure and table that the paper or the
book includes to its definition file, its generator and the artifacts it was
built from (figure sidecars carry the hashes of the files they read). The
check fails when an included data float has no artifact, or when a float
label used by either package is missing from the registry.

Usage::

    python scripts/build_registry.py [--check]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths  # noqa: E402

DEFS = [_paths.PAPER / "shared" / "figures" / "defs", _paths.PAPER / "shared" / "tables" / "defs"]
OUT = _paths.ROOT / "results" / "registry.json"
TABLE_RUNS = {  # table body -> runs it is built from (scripts/tables/build_tables.py)
    "tab_gaussian_summary": ["EX-1"], "tab_E01_primary": ["E01-R"], "tab_E01_ablation": ["E01-R"],
    "tab_E02_recovery_body": ["E02"], "tab_E03_paired": ["E03-P"], "tab_E04_replay": ["E04-R"],
    "tab_E05_body": ["E05"], "tab_E06_corrected": ["E06-R"], "tab_E07_body": ["E07"], "tab_E08_body": ["E08"],
    "tab_E10_body": ["E10-V"], "tab_real_corrected": ["E09-R"], "tab_real_models": ["E09-X"],
    "tab_comparators": ["E09-C"], "tab_heldout_pairs": ["E08-M"],
}


def included_defs() -> set[str]:
    used = set()
    for root in (_paths.PAPER, _paths.BOOK):
        for tex in root.rglob("*.tex"):
            if ".overleaf" in tex.parts:
                continue
            for m in re.finditer(r"\\input\{shared/(?:figures|tables)/defs/([^}]+?)(?:\.tex)?\}", tex.read_text(errors="replace")):
                used.add(m.group(1))
    return used


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    used = included_defs()
    entries, problems = [], []
    for d in DEFS:
        for f in sorted(d.glob("*.tex")):
            if f.stem not in used:
                continue
            t = f.read_text()
            label = re.search(r"\\label\{([^}]+)\}", t)
            e = {"definition": str(f.relative_to(_paths.ROOT)), "label": label.group(1) if label else None}
            g = re.search(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+?)(?:\.pdf)?\}", t)
            tk = re.search(r"\\input\{(shared/figures/tikz/[^}]+)\}", t)
            tb = re.search(r"\\input\{shared/tables/results/([^}]+?)(?:\.tex)?\}", t)
            if g:
                name = Path(g.group(1)).name
                side = _paths.FIG_RESULTS / f"{name}.json"
                e.update(kind="figure", file=name, generator="scripts/figures/render.py")
                if side.exists():
                    sc = json.loads(side.read_text())
                    prov = sc.get("provenance") or {}
                    e["artifacts"] = sorted(prov.get("files", prov).keys()) if isinstance(prov, dict) else prov
                    e["data_sha256"] = sc.get("data_sha256")
                else:
                    problems.append(f"{f.name}: figure {name} has no sidecar")
            elif tk:
                e.update(kind="schematic", file=tk.group(1),
                         generator="scripts/figures/schematic_claim_map.py" if "generated" in tk.group(1) else "hand-written TikZ")
            elif tb:
                e.update(kind="table", file=tb.group(1), generator="scripts/tables/build_tables.py",
                         runs=TABLE_RUNS.get(tb.group(1)))
                if TABLE_RUNS.get(tb.group(1)) is None:
                    problems.append(f"{f.name}: table body {tb.group(1)} has no registered run")
            else:
                e.update(kind="static")
            if e.get("kind") == "figure" and not e.get("artifacts"):
                problems.append(f"{f.name}: no artifact recorded")
            entries.append(e)
    labels = {e["label"] for e in entries}
    for root in (_paths.PAPER, _paths.BOOK):
        for tex in root.rglob("*.tex"):
            if ".overleaf" in tex.parts or "defs" in tex.parts:
                continue
            for m in re.finditer(r"\\ref\{((?:fig|tab):[^}]+)\}", tex.read_text(errors="replace")):
                if m.group(1) not in labels and not _defined_locally(m.group(1), root):
                    problems.append(f"{tex.relative_to(_paths.ROOT)}: reference {m.group(1)} is neither registered nor defined")
    OUT.write_text(json.dumps({"entries": entries}, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(_paths.ROOT)}: {len(entries)} floats")
    write_register(entries)
    for p in problems:
        print("  " + p)
    return 1 if (args.check and problems) else 0


REGISTER = _paths.ROOT / ".claude" / "skills" / "bayesbreak-release-audit" / "references" / "figure_table_register.md"


def _runs(e: dict) -> str:
    if e.get("runs"):
        return ", ".join(e["runs"]) if isinstance(e["runs"], list) else str(e["runs"])
    arts = e.get("artifacts") or []
    keys = sorted({"/".join(a.split("/")[1:4]) for a in arts if a.startswith("results/")})
    if keys:
        return ", ".join(f"`{k}`" for k in keys)
    return "pending" if e.get("kind") == "figure" else "none (drawn from the text)"


def write_register(entries: list[dict]) -> None:
    """Write the human-readable register of manuscript floats (generated; do not edit)."""
    lines = [
        "# Figure and table register",
        "",
        "Generated by `scripts/build_registry.py` from the figure and table definitions that the paper or the book",
        "includes; do not edit. `results/registry.json` holds the same entries with the artifact file list and",
        "the data hash of every figure. Rules for reported results are in `.claude/RESULT_POLICY.md`.",
        "",
        "| Label | Kind | File | Generator | Artifacts or runs |",
        "|---|---|---|---|---|",
    ]
    for e in sorted(entries, key=lambda e: (e.get("kind", ""), e.get("label") or "")):
        lines.append(f"| `{e.get('label')}` | {e.get('kind')} | `{e.get('file', Path(e['definition']).name)}` | "
                     f"{e.get('generator', '')} | {_runs(e)} |")
    REGISTER.write_text("\n".join(lines) + "\n")
    print(f"wrote {REGISTER.relative_to(_paths.ROOT)}")


def _defined_locally(label: str, root: Path) -> bool:
    pat = "\\label{" + label + "}"
    return any(pat in t.read_text(errors="replace") for t in root.rglob("*.tex") if ".overleaf" not in t.parts)


if __name__ == "__main__":
    sys.exit(main())
