"""List (and with --apply, remove) manuscript assets that nothing generates or includes.

An asset is kept when the current generators write it (figures, figure data,
tables, number macros, schematics) or when a ``.tex`` file of either package
names it. Everything else under the generated trees of the paper and the book,
and the retired ``bayesbreak-paper/figures`` copy, is listed. Removal uses
``git rm`` so that the change is reviewable.

Usage::

    python scripts/retire_assets.py            # list
    python scripts/retire_assets.py --apply    # git rm the listed files
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "figures"))
import _paths  # noqa: E402

TREES = ["figures/data", "figures/results", "figures/defs", "figures/tikz", "tables/data", "tables/results", "tables/defs",
         "tables"]


def generated_names() -> set[str]:
    import render  # noqa: E402

    keep = set()
    for name in render.RENDERERS:
        keep |= {f"{name}.json", f"{name}.pdf", f"{name}.png"}
    src = (_paths.ROOT / "scripts" / "tables" / "build_tables.py").read_text()
    keep |= {f"{m}.tex" for m in re.findall(r'write\("([A-Za-z0-9_]+)"', src)}
    keep |= {"results_macros.tex", "claim_evidence_map.tex", "claim_evidence_map_named.tex"}
    return keep


def _closure(pkg: Path, main: Path) -> list[Path]:
    """Every .tex file reached from ``main`` through \\input/\\include (paths relative to ``pkg``)."""
    seen, todo = [], [main]
    while todo:
        f = todo.pop()
        if f in seen or not f.exists():
            continue
        seen.append(f)
        for m in re.finditer(r"\\(?:input|include|subfile)\{([^}]+)\}", f.read_text(errors="replace")):
            name = m.group(1)
            q = pkg / (name if name.endswith(".tex") else name + ".tex")
            todo.append(q)
    return seen


def tex_text() -> str:
    parts = []
    for pkg, main in ((_paths.PAPER, _paths.PAPER / "main.tex"), (_paths.BOOK, _paths.BOOK / "book" / "main.tex")):
        for f in _closure(pkg, main):
            parts.append(f.read_text(errors="replace"))
    return "\n".join(parts)


def candidates() -> list[Path]:
    keep = generated_names()
    text = tex_text()
    out = []
    for pkg in (_paths.PAPER, _paths.BOOK):
        for sub in TREES:
            d = pkg / "shared" / sub
            if not d.exists():
                continue
            files = [p for p in d.iterdir() if p.is_file()] if sub in ("tables", "components") else [p for p in d.rglob("*") if p.is_file()]
            generated_only = sub in ("figures/data", "figures/results", "tables/results", "tables/data")
            for p in files:
                if p.name in keep:
                    continue
                if generated_only:
                    out.append(p)  # generated trees: only what the current generators write is kept
                    continue
                stem = p.stem
                rel_noext = str(p.relative_to(pkg)).rsplit(".", 1)[0]
                if stem in text or rel_noext in text:
                    continue  # named by some .tex file
                out.append(p)
    legacy = _paths.PAPER / "figures"
    if legacy.exists():
        out += [p for p in legacy.rglob("*") if p.is_file()]
    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    files = candidates()
    for f in files:
        print(f.relative_to(_paths.ROOT))
    print(f"{len(files)} files not generated and not included")
    if args.apply and files:
        tracked = subprocess.run(["git", "ls-files", "--", *[str(f) for f in files]], cwd=_paths.ROOT,
                                 capture_output=True, text=True).stdout.split()
        if tracked:
            subprocess.run(["git", "rm", "-q", "-f", "--", *tracked], cwd=_paths.ROOT, check=True)
        for f in files:
            if f.exists():
                f.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
