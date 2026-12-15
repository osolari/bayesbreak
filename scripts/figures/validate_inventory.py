"""Provenance gate for manuscript figures.

For every ``\\includegraphics`` in the paper and the book (outside the TikZ
and logo folders) the gate checks that

* the PDF exists in ``shared/figures/results`` of that package and is
  byte-identical between the two packages;
* a sidecar ``<figure>.json`` names the figure data file, whose SHA-256
  matches, and a provenance block listing artifact files;
* every listed artifact file exists and still has the recorded SHA-256, and
  lies under ``results/`` or ``data/raw/``;
* the figure data does not come from a simulated real-data source.

Exit status 1 on any failure. Usage::

    python scripts/figures/validate_inventory.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402

INCLUDE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def included(pkg: Path) -> set[str]:
    names = set()
    for tex in pkg.rglob("*.tex"):
        if "build" in tex.parts:
            continue
        for m in INCLUDE.finditer(tex.read_text(encoding="utf-8", errors="ignore")):
            name = Path(m.group(1)).name
            if "#" in name or "logo" in name or m.group(1).startswith("shared/saim"):
                continue
            names.add(Path(name).stem)
    return names


def main() -> int:
    failures: list[str] = []
    figs = included(_paths.PAPER) | included(_paths.BOOK)
    for name in sorted(figs):
        pdf = _paths.FIG_RESULTS / f"{name}.pdf"
        side = _paths.FIG_RESULTS / f"{name}.json"
        if not pdf.exists():
            failures.append(f"{name}: PDF missing in paper package")
            continue
        twin = _paths.BOOK_SHARED / "figures" / "results" / f"{name}.pdf"
        if twin.exists() and sha(twin) != sha(pdf):
            failures.append(f"{name}: book copy differs from paper copy")
        if not side.exists():
            failures.append(f"{name}: provenance sidecar missing")
            continue
        meta = json.loads(side.read_text())
        data = _paths.ROOT / meta.get("data_file", "")
        if not data.is_file() or sha(data) != meta.get("data_sha256"):
            failures.append(f"{name}: figure data missing or changed since rendering")
        prov = meta.get("provenance") or {}
        files = prov.get("files") or {}
        if not files:
            failures.append(f"{name}: no artifact files in provenance")
        for rel, digest in files.items():
            p = _paths.ROOT / rel
            if not (rel.startswith("results/") or rel.startswith("data/raw/")):
                failures.append(f"{name}: provenance file outside results/ or data/raw/: {rel}")
            elif not p.is_file():
                failures.append(f"{name}: provenance file missing: {rel}")
            elif sha(p) != digest:
                failures.append(f"{name}: provenance file changed: {rel}")
        text = side.read_text().lower()
        if "unverified" in text or '"simulated"' in text:
            failures.append(f"{name}: provenance marks unverified or simulated input")
    if failures:
        print("FAIL")
        for f in failures:
            print("  " + f)
        return 1
    print(f"PASS: {len(figs)} figures with verified provenance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
