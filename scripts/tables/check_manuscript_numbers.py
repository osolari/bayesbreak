"""List numeric literals in the results text that are not generated macros.

Scans the shared results text and the abstract, limitations and conclusion of
the paper for decimal numbers. Design constants (effect sizes, probabilities
of the generating designs, tolerances) are allowed per file; anything else is
reported, because a result must enter the text through
``shared/generated/results_macros.tex``.

Usage::

    python scripts/tables/check_manuscript_numbers.py [--strict]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402

FILES = sorted((_paths.PAPER / "shared" / "results").glob("*.tex")) + [
    _paths.PAPER / "sections" / f for f in ("00-abstract.tex", "10-limitations.tex", "11-conclusion.tex")
]
# Generating-design constants and tolerances quoted from the protocols.
DESIGN = {"0.5", "1.5", "2.0", "3.0", "0.05", "0.95", "0.2", "0.8", "0.25", "0.1", "0.15", "0.4", "0.35", "0.65",
          "1.0", "0.01", "1.5", "0.6", "0.45"}
NUM = re.compile(r"(?<![\w\\.])(\d+\.\d+)(?![\w.])")
STRIP = [re.compile(r"\\texttt\{[^}]*\}"), re.compile(r"\\(?:label|ref|eqref|cite\w*)\{[^}]*\}"), re.compile(r"(?<!\\)%.*")]


def scan(path: Path) -> list[tuple[int, str]]:
    out = []
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        s = line
        for rx in STRIP:
            s = rx.sub("", s)
        for m in NUM.finditer(s):
            if m.group(1) not in DESIGN:
                out.append((i, m.group(1)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict", action="store_true", help="exit 1 when any literal is found")
    args = ap.parse_args()
    total = 0
    for f in FILES:
        if not f.exists():
            continue
        hits = scan(f)
        total += len(hits)
        if hits:
            print(f"{f.relative_to(_paths.ROOT)}: " + ", ".join(f"l{i}:{v}" for i, v in hits))
    print(f"{total} numeric literals outside the macro set")
    return 1 if (args.strict and total) else 0


if __name__ == "__main__":
    sys.exit(main())
