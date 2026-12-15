"""Single source of truth for repository and manuscript paths.

Every script and test that touches the manuscripts imports its paths from
here. The paper package is the canonical location of generated figures,
tables and macros; ``sync_shared()`` mirrors the generated trees into the
book package so that each Overleaf project stays self-contained.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
RESULTS = ROOT / "results"
CONFIRMATORY = RESULTS / "confirmatory"
SUPPLEMENTAL = RESULTS / "supplemental"
DATA_RAW = ROOT / "data" / "raw"

MANUSCRIPTS = ROOT / "docs" / "manuscripts"
PAPER = MANUSCRIPTS / "bayesbreak-paper"
BOOK = MANUSCRIPTS / "bayesbreak-book"
PAPER_MAIN = PAPER / "main.tex"
BOOK_MAIN = BOOK / "book" / "main.tex"
PAPER_SHARED = PAPER / "shared"
BOOK_SHARED = BOOK / "shared"

# Canonical generated trees (inside the paper package).
FIG_DATA = PAPER_SHARED / "figures" / "data"
FIG_RESULTS = PAPER_SHARED / "figures" / "results"
FIG_TIKZ = PAPER_SHARED / "figures" / "tikz"
TAB_DATA = PAPER_SHARED / "tables" / "data"
TAB_RESULTS = PAPER_SHARED / "tables" / "results"
GENERATED = PAPER_SHARED / "generated"
THEORY = PAPER_SHARED / "theory"
BIBLIOGRAPHY = PAPER_SHARED / "bibliography"

# Reader-facing website copies.
SITE_FIGURES = ROOT / "docs" / "assets" / "figures"

# Sub-trees of ``shared/`` that are generated or shared verbatim and are
# mirrored from the paper package into the book package.
MIRRORED = (
    Path("figures") / "data",
    Path("figures") / "results",
    Path("figures") / "tikz",
    Path("figures") / "defs",
    Path("tables") / "defs",
    Path("results"),
    Path("tables") / "data",
    Path("tables") / "results",
    Path("generated"),
    Path("theory"),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_shared(check_only: bool = False) -> list[str]:
    """Mirror the generated trees from the paper into the book package.

    Returns the list of relative paths that differ (before copying). With
    ``check_only`` nothing is written. Files are only added or replaced;
    files present in the book but not in the paper are reported, never
    deleted.
    """

    diffs: list[str] = []
    for sub in MIRRORED:
        src_dir = PAPER_SHARED / sub
        dst_dir = BOOK_SHARED / sub
        if not src_dir.exists():
            continue
        for src in sorted(p for p in src_dir.rglob("*") if p.is_file()):
            rel = src.relative_to(PAPER_SHARED)
            dst = BOOK_SHARED / rel
            if dst.exists() and sha256(dst) == sha256(src):
                continue
            diffs.append(str(rel))
            if not check_only:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        if dst_dir.exists():
            for dst in sorted(p for p in dst_dir.rglob("*") if p.is_file()):
                rel = dst.relative_to(BOOK_SHARED)
                if not (PAPER_SHARED / rel).exists():
                    diffs.append(f"book-only:{rel}")
    return diffs


if __name__ == "__main__":  # pragma: no cover
    import sys

    out = sync_shared(check_only="--check" in sys.argv)
    for line in out:
        print(line)
    sys.exit(1 if ("--check" in sys.argv and any(not d.startswith("book-only") for d in out)) else 0)
