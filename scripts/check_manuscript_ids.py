#!/usr/bin/env python3
"""Check that no experiment identifier or artifact hash reaches the reader.

Experiment identifiers (E00-E10, their suffixed reruns such as E06-R, EX-1,
TOY-S3) and 16-hex artifact hashes belong to the repository: the registry,
the result policy and the run directories. The manuscripts name studies by
what they test and refer to them by section. This check scans the typeset
text of both packages (sections, chapters, appendices, shared results text,
figure and table definitions, TikZ sources) and the text drawn into the
figure PDFs, and reports every occurrence outside comments, labels,
references, file names and macro names.

Usage: python scripts/check_manuscript_ids.py   (exit status 1 on any hit)
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "docs" / "manuscripts"
PACKAGES = (MS / "bayesbreak-paper", MS / "bayesbreak-book")
SKIP_DIRS = {"generated", "data", "results", "dist", ".overleaf"}

ID = re.compile(r"(?<![A-Za-z\\_/-])(E(?:0\d|10)(?:-[A-Z])?|EX-1|TOY-S3)(?![A-Za-z0-9_])")
HASH = re.compile(r"(?<![0-9a-f])[0-9a-f]{16}(?![0-9a-f])")
# Constructs whose arguments are not typeset text.
STRIP = re.compile(
    r"\\(?:label|ref|eqref|cref|Cref|pageref|input|include|includegraphics|IfFileExists|"
    r"providecommand|newcommand|renewcommand|hyperref|autoref|nameref)\*?(?:\[[^\]]*\])?\{[^{}]*\}"
)
MACRO = re.compile(r"\\[A-Za-z@]+")


def tex_files() -> list[Path]:
    out = []
    for pkg in PACKAGES:
        for p in sorted(pkg.rglob("*.tex")):
            rel = p.relative_to(pkg).parts
            if any(part in SKIP_DIRS for part in rel[:-1]):
                continue
            out.append(p)
    return out


def scan_tex(path: Path) -> list[tuple[int, str]]:
    hits = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        code = re.split(r"(?<!\\)%", line, maxsplit=1)[0]
        code = STRIP.sub(" ", code)
        code = MACRO.sub(" ", code)
        for m in list(ID.finditer(code)) + list(HASH.finditer(code)):
            hits.append((i, m.group(0)))
    return hits


def scan_pdfs() -> list[tuple[Path, str]]:
    hits = []
    for pkg in PACKAGES:
        for pdf in sorted((pkg / "shared" / "figures").rglob("*.pdf")):
            try:
                text = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True,
                                      check=True).stdout
            except (OSError, subprocess.CalledProcessError):
                continue
            for m in list(ID.finditer(text)) + list(HASH.finditer(text)):
                hits.append((pdf, m.group(0)))
    return hits


def main() -> int:
    bad = 0
    for p in tex_files():
        for line, tok in scan_tex(p):
            print(f"{p.relative_to(ROOT)}:{line}: {tok}")
            bad += 1
    for p, tok in scan_pdfs():
        print(f"{p.relative_to(ROOT)}: drawn text {tok}")
        bad += 1
    print(f"{bad} experiment identifiers or artifact hashes in manuscript text" if bad
          else "PASS: no experiment identifiers or artifact hashes in manuscript text")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
