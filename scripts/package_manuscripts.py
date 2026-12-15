"""Build Overleaf-ready (and arXiv) zips of the paper and the book and check that each compiles.

For each package the full tree is compiled once in a scratch copy with
``latexmk -recorder``; the files that LaTeX actually read (``.fls``), together
with the bibliography sources, form the zip. The zip is then unpacked into an
empty directory and compiled again; the build must finish without errors,
undefined references or undefined citations. The arXiv zip of the paper also
carries the ``.bbl`` file. A manifest lists every file with its SHA-256.

Usage::

    python scripts/package_manuscripts.py            # paper and book
    python scripts/package_manuscripts.py --only paper
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths  # noqa: E402

DIST = _paths.ROOT / "docs" / "manuscripts" / "dist"
PACKAGES = {
    "paper": (_paths.PAPER, Path("main.tex")),
    "book": (_paths.BOOK, Path("book") / "main.tex"),
}
ALWAYS = (".bib", ".bst", ".cls", ".sty", ".fd")
SKIP_DIRS = {".overleaf", "build", "outputs", "dist", "__pycache__"}


def latexmk(workdir: Path, main: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["latexmk", "-pdf", "-recorder", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", str(main)],
        cwd=workdir, capture_output=True, text=True, timeout=1800,
    )


def log_problems(log: str) -> list[str]:
    pats = [r"^! .*", r"LaTeX Warning: Reference .* undefined", r"LaTeX Warning: Citation .* undefined",
            r"There were undefined references"]
    out = []
    for p in pats:
        out += re.findall(p, log, flags=re.M)
    return out


def read_set(workdir: Path, main: Path) -> set[Path]:
    fls = workdir / main.with_suffix(".fls").name
    if not fls.exists():
        fls = workdir / main.parent / main.with_suffix(".fls").name
    used: set[Path] = set()
    for line in fls.read_text(errors="replace").splitlines():
        if not line.startswith("INPUT "):
            continue
        p = Path(line[6:].strip())
        if not p.is_absolute():
            p = (workdir / p).resolve()
        try:
            rel = p.resolve().relative_to(workdir.resolve())
        except ValueError:
            continue  # TeX distribution file
        if rel.suffix in (".aux", ".toc", ".lof", ".lot", ".out", ".bbl", ".fls", ".log", ".nav", ".snm"):
            continue
        used.add(rel)
    for p in workdir.rglob("*"):
        if p.is_file() and p.suffix in ALWAYS and not (set(p.relative_to(workdir).parts) & SKIP_DIRS):
            used.add(p.relative_to(workdir))
    for extra in ("latexmkrc", ".latexmkrc"):
        if (workdir / extra).exists():
            used.add(Path(extra))
    return used


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(name: str) -> dict:
    src, main = PACKAGES[name]
    DIST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "src"
        shutil.copytree(src, work, ignore=shutil.ignore_patterns(*SKIP_DIRS, "*.aux", "*.log", "*.pdf.part"))
        r = latexmk(work, main)
        if r.returncode != 0:
            raise SystemExit(f"{name}: full-tree build failed\n" + "\n".join(log_problems(r.stdout + r.stderr))[:4000])
        files = sorted(read_set(work, main))
        bbl = work / main.with_suffix(".bbl")
        zips = {"overleaf": DIST / f"bayesbreak-{name}-overleaf.zip"}
        if name == "paper":
            zips["arxiv"] = DIST / "bayesbreak-paper-arxiv.zip"
        manifest = {"package": name, "main": str(main), "created_utc": datetime.now(timezone.utc).isoformat(),
                    "files": {str(f): sha(work / f) for f in files}}
        for kind, zp in zips.items():
            with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
                for f in files:
                    z.write(work / f, str(f))
                if kind == "arxiv" and bbl.exists():
                    z.write(bbl, str(main.with_suffix(".bbl")))
            # compile the zip in isolation
            check = Path(td) / f"check-{kind}"
            check.mkdir()
            with zipfile.ZipFile(zp) as z:
                z.extractall(check)
            r2 = latexmk(check, main)
            log = (check / main.with_suffix(".log")).read_text(errors="replace") if (check / main.with_suffix(".log")).exists() else ""
            probs = log_problems(log) + ([] if r2.returncode == 0 else ["latexmk exit %d" % r2.returncode])
            pages = re.findall(r"Output written on .*\((\d+) pages", r2.stdout + log)
            manifest[kind] = {"zip": str(zp.relative_to(_paths.ROOT)), "sha256": sha(zp), "n_files": len(files),
                              "compiles": not probs, "problems": probs[:20], "pages": int(pages[-1]) if pages else None}
            print(f"{name} {kind}: {len(files)} files, compiles={not probs}, pages={manifest[kind]['pages']}")
    (DIST / f"bayesbreak-{name}-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=sorted(PACKAGES), default=None)
    args = ap.parse_args()
    ok = True
    for name in ([args.only] if args.only else list(PACKAGES)):
        m = build(name)
        ok &= all(m[k]["compiles"] for k in ("overleaf", "arxiv") if k in m)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
