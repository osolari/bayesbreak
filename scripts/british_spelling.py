"""British spelling pass over the manuscript prose (decision D14).

Rewrites -ize/-yze word forms to -ise/-yse and a short list of other American
forms (behavior, modeling, labeled, ...) in the LaTeX sources of both
manuscripts. Code, file names, cross-reference keys, citation keys, URLs,
environment names and LaTeX size commands are left untouched.

Usage::

    python scripts/british_spelling.py            # report the changes
    python scripts/british_spelling.py --apply    # write them

The pass is idempotent. Generated trees (``shared/generated``,
``shared/tables/results``, ``shared/figures/{data,results}``) are not edited;
their generators write British forms themselves. ``shared/metadata.tex`` is
not edited (it carries published titles).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "docs" / "manuscripts"
SKIP_DIRS = ("shared/generated", "shared/tables/results", "shared/tables/data", "shared/figures/data",
             "shared/figures/results", "shared/saim")
SKIP_FILES = ("shared/metadata.tex",)

# Words whose "iz"/"yz" is part of the root, and LaTeX words.
KEEP = {
    "size", "sizes", "sized", "sizing", "oversized", "resize", "resized", "resizing", "resizebox",
    "scriptsize", "footnotesize", "normalsize", "itemize", "prize", "prizes", "seize", "seized",
    "capsize", "maize", "baize", "citizen", "citizens", "wizard", "horizon", "horizons", "horizontal",
    "horizontally", "frizzle", "blizzard", "gizmo", "ritz",
}
OTHER = {
    "behavior": "behaviour", "behaviors": "behaviours", "behavioral": "behavioural",
    "modeling": "modelling", "modeled": "modelled", "modeler": "modeller",
    "labeled": "labelled", "labeling": "labelling",
    "favor": "favour", "favors": "favours", "favored": "favoured", "favorable": "favourable",
    "centered": "centred",
    "analog": "analogue", "analogs": "analogues",
    "catalog": "catalogue", "catalogs": "catalogues",
    "neighbor": "neighbour", "neighbors": "neighbours", "neighboring": "neighbouring",
    "neighborhood": "neighbourhood",
    "gray": "grey",
    "color": "colour", "colors": "colours", "colored": "coloured", "coloring": "colouring",
    "program": None,  # left as is: computer program
}
IZE = re.compile(r"^([A-Za-z]+?)(iz|yz)(e|es|ed|er|ers|ing|ation|ations|able|ability|ational)$")

# Regions that must not change: commands with key or code arguments, verbatim, URLs, math names.
PROTECT = re.compile(
    r"\\(?:label|ref|eqref|autoref|cref|Cref|pageref|nameref|cite|citep|citet|citealp|citeauthor|citeyear|"
    r"input|include|includegraphics|includepdf|url|href|texttt|path|verb|lstinline|begin|end|usepackage|"
    r"RequirePackage|documentclass|bibliography|bibliographystyle|newenvironment|renewenvironment|"
    r"definecolor|colorlet|color|textcolor|pagecolor|setlength|addtolength|hypersetup|graphicspath|"
    r"newcommand|renewcommand|providecommand|DeclareMathOperator|operatorname|mathrm|text)"
    r"\*?(?:\[[^\]]*\])?\{[^{}]*\}"
    r"|\\[A-Za-z@]+"  # any control word
    r"|\[[^\]\n]*(?:=|anchor|draw|fill)[^\]\n]*\]"  # TikZ/graphicx option lists
)
WORD = re.compile(r"[A-Za-z]+")


def convert_word(w: str) -> str:
    lw = w.lower()
    if lw in KEEP:
        return w
    new = None
    if lw in OTHER:
        new = OTHER[lw]
    else:
        m = IZE.match(lw)
        if m:
            stem, zz, suf = m.groups()
            new = stem + ("is" if zz == "iz" else "ys") + suf
    if not new:
        return w
    if w.isupper():
        return new.upper()
    if w[0].isupper():
        return new[0].upper() + new[1:]
    return new


def convert_text(text: str) -> tuple[str, list[tuple[str, str]]]:
    changes: list[tuple[str, str]] = []
    out = []
    pos = 0

    def conv_plain(s: str) -> str:
        def rep(m):
            w = m.group(0)
            n = convert_word(w)
            if n != w:
                changes.append((w, n))
            return n
        return WORD.sub(rep, s)

    # \text{...} and \mathrm{...} keep their argument protected only when it is a single
    # identifier; prose inside \emph{} or \textbf{} is converted (not in PROTECT).
    for m in PROTECT.finditer(text):
        out.append(conv_plain(text[pos:m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(conv_plain(text[pos:]))
    return "".join(out), changes


# Prose only: sections, chapters, shared statements, captions and schematic labels.
PROSE = ("sections", "book", "main.tex", "shared/results", "shared/theory", "shared/figures/defs",
         "shared/tables/defs", "shared/figures/tikz", "shared/components/theory-refs.tex")


def files() -> list[Path]:
    fs = []
    for pkg in ("bayesbreak-paper", "bayesbreak-book"):
        for f in sorted((MAN / pkg).rglob("*.tex")):
            rel = f.relative_to(MAN / pkg).as_posix()
            if any(rel.startswith(d) for d in SKIP_DIRS) or rel in SKIP_FILES:
                continue
            if not any(rel == d or rel.startswith(d + "/") for d in PROSE):
                continue
            fs.append(f)
    return fs


def main() -> int:
    apply = "--apply" in sys.argv
    total = {}
    for f in files():
        t = f.read_text()
        new, ch = convert_text(t)
        for a, b in ch:
            total[(a, b)] = total.get((a, b), 0) + 1
        if ch and apply:
            f.write_text(new)
    for (a, b), c in sorted(total.items(), key=lambda kv: -kv[1]):
        print(f"{c:4d}  {a} -> {b}")
    print(f"{sum(total.values())} replacements{' written' if apply else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
