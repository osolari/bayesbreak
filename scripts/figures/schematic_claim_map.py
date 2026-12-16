"""Generate the claim-to-evidence map (schematic S8): a contribution-by-study matrix.

The contributions, the statements that carry them and the studies that check
them are listed once here. Studies are printed by name and section; their
experiment identifiers stay internal and must exist in
``.claude/skills/bayesbreak-release-audit/protocols/experiments.json``. Output (TikZ, mirrored to the book):
``shared/figures/tikz/generated/claim_evidence_map.tex``.

Usage::

    python scripts/figures/schematic_claim_map.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402

REGISTRY = _paths.ROOT / ".claude/skills/bayesbreak-release-audit/protocols/experiments.json"
OUT = _paths.PAPER / "shared" / "figures" / "tikz" / "generated" / "claim_evidence_map.tex"
OUT_BOOK = _paths.PAPER / "shared" / "figures" / "tikz" / "generated" / "claim_evidence_map_named.tex"

# Short names used in the label-free variant (the book numbers its statements differently).
NAMES = {
    "thm:block-integration": "block integration", "prop:gaussian-family": "Gaussian", "prop:poisson-family": "Poisson",
    "prop:binomial-family": "Binomial", "prop:beta-response-family": "Beta response",
    "thm:sum-product": "sum-product", "thm:map-correctness-paper": "max-sum", "prop:block-cover": "block cover",
    "prop:window-events": "window events", "prop:three-modes": "three summaries", "prop:complexity-paper": "complexity",
    "thm:local-prior-paper": "local prior factors", "prop:poisson-gap-hazard": "Poisson gap hazard",
    "prop:bayes-factor-priors": "Bayes factors between priors", "thm:pooling-paper": "exact pooling",
    "thm:shared-consistency-paper": "shared-boundary consistency", "thm:template-monotonicity-paper": "monotone ascent",
    "prop:label-symmetry-paper": "label symmetry", "prop:score-mixture": "criterion as mixture likelihood",
    "thm:stability-paper": "stability", "cor:one-sided-errors": "one-sided errors", "prop:error-certificate": "certificate",
    "prop:predictive-paper": "segment predictive", "prop:joint-predictive-paper": "joint predictive",
}

# Studies as the reader sees them: name, section label and kind of evidence. The
# experiment identifiers are internal (registry, run directories) and are never
# printed; every identifier used below must exist in the registry.
STUDIES = {
    "E00": ("exactness", r"\S\ref*{sec:e00}", "exact"),
    "EX-1": ("worked example", r"\S\ref*{sec:e00}", "exact"),
    "TOY-S3": ("three summaries", r"Fig.~\ref*{fig:decision-toy}", "exact"),
    "E01-R": ("calibration and recovery", r"\S\ref*{sec:e01}", "sim"),
    "E02": ("observation families", r"\S\ref*{sec:e02}", "sim"),
    "E03-P": ("irregular designs", r"\S\ref*{sec:e03}", "sim"),
    "E04-R": ("shared changepoints", r"\S\ref*{sec:e04}", "sim"),
    "E05": ("latent templates", r"\S\ref*{sec:e05}", "sim"),
    "E06-R": ("nonconjugate blocks", r"\S\ref*{sec:e06}", "sim"),
    "E07": ("misspecification", r"\S\ref*{sec:e07}", "sim"),
    "E08": ("prediction", r"\S\ref*{sec:e08}", "sim"),
    "E09-R": ("real data", r"\S\ref*{sec:e09}", "real"),
    "E09-X": ("declared model sets", r"\S\ref*{sec:e09}", "real"),
    "E08-M": ("held-out prediction", r"\S\ref*{sec:e09}", "real"),
    "E09-C": ("other methods", r"\S\ref*{sec:e09}", "real"),
    "E10-V": ("time and memory", r"\S\ref*{sec:e10}", "time"),
}

# (short title, statements, studies). Statements are LaTeX labels.
CONTRIBUTIONS = [
    ("Segment integrals", ["thm:block-integration", "prop:gaussian-family", "prop:poisson-family",
                           "prop:binomial-family", "prop:beta-response-family"], ["E00", "E02"]),
    ("Exact partition inference", ["thm:sum-product", "thm:map-correctness-paper", "prop:block-cover",
                                   "prop:window-events", "prop:three-modes", "prop:complexity-paper"],
     ["E00", "E01-R", "TOY-S3", "E10-V"]),
    ("Irregular designs, shared changepoints", ["thm:local-prior-paper", "prop:poisson-gap-hazard", "prop:bayes-factor-priors",
                                         "thm:pooling-paper", "thm:shared-consistency-paper"],
     ["E03-P", "E04-R"]),
    ("Groups and latent templates", ["thm:template-monotonicity-paper", "prop:label-symmetry-paper", "prop:score-mixture"],
     ["E05"]),
    ("Approximate block scores", ["thm:stability-paper", "cor:one-sided-errors", "prop:error-certificate"],
     ["E06-R"]),
    ("Scope: misspecification, prediction, real data", ["prop:predictive-paper", "prop:joint-predictive-paper"],
     ["E07", "E08", "E09-R", "E08-M", "E09-C"]),
]

COLOUR = {"exact": "bbSteel", "sim": "bbForest", "real": "bbGold", "time": "black"}
KIND_LABEL = {"exact": "exact checks", "sim": "simulation studies", "real": "real data", "time": "computation"}
KIND_ORDER = ("exact", "sim", "real", "time")


def build(named: bool) -> str:
    """Contribution-by-study matrix: one row per contribution, one column per study.

    A dot marks a study that checks the contribution, coloured by the kind of evidence;
    columns are grouped by kind (thin rules between groups) and headed by the study name
    and the section or figure that reports it. TeX sets the table, so row heights follow
    the statement lists.
    """
    reg = {e["id"] for e in json.loads(REGISTRY.read_text())["experiments"]}
    used = [sid for sid in STUDIES if any(sid in ss for _, _, ss in CONTRIBUTIONS)]
    missing = sorted(set(used) - reg)
    if missing:
        raise SystemExit(f"studies not in the registry: {missing}")
    cols = [sid for kind in KIND_ORDER for sid in used if STUDIES[sid][2] == kind]
    abbr = {"thm": "Thm.", "prop": "Prop.", "cor": "Cor.", "lem": "Lemma"}
    sep = r"!{\color{black!30}\vrule width 0.4pt}"
    spec = r">{\raggedright\arraybackslash}p{4.9cm}@{\hspace{6pt}}"
    prev = None
    for sid in cols:
        kind = STUDIES[sid][2]
        if prev is not None and kind != prev:
            spec += sep
        spec += r">{\centering\arraybackslash}p{0.42cm}"
        prev = kind
    lines = [
        "% Generated by scripts/figures/schematic_claim_map.py. Do not edit.",
        r"\providecommand{\bbdot}[1]{\tikz[baseline=-0.55ex]\fill[#1] (0,0) circle (2.4pt);}",
        r"\providecommand{\bbnodot}{\tikz[baseline=-0.55ex]\fill[black!18] (0,0) circle (0.7pt);}",
        r"\begin{minipage}{12.8cm}\centering",
        r"\begingroup\setlength{\tabcolsep}{1.6pt}\renewcommand{\arraystretch}{1.1}",
        r"\begin{tabular}{@{}" + spec + "@{}}",
        r"\toprule",
    ]
    names = [r"\footnotesize\bfseries Contribution and statements"] + [
        r"\rotatebox{90}{\scriptsize " + STUDIES[sid][0] + " (" + STUDIES[sid][1] + r")\,}" for sid in cols]
    lines.append(" & ".join(names) + r"\\")
    lines.append(r"\midrule")
    for ci, (title, stmts, studies) in enumerate(CONTRIBUTIONS, start=1):
        if named:
            refs = "; ".join(NAMES[s] for s in stmts)
        else:
            refs = ", ".join(abbr[s.split(":")[0]] + r"~\ref*{" + s + "}" for s in stmts)
        head = title if title.startswith("Scope") else f"C{ci}. {title}"
        cells = [r"{\footnotesize\bfseries " + head + r"}\newline{\scriptsize " + refs + "}"]
        for sid in cols:
            cells.append(r"\bbdot{" + COLOUR[STUDIES[sid][2]] + "}" if sid in studies else r"\bbnodot")
        lines.append(" & ".join(cells) + r"\\")
        lines.append(r"\addlinespace[4pt]" if ci < len(CONTRIBUTIONS) else r"\bottomrule")
    lines.append(r"\end{tabular}\endgroup")
    legend = r"\quad ".join(r"\bbdot{" + COLOUR[k] + r"}\,{\scriptsize " + KIND_LABEL[k] + "}" for k in KIND_ORDER
                            if any(STUDIES[s][2] == k for s in cols))
    lines.append(r"\par\smallskip" + legend + r"\end{minipage}")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(named=False))
    OUT_BOOK.write_text(build(named=True))
    print(f"wrote {OUT.relative_to(_paths.ROOT)} and the named variant")
    _paths.sync_shared()


if __name__ == "__main__":
    main()
