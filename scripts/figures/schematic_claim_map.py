"""Generate the claim-to-evidence map (schematic S8).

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


def build(named: bool) -> str:
    """A table (contribution, statements, study chips); TeX wraps the chips itself."""
    reg = {e["id"] for e in json.loads(REGISTRY.read_text())["experiments"]}
    missing = sorted({s for _, _, ss in CONTRIBUTIONS for s in ss} - reg)
    if missing:
        raise SystemExit(f"studies not in the registry: {missing}")
    abbr = {"thm": "Thm.", "prop": "Prop.", "cor": "Cor.", "lem": "Lemma"}
    lines = [
        "% Generated by scripts/figures/schematic_claim_map.py. Do not edit.",
        r"\providecommand{\bbchip}[2]{{\setlength{\fboxsep}{1.4pt}\setlength{\fboxrule}{0.45pt}"
        r"\fcolorbox{#1}{#1!14}{\scriptsize\strut #2}}}",
        r"\begin{minipage}{15.9cm}\begingroup\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash\footnotesize\bfseries}p{3.0cm}"
        r">{\raggedright\arraybackslash\scriptsize}p{4.5cm}>{\raggedright\arraybackslash}p{7.4cm}@{}}",
        r"\toprule",
        r"\normalfont\footnotesize\bfseries Contribution & \normalfont\footnotesize\bfseries Statements & "
        r"\footnotesize\bfseries Studies (section)\\",
        r"\midrule",
    ]
    for ci, (title, stmts, studies) in enumerate(CONTRIBUTIONS, start=1):
        if named:
            refs = "; ".join(NAMES[s] for s in stmts)
        else:
            refs = ", ".join(abbr[s.split(":")[0]] + r"~\ref*{" + s + "}" for s in stmts)
        head = title if title.startswith("Scope") else f"C{ci}. {title}"
        chips = r"\hspace{0.5mm}".join(
            rf"\mbox{{\bbchip{{{COLOUR[STUDIES[sid][2]]}}}{{{STUDIES[sid][0]} {STUDIES[sid][1]}}}}}" + r"\allowbreak"
            for sid in studies)
        lines.append(rf"{head} & {refs} & {chips}\\")
        lines.append(r"\addlinespace[3pt]" if ci < len(CONTRIBUTIONS) else r"\bottomrule")
    lines.append(r"\end{tabular}\endgroup")
    legend = r"\quad ".join(rf"\bbchip{{{c}}}{{\phantom{{x}}}}~{{\scriptsize {lab}}}" for c, lab in
                            (("bbSteel", "exact check"), ("bbForest", "simulation"), ("bbGold", "real data"),
                             ("black", "computation")))
    lines.append(r"\par\smallskip{\raggedright " + legend + r"\par}\end{minipage}")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(named=False))
    OUT_BOOK.write_text(build(named=True))
    print(f"wrote {OUT.relative_to(_paths.ROOT)} and the named variant")
    _paths.sync_shared()


if __name__ == "__main__":
    main()
