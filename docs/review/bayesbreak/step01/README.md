# BayesBreak review programme, step 01

Baseline: `main` at `9b89852`; arXiv v2.1.0 (arXiv:2603.14681). Goal: a corrected and strengthened replacement of the paper, a synchronised book, and a repository that regenerates every reported number and figure.

| File | Content |
|---|---|
| `REVIEW.md` | Findings with evidence: S0 integrity, S1 correctness, S2 scientific weakness, S3 presentation, repository. |
| `PLANS_01.md` | Manuscripts (paper and book): M0 to M8, incl. theory additions T1 to T6. |
| `PLANS_02.md` | Figures, tables and schematics: house standard G1 to G9, per-figure plan F-x, schematics S1 to S10. |
| `PLANS_03.md` | Repository: R0 to R6, experiments (replays, corrective runs, new runs), alignment matrix. |
| `PLANS_REVIEW.md` | Adversarial review of the three plans; amendments already applied; residual risks. |
| `evidence/` | Scripts and outputs behind S0-1, S0-5 and S1-2 (run from repo root with `PYTHONPATH=src`); `style_options.png` and its script for D4. |

## Headline

1. The paper's three real-data figures, and all four in the book, are rendered from **simulated analogue data** while captions and text describe the real datasets (loaders fall back silently). The E09 numbers in the text are real; the figures are not.
2. The **EP block evidence has a bug** (site normaliser misses its mean terms): 4 to 30 nats error at unbalanced blocks; corrected, under 0.04 nats. Every EP conclusion in E06 is an artefact.
3. "PELT vs BayesBreak F1 = 0.0" was computed against an **empty** reference set.
4. Two blocks of numbers have **no artifact** (the 400-dataset stress study; the methylation held-out scores).
5. Correctness: `k_max` printed where `k̂` is meant; the Poisson hazard integrates over the wrong interval (paper, book, library); E03 compared priors on different datasets against its protocol; methylation clipped proportions with a Beta likelihood drive the truncation at `k_max=120`.
6. The book's results chapters predate E00 to E10.
7. CI is red on `main` (stale paths after the restructure); the release check scripts fail on the same paths.

## Decision gate (one consolidated set; comment inline under each)

| ID | Decision | Options | Recommendation |
|---|---|---|---|
| D0 | How many arXiv replacements | (a) two replacements: a first one soon with only the integrity fixes (real-data figures redrawn from the real data, EP corrected, comparator sentence removed, stale text fixed; about two weeks), then a second with the strengthening (about six to eight weeks); (b) one replacement: wait and post everything together | **Adopted 2026-12-15: (b).** One replacement carrying Track A and Track B1; B2 only if it lands in time (D15). Track A items stay first in the work order and gate the release. |
| D1 | Real-data model sets for E09-X | Well-log: + NIG; CGH: + `sigma^2` inflation, + NIG; methylation: Binomial counts on genomic coordinates (primary), Beta-Binomial, Beta response (kept) | **Adopted 2026-12-14.** Needs R2.3, R2.4. |
| D2 | EP | fix and rerun (E06-R) / drop EP | Fix and rerun. |
| D3 | Pooled CGH | reframe as heterogeneity demonstration with the union analysis / replace with latent templates on CGH / drop | Reframe. |
| D4 | Figure style | "Full black box" = all four axis spines drawn in black (not only left and bottom, as in v2.1.0), ticks inward. Option A: 0.8 pt frame, one palette colour per category, legend. Option B: same box at 0.5 pt with minor ticks, an ordered steelblue ramp when the variable is ordered (`k_max`, `n`, `S`), the five palette colours kept for unordered categories, direct labels instead of legends, light grey reference guides. Sample: `evidence/style_options.png` (E10 data, both options). | **Adopted 2026-12-15: Option B** (PLANS_02 G1 to G6). |
| D5 | Book scope | full synchronisation via shared snippets and macros / reduce to theory companion citing the paper | Full synchronisation, after R4.2 and R4.3 exist. |
| D6 | Result policy | allow replays and corrective runs as new artifacts with parent links | Adopt; amend `RESULT_POLICY.md`. |
| D7 | E03 primary result | paired E03-P primary, original unpaired in appendix as a documented deviation | Adopt. |
| D8 | Pre-protocol illustrations | keep Gaussian worked example (regenerated); retire family showcase, old two-group figure, stress text | Adopt, unless an archived stress run exists outside the repo. |
| D9 | Poisson hazard | gap interval `(x_j,x_{j+1}]` (library keeps `poisson-cell`) / keep cell interval and define it as snap-to-edge | Gap interval. |
| D10 | Count prior default | keep `geometric_0.5` default and fix docs; add `geometric_0.25` / change default | Keep default, fix docs. |
| D11 | SPX | drop from the book / obtain and archive real data | Drop. |
| D12 | Title | keep / "Exact Bayesian segmentation with exponential-family segment models, irregular designs and shared changepoints" / "BayesBreak: exact Bayesian multiple-changepoint inference for exponential-family observations on irregular designs and multiple sequences" | **Adopted 2026-12-14:** "Exact Bayesian segmentation with exponential-family segment models, irregular designs and shared changepoints". |
| D13 | Agent rules | whitelist `docs/review/` in `CLAUDE.md` and `.claude/README.md`; delete `.claude/PHASE*.md` and `PUBLICATION_*.md` | Adopt. |
| D14 | Spelling | British English pass on both manuscripts / keep American | British. |
| D15 | Vectorised DP and E10-R in this release | yes (B2 promoted) / later | Later, unless E09-R ladders exceed budget. |
| D16 | R baselines (CBS, SMUCE, `changepoint`) via conda | add E09-C / keep "unavailable" | Add. |

## Ownership and file locks

| Path | Owner | Notes |
|---|---|---|
| `docs/manuscripts/**/sections`, `book/chapters`, `book/appendices`, `shared/theory/`, `shared/figures/tikz/`, `shared/components/` | report session | Prose, theorems, schematics. |
| `shared/generated/`, `shared/figures/results/`, `shared/figures/data/`, `shared/figures/defs/`, `shared/tables/**` | dev session | Generated; never hand-edited. |
| `src/`, `scripts/`, `tests/`, `results/`, `.claude/`, `.github/`, root metadata | dev session | Only the dev session commits. |
| `docs/review/bayesbreak/step01/` | report session; dev writes `dev_YY/report.md` | |

## Sizing (rough, one person)

| Work | Size |
|---|---|
| R0 unblock | 1 day |
| R1 fixes (EP, loaders, comparator, pointers) | 2 days |
| E06-R, E09-R runs and checks | 1 to 2 days (compute-bound) |
| R4 pipeline + style + regen figures | 3 days |
| Track A manuscript items | 2 to 3 days |
| B1: R2.1, R2.2, R2.7, replays, E03-P, E04-R, TOY-S3 | 4 to 5 days |
| B1: NIG, Beta-Binomial, E09-X, E08-M, E09-C | 5 to 7 days |
| B1 manuscript (restructure, theory, reporting, schematics) | 5 to 7 days |
| Book synchronisation | 4 to 6 days |
| B2 (vectorisation, certificate, E10-R) | 3 days |

## Next step

Comment on D0 to D16 and on any plan item. After alignment the dev session starts with R0 and writes `dev_01/report.md`; the report session starts with the Track A manuscript items once E06-R and E09-R artifacts exist.
