# PLANS_03: repository alignment, implementation, experiments and cleanup

Owner: dev session (commits). Reports go to `docs/review/bayesbreak/step01/dev_YY/report.md`. Every new experiment is registered in `.claude/skills/bayesbreak-release-audit/protocols/experiments.json` and `references/experiment_protocols.md` **before** it runs; artifacts go to `results/supplemental/<ID>/<config_sha>/` with `manifest.json` containing `parent_artifact`, `reason`, git SHA, source hashes and seeds. Confirmatory artifacts are never edited.

Tracks as in PLANS_01 (A, B1, B2).

---

## R0. Unblock (Track A)

| ID | Work | Files | Acceptance |
|---|---|---|---|
| R0.1 | **Path migration** after the manuscript restructure. Introduce one source of truth for manuscript roots (`scripts/_paths.py`, imported by tests and scripts): `PAPER = docs/manuscripts/bayesbreak-paper`, `BOOK = docs/manuscripts/bayesbreak-book`, `PAPER_SHARED`, `BOOK_SHARED`. Replace every `docs/manuscripts/paper/` and `docs/manuscripts/shared/` reference. | `tests/test_current_manuscript_assets.py`, `tests/test_result_schema.py`, `tests/test_annotations.py`, `tests/test_verification_notebooks.py`, `scripts/figures/validate_inventory.py`, `scripts/figures/render.py`, `scripts/generate_all_figures.py`, `scripts/make_all_artifacts.py`, `scripts/tables/*`, `.claude/skills/bayesbreak-release-audit/scripts/check_active_repository.py`, `validate_protocols.py`, `CLAUDE.md`, `.claude/README.md`, `docs/manuscripts/README.md` | `rg 'docs/manuscripts/(paper|shared)/'` empty; the 8 current failures pass; CI green on 3.10 to 3.12. |
| R0.2 | E00 canonical comparison: replace `abs diff < 1e-20` with `abs <= 1e-12 + 1e-12*|ref|` and exact equality of `passed`. | `tests/test_confirmatory_E00_oracles.py` teardown | Teardown error gone on Linux and macOS. |
| R0.3 | CI extras: second job with `ruptures` and `hypothesis` installed so comparator tests run; keep the fast job. | `.github/workflows/ci.yml`, `pyproject.toml` extras | ruptures tests not skipped in the extras job. |
| R0.4 | LaTeX CI job: TeX Live full (or with `bbm`, `algorithm2e`, `bayesnet`, `cm-super`), `make -C docs/manuscripts paper book`, upload PDFs; fail on undefined references. | new workflow | Both PDFs build on every push touching `docs/manuscripts/**`. |
| R0.5 | Agent docs (D13): `CLAUDE.md` and `.claude/README.md` point to real entry points (`bayesbreak-paper/main.tex`, `bayesbreak-book/book/main.tex`), whitelist `docs/review/` as the review workflow location, state that the AI agent must not be added as a co-author (no author name or email in these files). Remove `.claude/PHASE1_REPORT.md`, `PHASE2_EDIT_PLAN.md`, `PHASE3_EXECUTION_REPORT.md`, `PUBLICATION_READINESS_REPORT.md`, `PUBLICATION_RELEASE_PLAN.md` (git history keeps them). | as listed | `check_active_repository.py` passes with updated canonical paths. |
| R0.6 | `results/README.md` rewritten: what exists (E00 to E10 confirmatory, supplemental), naming, immutability, replay and corrective-run policy (D6). `.claude/CURRENT_WORK.md` and `RESULT_POLICY.md` updated with S0 and S1 findings and the new runs. | as listed | No statement contradicts the artifact tree. |

## R1. Correctness fixes (Track A)

| ID | Work | Tests | Acceptance |
|---|---|---|---|
| R1.1 | **EP site normaliser.** In `families/logistic_normal/_ep.py::_pass_parallel` set `log c_i = log Zhat_i + 0.5(log v_cav - log v_tilt) + 0.5(m_cav^2/v_cav - m_tilt^2/v_tilt)`. With damping, recompute `log c_i` for the damped site parameters after convergence (one undamped normaliser evaluation from the final cavities) so the evidence matches the returned sites. Keep warm-start path consistent. | Replace `tests/test_families.py:271` (`gap < 5.0`) by a grid test: `p in {0.05,0.2,0.5,0.8,0.95}`, `B in {1,2,8,32,128}`, `rho2 in {1,4}`, `|EP - dense quadrature| <= 0.05` nats; warm-start sweep equals cold start within `1e-6`; port `evidence/ep_site_normaliser_check.py` into the test. | Test grid passes; E06-R (R3.4) can run. |
| R1.2 | **No silent simulation.** Loaders gain `allow_simulated: bool = False`; on download or parse failure they raise `RealDataUnavailable`; `simulated=True` stays explicit. Bundles carry `source`, `sha256` of the raw file, URL and retrieval timestamp. Vendor the three small raw files under `data/raw/` with licence notes and SHA-256 (well-log; `ecp` ACGH; methylKit `test1.myCpG`) after a licence check, so runs do not depend on the network. Figure and experiment scripts assert `source == "downloaded"` (or `"vendored"`) for real-data IDs. | Network-disabled test: each loader raises unless `simulated=True`; vendored file hash test. | No real-data run can render simulated data. |
| R1.3 | **Gap-based Poisson hazard** (T5, D9). `build_log_prior_table` takes observation coordinates `x` in addition to `u`; mode `poisson` integrates over `(x_j, x_{j+1}]`; old behaviour kept as mode `poisson-cell` with a docstring that defines it. Same change in `log_boundary_hazard` and `partition_log_prior`. | `evidence/poisson_hazard_interval_check.py` turned into a test (only the gap cut changes); equal spacing gives identical tables for both modes; enumeration oracle for small `n`. | Library matches the corrected manuscript statement. |
| R1.4 | **Comparator supplemental.** Rewrite `scripts/supplemental_e09_ruptures_baselines.py`: read BayesBreak MAP boundaries from the E09-R artifact (fail if missing instead of comparing to `[]`); ruptures with `jump=1`, `min_size` equal to the BayesBreak minimum segment length; declared penalty grid (BIC, MBIC) and count-matched Dynp/BinSeg; store every boundary set; F1 at `tau in {0,3,10}` and Hausdorff distance. New artifact supersedes `1aa2500bdfe56fb9`. | Unit test: empty reference raises. | No agreement value computed against an empty set. |
| R1.5 | **Count-prior defaults** (D10). Add named prior `geometric_0.25` (`p(k) propto 4^{-(k-1)}`); replace the lambda copies in `scripts/run_e01..e05_*.py`, `run_e09_real_data.py` by `resolve_prior_k("geometric_0.25")`. Recommended default handling (PR-9): keep the shipped default `geometric_0.5` (no silent behaviour change for users) and fix the contradicting docstring in `base.py:92` and the uniform fallback in `dp._resolve_log_p_k` so that library and docs agree; the paper names the prior it used. | Equivalence test `exp(-log(4)(k-1)) == 0.25**(k-1)` to `1e-15`; default-prior test updated. | One default, documented in docstrings, README and paper. |
| R1.6 | **Prediction and marginal semantics.** Keep `predict()`/`transform()` default `"error"` and keep `score()` default `"nearest"` (scikit-learn cross-validation compatibility; changing it breaks `cross_val_score`); the manuscript states both defaults exactly (PR-9). Add `boundary_marginals_mixed_` (marginalised over `k` with `p(k\|y)`), keep `boundary_marginals_` (conditional on `\khat`) with explicit docstrings; add exact window-event probabilities `P(at least one boundary in [h-tau, h+tau] \| y)` via block-cover sums (one minus the probability that a single segment covers the window), not sums of marginals; README attribute table fixed. | Mixed marginals and window events equal enumeration for small `n`; sum of conditional marginals equals `\khat - 1`. | Names match manuscript definitions. |
| R1.7 | **Constrained normaliser test.** For small `n` and minimum lengths `{1,2,3}`, `compute_log_C_k` with a 0/1 cohesion table equals the brute-force count of admissible partitions; fitted evidence equals enumeration under the constraint. | new test | Justifies T6 and M1.11. |
| R1.8 | **Provenance pointers.** Check column-wise equality of E02 `a64d0fde6f74fd39` and `621e2f1812b22ffa` for every column used in the paper; if equal, re-point `tab_E02_recovery.json` and `fig_E02_recovery.json` to `621e2f...`; otherwise regenerate from the canonical one. Re-point or delete `fig_E08_data.json` (points to superseded `cc26eda02dc82357`). | inventory test | Sidecars point to canonical artifacts only. |

## R2. Features the manuscript needs (Track B1 unless noted)

| ID | Work | Tests |
|---|---|---|
| R2.1 | **Second moments and posterior variance curve.** Family hook returning `E[m(theta)^2 \| block]` (Gaussian `muhat^2 + vhat`; Poisson-Gamma `a(a+1)/b^2`; Beta-Binomial and Beta-response from Beta moments or quadrature; negative Binomial per its signal choice). `dp.bayes_curve_moments(order=2)` fixed-`k` and mixed over `k`; estimator attributes `bayes_curve_mean_`, `bayes_curve_sd_`. | Enumeration oracle for small `n`, every family. |
| R2.2 | **Methylation counts path.** Loader returns `numCs = round(coverage * freqC / 100)`, `coverage`, chromosome and position; no clipping for count models. Binomial fit with trials = coverage on genomic coordinates; design-aware prior (cohesion and gap hazard) configured in the predeclared E09-X protocol. | Parser test on the vendored file; round-trip of counts. |
| R2.3 | **Gaussian with unknown segment variance (Normal-Inverse-Gamma)** (D1). Closed-form block evidence (Student-t), known precision multipliers `w_i`, EB hyperparameters, first and second moments, Student-t predictive. | 2-D quadrature oracle; reduces to known-variance case as the inverse-gamma concentrates. |
| R2.4 | **Beta-Binomial-mean family** (D1). Per-CpG overdispersion `y_r \| mu ~ BetaBin(N_r, phi mu, phi(1-mu))`, segment prior `mu ~ Beta(a0,b0)`, block evidence by 1-D quadrature reusing the Beta-response machinery. `phi` by type-II maximum likelihood over a declared grid (5 to 7 values) using the full DP evidence `p(y \| phi)`, because a moment estimator needs a segmentation it does not have (PR-7); report the evidence profile. | Quadrature-vs-Monte-Carlo oracle; `phi -> infinity` recovers Binomial; evidence profile test on simulated overdispersed data recovers the generating `phi` grid point. |
| R2.5 | **Vectorised recursions** (B2). Forward, backward and Bayes curve with the inner reduction over `h` broadcast per `k` (and per `i` for the curve), `-inf`-safe log-sum-exp, chunking to bound memory; optional numba path behind an extra. Old implementation kept as `reference=True` for tests. | Equality with the reference to `1e-12` on random tables incl. `-inf` blocks; property tests. |
| R2.6 | **Error certificate** (T4). `dp.max_path_error(eps_table, k_max, log_g_table)` returning `E_k` for all `k`; nonconjugate estimators accept an optional per-block reference to compute `eps_ij`. | Enumeration oracle. |
| R2.7 | **Manuscript statement checks.** Tests for T1 (identity (a), (b) and inequality (c) on random `w`, `M_s`, `pi`), T3 (one-sided bounds on random tables), T2 (KL identity by Monte Carlo on Gaussian blocks), T6 (via R1.7). | as stated |

## R3. Experiments (register first; Track noted per row)

| ID | Type | Design | Outputs | Acceptance | Unlocks | Track |
|---|---|---|---|---|---|---|
| R3.1 E01-R | replay | E01 config and seeds unchanged, runner now tracked and hashed. | Per-position boundary-event probabilities (mixed and conditional) per replicate (compressed `npz`), exact window-event probabilities for `tau in {2,5}` (R1.6), per-cell histograms on 200 logit bins. | Every column of `metrics.csv` reproduces `1e84a2673bc5b214` to `1e-12` relative, run in the `uv.lock` environment (PR-4). | F-3, M4.3 | B1 |
| R3.2 E03-P | corrective | E03 cells with **common random numbers**: one dataset per replicate analysed under all priors; add prior E = corrected Poisson gap hazard (R1.3) with intensity fixed before the run so that the prior expected number of changes over the design equals `k*-1` (PR-8). | Paired per-replicate metrics; window mass `±3`. | Protocol text matches execution; deviation of original E03 documented. | F-6, M2.3 | B1 |
| R3.3 E04-R | replay + metrics | E04 config and seeds unchanged. | Pooled and independent MAP boundaries, `p(k\|y)`; metrics: pooled vs own truth, pooled vs union, independent, known-group oracle (the partial-sharing baseline promised in the protocol). | Existing metric columns reproduce `0d135a601bdf32b1` to `1e-12` relative (`uv.lock` environment). | F-7, M4.7 | B1 |
| R3.4 E06-R | corrective | E06 design unchanged; EP after R1.1. | All columns; fidelity metrics vs quadrature reference (TV on `p(k\|y)`, sup-norm of marginal differences, MAP agreement); JJ one-sided check `lhat <= l` per block; certificate `E_k` if R2.6. | Quadrature, Laplace and JJ columns reproduce `9739f69c790aae6f` to `1e-12` relative in the `uv.lock` environment (PR-4); otherwise investigate before superseding. | F-9, M1.4, T3, T4 | A |
| R3.5 E08-M | new | Held-out prediction for **all three real datasets** (PR-2): ten interior blocks per dataset, endpoints retained, training-only conditioning, `extrapolation="error"`, every model declared in E09-X scored on identical splits; randomised PIT for count models. Also export the existing synthetic E08 summaries to a table. | Per-split scores, paired model differences. | All real-data prediction numbers from this artifact; it is the cross-model comparison rule for E09-X. | F-R4, F-12, M1.3, M2.4 | B1 |
| R3.10 E09-C | new (D16) | R baselines on the real datasets in a conda environment (`r-base`, Bioconductor `DNAcopy` for CBS, `stepR` for SMUCE, `changepoint` for PELT reference): declared parameters, outputs stored, agreement with BayesBreak MAP and between baselines. | Boundary sets, runtimes. | Removes the "R baselines unavailable" limitation (`.claude/CURRENT_WORK.md`). | M2.4 | B1 |
| R3.6 E09-R | corrective rerun | E09 configurations unchanged (same models, priors, `k_max` ladders, `min_seg`), real-data guard on, plus extended `k_max` ladders for truncated cells (methylation, pooled CGH) until `P(k_max\|y) < 0.01` or a declared ceiling (`k_max <= n/4`); a fit still truncated at the ceiling is reported as truncated. | Full outputs: MAP boundaries, `p(k\|y)`, mixed and conditional marginals, Bayes mean and sd, hyperparameters, timings. | The `0f5281c46ee8976e` manifest records no raw-data hashes (only `real_data_ok: true`), so reproduction of its summary numbers to `1e-12` relative (`uv.lock` environment) is the only link to the old run; any mismatch is investigated as a possible data-version change before E09-R supersedes it (PR-17). E09-R records raw SHA-256 for every file. | F-R1 to F-R3, M1.1, R1.4 | A |
| R3.7 E09-X | new (D1) | Predeclared model sets, written into `experiments.json` before any fit (PR-2). Well-log: Gaussian known variance (E09-R) vs NIG. CGH subject 0: known precision vs `sigma^2` inflation `{1,2,4}` vs NIG. Pooled CGH: pooled MAP vs union of per-subject MAPs (D3). Methylation: Binomial counts on genomic coordinates with index-uniform and design-aware priors (primary), Beta-Binomial (type-II ML `phi`), Beta response (previous model). Comparison: evidence only within one observation model and prior family; across observation models by E08-M held-out log score. Every declared model is reported, including those that look worse. | As E09-R. | Model set and comparison rule fixed before the run; no model added after seeing results without a new registered ID. | F-R1 to F-R3, M2.4 | B1 |
| R3.8 E10-R | supplemental | E10 grid plus `n in {4096, 8192}` with the vectorised implementation; same hardware notes. | Timings and memory for both implementations. | Reference implementation timings at original grid within run-to-run noise of `bece422c9d90093f`. | F-11 | B2 |
| R3.9 TOY-S3 | new | Exact enumeration toy for schematic S3: Gaussian, `n` about 24, seed search with the predeclared criterion "first seed where coordinatewise modes, joint MAP and the posterior mean step locations differ". | Enumerated posterior, three summaries. | DP equals enumeration. | S3 | B1 |

Cost notes: the existing implementation does `Theta(k_max n^2)` arithmetic with `O(k_max n)` Python iterations. Well-log (`n=4050`, `k_max=100`) and methylation ladders to several hundred are feasible on the M4 Pro; peak memory is dominated by `(n+1)^2` float64 tables (about 131 MB each at `n=4050`). Record wall time per cell in the run log; if E09-R ladders exceed the declared budget, R2.5 moves into Track A.

## R4. Figure, table and number pipeline (Track A)

| ID | Work | Acceptance |
|---|---|---|
| R4.1 | Rewrite `scripts/figures/_style.py` per PLANS_02 G1 to G9; migrate every figure script. | Style proof set reviewed (PLANS_02 execution order 1). |
| R4.2 | **One generated copy.** Figures and tables generated into a single staging tree, then synced by script into `bayesbreak-paper/shared/` and `bayesbreak-book/shared/` (each Overleaf project stays self-contained) and `docs/assets/figures/`; remove `bayesbreak-paper/figures/` duplicate or make it the only paper path. Sync script verifies hashes. | One hash per figure across all copies. |
| R4.3 | **Results macros.** `scripts/tables/build_results_macros.py` reads artifacts and writes `shared/generated/results_macros.tex` (both packages); each macro carries a comment with artifact SHA and column. `scripts/tables/check_manuscript_numbers.py` scans result-bearing `.tex` for numeric literals outside an allowlist. | Zero unexplained literals (PLANS_01 M0.2). |
| R4.4 | **Provenance gate.** Sidecar schema per PLANS_02 G8; `validate_inventory.py` fails on missing fields, non-canonical artifacts, `UNVERIFIED`, or simulated sources for real-data figures. | Gate in CI. |
| R4.5 | Generated result tables (booktabs, `siunitx`), one script per table, reading artifacts only. | Tables identical across paper and book. |
| R4.6 | Packaging: `scripts/package_manuscripts.py` builds Overleaf and arXiv zips containing only referenced files, compiles each zip in a temporary directory, writes a manifest. | Zips compile in isolation. |

## R5. Cleanup and alignment (Track A unless noted)

| ID | Work |
|---|---|
| R5.1 | Remove retired assets after D8 (old figures `fig2`, `fig3`, `fig4*`, `fig5`, `fig8_spx`, `figA1` to `figA5`, `fig_latent_template_stress`, `fig_cgh_probe_agreement`, old tables `table1` to `table4`, `tab_family_result`, `evaluation-plan.tex`, `planned-results.tex`), unused TikZ sources listed in PLANS_02, duplicate `shared/brand` vs `shared/saim/brand` trees once includes are unified. |
| R5.2 | API wording: `BayesBreakMixtureClassifier` docstring states the finite-template score-clustering MM criterion and T1; optional alias `BayesBreakTemplateClustering` (no rename without a deprecation cycle). |
| R5.3 | Docs site and README: abstract regenerated from the paper; results table from the artifact registry; tutorials that touch real data use the vendored files and fail loudly otherwise. |
| R5.4 | `scripts/` hygiene: one-off `diag_*.py` scripts either documented in `docs/development.md` or removed; runners share a common CLI and manifest writer. |
| R5.5 | Release: version bump (2.2.0), `CHANGELOG.md`, `CITATION.cff`, `.zenodo.json`, tag; PyPI and conda recipe updated; the manuscript cites the matching Zenodo version. |

## R6. Registry and alignment matrix (Track A)

| ID | Work |
|---|---|
| R6.1 | `results/registry.yaml`: every manuscript element (figure, table, macro group) → artifact SHA → generating script → status. Drives S8 and the artifact appendix. |
| R6.2 | Alignment check script: every `\label{fig:*}` and `\label{tab:*}` in both packages appears in the registry; every registry entry appears in at least one package. |

### Alignment matrix (initial, to be completed in R6.1)

| Manuscript element | Current source | Target source | Item |
|---|---|---|---|
| Gaussian worked example + table | script output, no artifact | small archived artifact | F-1 |
| E00 text | `03a4d1c38bfe08c1` | unchanged | none |
| E01 table, recovery figure | `1e84a2673bc5b214` | unchanged | F-4 |
| E01 calibration figure and diagnostics | `1e84a2673bc5b214` (summaries only) | E01-R | F-3 |
| E02 table and figure | `a64d0fde6f74fd39` (non-canonical pointer) | `621e2f1812b22ffa` | R1.8, F-5 |
| E03 figure and table | `e0d11782dcbd95ff` (unpaired) | E03-P primary, original in appendix | F-6 |
| E04 figure and table | `0d135a601bdf32b1` | E04-R | F-7 |
| E05 figure and table | `d33f1c5e067d38ff` | unchanged | F-8 |
| Stress study text and figure | none (E05 extract) | removed | M1.2 |
| E06 figure, table, statements | `9739f69c790aae6f` (defective EP) | E06-R | F-9 |
| E07 figure and table | `a038ac8e7e4a17b9` | unchanged | F-10 |
| E08 synthetic | `a23d9fe92c02724c` (unreported) | same, new table | F-12 |
| Methylation held-out | none | E08-M | F-R4 |
| E10 figure and table | `bece422c9d90093f` | unchanged (+E10-R if B2) | F-11 |
| Real-data summary table | `0f5281c46ee8976e` | E09-R (+E09-X) | M1.1 |
| Real-data figures | simulated analogues | E09-R/X | F-R1 to F-R3 |
| Comparator agreement | `1aa2500bdfe56fb9` (empty reference) | new supplemental (R1.4) | M1.5 |
| Boundary marginals supplemental | `dc8432589c3fa528` | regenerated inside E09-R | E09-R |

## Order of work (critical path)

R0 → R1.1, R1.2, R1.4, R1.8 → E06-R, E09-R → R4.1 to R4.4 → Track A manuscript items → (B1) R1.3, R1.5 to R1.7, R2.1, R2.2, R2.7 → E01-R, E03-P, E04-R, TOY-S3 → (D1) R2.3, R2.4 → E09-X, E08-M, E09-C (D16) → B1 manuscript items → (B2) R2.5, R2.6, E10-R.

Operational note: removing files (`.claude/PHASE*.md`, retired assets) and ordinary `git` operations on the user's machine need deletion permission for the repository folder; request it once at the start of R0.5 (PR-12).
