# Step 01 review: manuscripts (paper and book), figures, repository

Baseline: repo `main` at `9b89852`, arXiv v2.1.0 (arXiv:2603.14681, PDF `docs/manuscripts/bayesbreak-paper/outputs/bayesbreak-paper-v2.1.0-2026-10-27.pdf`).
Builds used for this review: paper 74 pp, book 118 pp (TeX Live 2023; local stub for `bbm.sty`, microtype expansion off for the book because `T1`+`cmss` needs `cm-super`; neither stub is proposed for the repo).
Severity: **S0** integrity (published content misrepresents what was computed), **S1** correctness (mathematics, code or statistics wrong), **S2** scientific weakness (valid but weak, overclaimed or misleading), **S3** presentation.
Evidence scripts: `evidence/` (run from repo root with `PYTHONPATH=src`).

---

## 0. What the work is (as understood)

Two-layer design. Layer 1 turns each candidate block `(i,j]` into an integrated segment score `log A_ij` (closed form for regular exponential families with conjugate priors via prefix sufficient statistics; 1-D quadrature for Beta responses; Laplace/JJ/EP/quadrature for logistic-normal). Layer 2 sums or maximises over ordered partitions with local prior factors `gamma(i,j) = c(i,j) h(j)^{1[j<n]}`, normalised per `k` by `C_k`.

Returned objects: `p(y|k)`, `p(k|y)`, ordered changepoint marginals, boundary-event marginals, block-cover posterior moments (Bayes curve), conditional joint MAP by max-sum. Extensions: design-aware cohesion and hazard (irregular `x`), exact pooling under a common partition (sum of per-sequence log scores), known groups, a finite latent-template score-clustering criterion with MM ascent, and a uniform error-propagation bound for approximate block scores (`(k+k')eps` count odds, `2k eps` boundary odds).

Theorem inventory: paper has 27 theorem-like statements, book 28; the two sets differ (crosswalk in PLANS_01 M7.1).

The mathematics of Layer 2 is sound and the E00 oracle (380/380 checks, max error 1.07e-14) supports the implementation of the exact recursions. The problems are concentrated in (a) what the published figures actually show, (b) three implementation defects that propagate into reported conclusions, (c) results reporting and structure, (d) a book that was never synchronised with E00 to E10.

---

## 1. S0: integrity

| ID | Finding | Evidence | Consequence |
|---|---|---|---|
| S0-1 | **All three real-data figures in the paper are simulated stand-ins captioned as real analyses.** Well-log figure shows `n=507, k=11`; CGH figure shows one clean synthetic sequence `n=1100, k=7` (not 43 subjects, not shared-boundary); methylation figure shows `n=600, k=5` synthetic plateaux. Text beside them reports E09 real numbers (`n=4050, k̂=83`; CGH subject 0 `k̂=71`; methylation 1904 CpGs truncated at 120). | `shared/figures/results/fig6_welllog.json`, `fig7_cgh.json`, `fig9_methylation.json`: `"source": "simulated", "status": "PLANNED"` (`evidence/figure_provenance_check.out.txt`). Paper inputs at `sections/09-results.tex:257,268,278`. | Public v2.1.0 shows synthetic data as real-data results. Must be corrected in the replacement and stated in the arXiv comments. |
| S0-2 | Root cause of S0-1: every dataset loader **silently falls back to a simulated analogue** when download or parse fails, and the figure scripts render whatever comes back. | `src/bayesbreak/datasets/welllog.py:88-89`, `cgh.py:167-168`, `methylation.py:202-203`, `spx.py:64,69`. | Any rerun on a machine without network repeats S0-1. |
| S0-3 | Book chapter 14 states "The four case studies are real executed BayesBreak fits with archived data hashes"; all four figures (incl. SPX) are simulated; numbers in the text (`k̂=23`, log evidence `-4989.28`) do not match the figure sidecars (`k=11`). SPX is excluded from E09 in the paper but presented as real in the book. | `book/chapters/14-real-data.tex:5-20`, `fig8_spx.json` `source: simulated`. | Same as S0-1, in the book. |
| S0-4 | **Unarchived numbers presented as results.** (a) "Stress study, 400 seeded datasets, eight cells, accuracy 0.9742, ARI 0.9183, 1,200 restarts": no artifact; the figure placed under that text (`fig_latent_template_stress`) is an extract of E05 (18-cell grid), not an 8-cell stress study. (b) Methylation held-out scores (`-23605.67`, `-15.53`, `[-23.14,-7.92]`, stability `0.879`) are attributed to E08 `a23d9fe92c02724c`, which contains only 8 synthetic cells (4 families); the figure sidecar says `provenance_status: UNVERIFIED`. | `09-results.tex:90-92,281-283`; `shared/figures/data/fig_latent_template_stress.json`; `fig_methylation_heldout.json`; `results/confirmatory/E08_posterior_prediction/a23d9fe92c02724c/metrics.json` (no methylation key). | Remove or re-derive from an archived run. |
| S0-5 | **EP conclusions are an implementation artefact.** The parallel-EP site normaliser omits the mean terms `0.5(m_cav^2/v_cav - m_tilt^2/v_tilt)`. Repo EP error vs dense quadrature: 4.1 to 30.0 nats at `p in {0.05,0.95}`, ~0.5 nats at `p=0.5`; with the complete normaliser the same scheme is within 0.031 nats everywhere. The paper reports EP max error 30.001, "89 of 100 MAP mismatches", "not uniformly bounded", and the book and E06 artefacts rank EP last. | `src/bayesbreak/families/logistic_normal/_ep.py:64-68`; `evidence/ep_site_normaliser_check.out.txt`; `09-results.tex:126-159,297`. Test that should have caught it allows 5 nats: `tests/test_families.py:271`. | E06 EP column, Table/Figure E06 EP panels and all EP statements must be redone (E06-R). |
| S0-6 | **"F1@3 between PELT and BayesBreak was 0.0" is an artefact.** The supplemental run never had BayesBreak boundaries: `bayesbreak_boundaries: []` and `bayesbreak_boundaries_available: False`, so every agreement score is 0 by construction. ruptures was also run with its default `jump=5` (all breakpoints are multiples of 5). | `results/supplemental/E09_ruptures_baselines/1aa2500bdfe56fb9/metrics.json`; `scripts/supplemental_e09_ruptures_baselines.py:249-353,495-499`; `09-results.tex:255`. | Remove the statement; recompute with stored MAP boundaries and `jump=1`. |

## 2. S1: correctness

| ID | Finding | Evidence | Fix direction |
|---|---|---|---|
| S1-1 | `k_{\max}` used where the selected count `k̂` is meant ("selected `k_max=83` segments with `k_max=82` internal changepoints", `k_max=61`, `56`, `25`, `37`, `71`, `P(b_i=1\|y,k_max=71)`, "sum = `k_max-1` = 70"). | `09-results.tex:249-264` | Introduce `\khat` macro; replace. |
| S1-2 | **Poisson boundary-hazard interval.** Paper, book and library integrate the intensity over `(u_{j-1},u_j]` (the cell of `x_j`) for the cut between `x_j` and `x_{j+1}`. The event "at least one change between `x_j` and `x_{j+1}`" has interval `(x_j,x_{j+1}]`. With midpoint edges a gap `G` after `x_j` raises the hazard at two cuts, each by `(1+G)/2`, instead of at one cut by `G`. | `05-structured-extensions.tex:29-34`; `book/chapters/07-design-priors.tex:43-52`; `src/bayesbreak/design_prior.py:56`; `evidence/poisson_hazard_interval_check.out.txt` (cuts 5 and 6 both 0.378 vs 1.375 at cut 5 only). E03 is unaffected (explicit gap hazards, `scripts/run_e03_irregular_design.py` `hazard_params`). | Redefine `Lambda_j=int_{x_j}^{x_{j+1}} lambda`; keep the cell version only as an explicitly different "snap-to-edge" model if wanted. |
| S1-3 | **E03 protocol deviation.** Protocol: analyse the same data under priors (i) to (iv). Execution: each prior cell has its own dataset seeds ("the four cells use distinct dataset seeds"), so prior differences are confounded with Monte Carlo variation. | `08-experimental-design.tex:138-153` vs `09-results.tex:48`. | Paired rerun (E03-P); disclose deviation. |
| S1-4 | E05 described as "template-mixture EM", contradicting the declared finite-template score-clustering MM objective and the repo invariant. | `09-results.tex:96` | Wording. |
| S1-5 | E01 description: "two true changepoint counts (`k in {3,6}`)": `k` is the segment count and the null `k=1` cells are omitted. Recovery-figure caption describes dashed uniform-prior lines that are not drawn; calibration-figure caption describes bars that are not drawn. E01 runner was untracked at execution time (no hash). | `09-results.tex:68,79`; `fig_E01_recovery.tex`, `fig_E01_calibration.tex`; `scripts/run_e01_gaussian_calibration.py:48,58`. | Text and figure fixes; replay (E01-R) for provenance. |
| S1-6 | E04 evaluation is asymmetric (pooled scored against the common template, independent against each sequence's own truth). At `S=1, f=0.5` the pooled and independent models are the same single-sequence fit, yet score 0.005 and 0.877 because they are scored against different targets. Pooled F1 plateaus at 0.667 for `f>0, S>=16`, which is what a pooled fit returning the union of shared and private boundaries would give (precision 1/2, recall 1); the text instead says pooling "confirms monotone information accumulation". Pooled MAP boundaries are not stored, so the union hypothesis cannot be checked from the artifact. | `fig_E04_pooled.tex` caption; `09-results.tex:58`; `results/confirmatory/E04_shared_boundary/0d135a601bdf32b1/replicates.csv` columns. | E04-R replay storing boundaries; symmetric metrics and union metric. |
| S1-7 | Bayes-factor statements. The min-segment priors enter as cohesion `0/1` (`run_e09_real_data.py:142-152`) and `compute_log_C_k` normalises with the same table, so each fit's evidence is a proper marginal likelihood; ratios across `min_seg` (and across count priors on the same data) are valid Bayes factors between prior specifications (given identical EB hyperparameters). The paper says they are not comparable; the real-data table caption says rows are not comparable. Open item in `.claude/CURRENT_WORK.md` is therefore resolvable by a unit test. | `09-results.tex:251`; `tab_real_summary.tex`; `src/bayesbreak/base.py:397-401`. | Test, then state correctly with the EB caveat. |
| S1-8 | **Methylation observation model.** Loader converts `freqC/100` to a proportion, clips to `[0.001,0.999]` and uses coverage as Beta precision. Fully (un)methylated CpGs are common; at clipped values with large precision the Beta density is tiny, which forces many short segments: truncation at `k_max=120` with `P(k=120\|y)~1`, evidence rising from `-9495` (`k<=15`) to `+1453.8` (`k<=120`). The counts (`numCs`, `coverage`) are available and the Binomial family exists. The paper's own E07(d) shows that ignoring overdispersion inflates segment counts. | `src/bayesbreak/datasets/methylation.py:55-65`; E09 `metrics.json` methylation cells. | Count model (Binomial, then Beta-Binomial) as the primary methylation analysis; Beta-response kept as a reported sensitivity analysis. |
| S1-9 | Paper states second moments and a pointwise posterior variance band; the library computes first moments only. | `03b-family-calculations.tex:6` ("first two signal moments"), `04-exact-inference.tex:62-92`; no second-moment tables in `src/bayesbreak/dp.py`, `families/*`. | Implement (R2.1) or soften. |
| S1-10 | Count-prior default is inconsistent: estimator docstring says `None` means uniform; `resolve_prior_k(None)` returns geometric 0.5; `dp._resolve_log_p_k` defaults to uniform; manuscripts use rate 1/4 implemented as a lambda copied in five runners. | `src/bayesbreak/base.py:92`; `priors.py:56-57`; `dp.py:132-135`; `scripts/run_e0{1..5}_*.py` (`geometric_decay_log4`). | One named prior, one default, documented. |
| S1-11 | E10 text says "after a warmup pass"; config uses 3 warmups. Figure caption calls the fitted slope an "`O(n^{1.14})` reference". Book ch13 explains sub-quadratic slopes by "caching reduces the DP to `O(k n)`", which is wrong: the DP does `Theta(k n^2)` work; the slope reflects per-iteration Python overhead at small `n`. | `09-results.tex:231`; `scripts/run_e10_scaling.py:55`; `fig_E10_scaling.tex`; `book/chapters/13-synthetic-validation.tex` (runtime section). | Text. |
| S1-12 | `score()` defaults to nearest-neighbour extrapolation while the paper says out-of-range coordinates are rejected by default; `fit()` exposes boundary marginals conditional on `k̂`, while E01 and the paper calibrate marginals over `k`. | `src/bayesbreak/base.py:501,422-425`; README table row for `boundary_marginals_`. | Align code defaults and wording. |
| S1-13 | Provenance pointers: E02 figure and table sidecars point to `a64d0fde6f74fd39`, canonical is `621e2f1812b22ffa` (same mean F1 values, files differ); `fig_E08_data.json` points to the superseded contaminated E08 `cc26eda02dc82357`. | `shared/tables/data/tab_E02_recovery.json:7`; `shared/figures/data/fig_E08_data.json`. | Re-point after column-wise equality check. |

## 3. S2: scientific weaknesses and missed strength

**Real data.**
- Well-log `k̂=83` under a known-variance Gaussian. The series has outliers; the paper's own E07(b) shows heavy tails inflate `k`. Uniform count prior has higher evidence (`-37784.7` vs `-37906.1`) and is truncated at 100. There is no unknown-variance (Normal-Inverse-Gamma) or outlier-aware model to compare against, so the count cannot be separated from tail misspecification.
- CGH subject 0 `k̂=71` with MAD-derived per-probe precisions: plausibly variance underestimation plus array waves; no sensitivity to `sigma^2`.
- Pooled CGH across 43 heterogeneous patients is a common-partition model applied where partitions are not common; it returns the union of private breakpoints, so truncation at 60 is expected rather than informative. E04 already demonstrates this mechanism on simulations.
- Methylation is analysed on the index axis although CpG coordinates are highly irregular: the one real dataset that showcases the irregular-design contribution does not use it.

**Simulation reporting.**
- E01 calibration: 9 of 10 equal-mass bins have mean prediction below 0.006; ECE (`<=0.0081`, quoted in the abstract) is dominated by near-zero positions and says little about the probabilities that matter. Needs conditional reliability (predictions above a floor), log-odds binning, and event-window calibration (`P(change within ±tau)`), which require per-position predictions (not stored).
- E06 judges approximations by F1 against truth; Laplace and JJ "beat" the exact reference (0.530, 0.545 vs 0.503), showing the metric does not measure approximation fidelity. Fidelity metrics should be against the reference posterior (TV on `p(k|y)`, sup-norm on boundary marginals, MAP agreement).
- E07: "MCAR 10% improved F1 slightly ... reflecting the reduced influence of outlying observations" (`09-results.tex:205`) is an unsupported causal story for a difference inside Monte Carlo error.
- E02: "weak-effect undersegmentation is again prior-driven" (`09-results.tex:34-40`) without a prior ablation in E02; "again" refers to E01, which appears later.
- E08 synthetic results (8 cells, 1600 fits, log predictive vs one-segment null, 95% coverage, PIT) exist and are not reported anywhere.
- Summary paragraph "confirm ... well-calibrated posteriors, generalize across observation families" (`09-results.tex:287`) overstates.
- Abstract and introduction still say the protocols are "planned" and "do not contribute numerical findings" (`00-abstract.tex:18`, `01-introduction.tex:62`) while E00 to E10 are reported; the abstract leads with the pre-protocol 96% illustration (`00-abstract.tex:10`).

**Theory that can be sharpened at low cost** (statements and proofs drafted in PLANS_01 M3):
- T1. The score-clustering criterion equals a generative finite-mixture log likelihood in reweighted proportions minus `S log sum_g pi'_g / w(tau_g)`; this makes "not a mixture likelihood" precise and explains why template priors act `S` times.
- T2. The consistency gap `delta_t` is a Kullback-Leibler divergence between integrated sequence laws; replace "a strong law holds" by a checkable Kolmogorov condition.
- T3. One-sided (lower-bound) approximations such as JJ give count-odds error `max(k,k') eps` and boundary-odds error `k eps`, half the two-sided bounds.
- T4. With block-specific error bounds `eps_ij`, a max-sum pass over `eps_ij` gives a data-dependent certificate `E_k <= k max eps_ij`.
- T5. Gap-based Poisson hazard (S1-2).
- T6. Validity of Bayes factors across normalised constrained partition priors (S1-7).

## 4. S3: presentation

**Results structure.** Order is incoherent: pre-protocol Gaussian illustration, then pre-protocol family showcase (duplicating E02), E00, E02, E03, E04, then E01 mixed with the pre-protocol latent-group illustration and the unarchived stress text, then E05, E06, E07, E10, E09. Section 8 still titles its matrix "Planned validation matrix" (`08-experimental-design.tex:57`) and uses `planned-` labels throughout.

**Floats never referenced in text** (paper): `fig:semiring-routes`, `fig:cohesion-hazard-paper`, `fig:shared-boundary-paper`, all algorithm floats, several tables. Every float should be cited where it is discussed.

**Figure defects** (full list with fixes in PLANS_02 section F):
- Gaussian example: caption panel order reversed; dashed line at 41 is a MAP boundary but the caption calls dashed lines generating changepoints; no legend entry for dashed lines.
- Family showcase: legend overlaps the x-axis label; panels lack family names.
- E01 calibration: uninformative range (0 to 0.1); caption mentions bars not drawn.
- E01 recovery: caption mentions dashed ablation lines not drawn.
- E02: marker shapes (effect size) undefined in legend.
- E05: G=1 row of empty panels; legend only in first panel; labels overlap markers.
- E06 local: "p = 0.05" label collides with the EP curve. E06 global: violin face colours do not match method colours; `|p(k|y)|` renders `l` for `|`; caption mentions boundary-marginal discrepancies that are not plotted.
- E10: fitted slope labelled as an `O(n^1.14)` reference.
- Real-data figures: S0-1; in-sample "cumulative log predictive" panels add nothing.
- Methylation held-out: different style (title, default font, no panel labels).
- Old latent-group figure: legend overlaps bars; group 0 marginal misses one template boundary while the caption says marginals "concentrate near the generating templates".
- House style: top and right spines hidden everywhere (preference is full box, black axes); palette is Tol muted.

**Schematics.** Three in the paper, all weak: the semiring figure is a sparse box-and-arrow with awkward hyphenation; the cohesion/hazard figure has colliding labels and no physical axis; the plate diagram is upscaled by `\resizebox`, lacks an observation plate and places descriptors outside the sequence plate. Ten unused TikZ sources sit in `shared/figures/tikz/` (roadmaps, executive, theorem map, error propagation, workflows).

**Book.** Chapters 13 and 14 are pre-E00 (old figures 1 to 9, old tables, the unarchived stress text, SPX); appendix `experiment_protocols.tex:8,24` says E00 to E10 are planned; `11-prediction-metrics.tex:62,478` calls real-data diagnostics planned. Two literal `oindent` strings are typeset (`14-real-data.tex:58,132`; a `\n` escape ate the backslash). 11 em dashes (`02-lineage`, `05-sum-product`, `10-nonconjugate`, `14-real-data`). Book uses `u_i` for observation coordinates (`01-orientation.tex`), paper uses `x_i` for observations and `u_i` for boundaries. Font setup `T1`+`cmss` relies on `cm-super`; `lmss` is the portable choice.

**Title.** "Generalized Hierarchical Bayesian Segmentation with Irregular Designs, Multi-Sequence Hierarchies, and Grouped/Latent-Group Designs": long, "Designs" twice, slash construction. A neutral descriptive alternative is offered as a decision (D12).

## 5. Repository

- **CI is red on `main`.** Test run (Python 3.13, `-m "not slow and not network"`): 8 failures plus 1 teardown error. All 8 failures are stale paths from the manuscript restructure (`docs/manuscripts/paper/...`, `docs/manuscripts/shared/...`); the teardown error is the E00 canonical comparison using an absolute tolerance of `1e-20` (`4.44e-16` vs `0.0`), which is platform-fragile. ruptures tests skip when the package is absent.
- `.claude/skills/bayesbreak-release-audit/scripts/check_active_repository.py`, `validate_protocols.py`, `scripts/figures/validate_inventory.py` all fail on the same stale paths. `CLAUDE.md`, `.claude/README.md`, `docs/manuscripts/README.md` name entry points that no longer exist (`bayesbreak-paper/paper/main.tex`).
- `results/README.md` says no E00 to E10 run has completed.
- `.claude/` holds `PHASE1_REPORT.md`, `PHASE2_EDIT_PLAN.md`, `PHASE3_EXECUTION_REPORT.md`, `PUBLICATION_*` files that its own README forbids.
- E09 artifact stores summaries only (no MAP boundaries, no `p(k|y)`, no marginals, no curves), so real-data figures cannot be rebuilt from artifacts; its manifest records `real_data_ok: true` but no raw-data hashes.
- Figures exist in three copies (`bayesbreak-paper/figures/`, `bayesbreak-paper/shared/figures/results/`, `bayesbreak-book/shared/figures/results/`, plus `docs/assets/figures/`) and differ by hash.
- Performance: forward-backward and the Bayes curve are Python double loops over `(k,j)` and `(i,j)`; vectorising the inner `h` reduction per `k` keeps `Theta(k n^2)` arithmetic but removes `O(k n)` interpreter overhead.
- Tests are too loose where it matters (EP 5 nats) and too tight where it does not (`1e-20`).
- No Normal-Inverse-Gamma (unknown segment variance) family, no Beta-Binomial overdispersed segment family, no posterior-variance curve.
