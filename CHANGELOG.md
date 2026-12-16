# Changelog

## [Unreleased]

### Added

- `scripts/social/`: figures and GIFs for posts on X, redrawn on a 16:9 canvas from the paper's extracted figure data (`social_figs.py`, `make_gifs.py`); output goes to the git-ignored `build/social/`.

## [2.2.0] — 2026-12-16 — Corrections, new families and registered supplements

### Correctness fixes

- **EP block evidence.** The parallel-EP site normaliser omitted the mean terms `0.5(m_cav^2/v_cav - m_tilt^2/v_tilt)`; EP block log evidences were off by up to about 30 nats at success probabilities near 0 or 1. Normalisers are now also recomputed from the final (damped) sites. EP now matches dense quadrature within 0.05 nats on a grid of block sizes and probabilities (`tests/test_families.py`). E06 is superseded by E06-R.
- **Reference quadrature.** `approx="quadrature"` for the logistic-normal family now uses mode-centred (adaptive) Gauss--Hermite; the prior-centred rule was off by about 1 nat for a 30-observation block with an empirical-Bayes prior variance near 50. `approx="gh"` keeps the prior-centred rule.
- **No silent simulation.** Real-data loaders raise `RealDataUnavailable` instead of returning simulated analogs; simulation needs `simulated=True` or `allow_simulated=True`. The three raw files are vendored in `data/raw/` with licences and SHA-256 and verified before parsing (`tests/test_dataset_guard.py`).
- **Poisson boundary hazard.** `boundary_hazard="poisson"` integrates the intensity over the gap between neighbouring observations (it previously integrated over the boundary cell `(u_{b-1}, u_b]`, spreading a large gap over two cuts); the old behaviour is `"poisson-cell"`. Estimators pass their observation coordinates (`tests/test_poisson_gap_hazard.py`).
- **Pooled replicates.** `SharedBoundaryReplicatesSegmenter` computes its block-mean diagnostic from the subject tables in one array operation (it called a Python function for every block and subject), accumulates the subject first-moment tables instead of storing them, and drops the subject evidence tables after pooling (43 subjects at n = 2215 previously needed more than 6 GB).

### New features

- `BayesBreakGaussianNIG` (segment-specific variance, Student-t evidence and predictive) and `BayesBreakBetaBinomialMean` (overdispersed counts, type-II ML concentration).
- Posterior second moments for every conjugate family and the Beta-response family; `bayes_curve_sd_`.
- `boundary_marginals_mixed_`, `segment_probabilities()` and exact `window_event_probabilities(tau)`.
- `dp.max_path_error` (data-dependent error certificate for approximate block scores).
- Vectorised forward, backward, max-sum and Bayes-curve recursions (`reference=True` keeps the element-wise loops); mixed-`k` segment probabilities in `O(k_max n^2)`.
- Named count prior `"geometric_0.25"`; methylation loader option `counts=True`.
- `BayesBreakTemplateClustering`, a descriptive alias of `BayesBreakMixtureClassifier`, whose docstring now states the finite-template score-clustering criterion and its relation to a mixture likelihood.

### Experiments (registered supplements, `results/supplemental/`)

- E10-V (E10 timing grid with the vectorised recursions and the loop implementation in one session, plus n = 4096), E01-R (replay with per-position outputs; the E01 arm labelled `uniform` used the library default `geometric_0.5` and is relabelled, a true uniform arm is added), E03-P (paired priors, Poisson gap prior), E04-R (pooled vs own truth, union and known-group oracle), E06-R (corrected EP, fidelity and certificate), E09-R (real-data guard, full outputs, extended `k_max` ladders), E09-X (extended model sets), E09-C (ruptures PELT/Dynp/BinSeg, CBS via DNAcopy and SMUCE via stepR against the E09-R MAP; replaces E09-B), E08-M (held-out prediction on the real data), TOY-S3 and EX-1.
- **Superseded outputs removed.** `results/` keeps only what the manuscripts report. Removed: the first runs of E01 (`1e84a2673bc5b214`), E03 (`e0d11782dcbd95ff`), E04 (`0d135a601bdf32b1`), E06 (`9739f69c790aae6f`, `bbf831c362c40b6e`), E09 (`0f5281c46ee8976e`, `bae816ac60300df3`) and E10 (`bece422c9d90093f`); the older E02 (`a64d0fde6f74fd39`) and E08 (`cc26eda02dc82357`) runs; the unregistered E09 supplements (`E09_ruptures_baselines`, `E09_boundary_marginals`) and E09-B; `docs/revision_artifacts/`; `results/figures/`; the 2.1.0 PDF under `bayesbreak-paper/outputs/`. Each was superseded by a rerun that reproduced the values it shares (E01-R, E03-P, E04-R, E06-R, E09-R, E10-V) or by E09-C; the rerun runners skip their reproduction check when the first run is absent. The equal-mass calibration error is now recomputed from the E01-R per-cut probabilities (identical values).
- **Every stored output executed again with the release code** and reproduced: every value agrees within 1e-9 relative or 1e-12 absolute (nine of the eleven supplemental outputs bit for bit), and the E10-V times vary from run to run (`results/REPRODUCTION.md`). `run_e02_family_portability.py` and `run_e01_gaussian_calibration.py` skip their own figure, which needed the pre-2.2.0 style module, instead of stopping.

### Repository

- Single path module `scripts/_paths.py`; tests and validators point to `docs/manuscripts/bayesbreak-paper` and `bayesbreak-book`.
- New figure pipeline: `scripts/figures/extract.py` (artifacts to data) and `render.py` (data to PDF, house style in `_style.py`), with provenance sidecars; generated trees are mirrored into the book.
- Book typography: Latin Modern Sans (T1, Type 1) in place of CMSS in T1, which needs cm-super.
- Tables and every number of the results text are generated (`scripts/tables/build_tables.py`, `shared/generated/results_macros.tex`); `scripts/tables/check_manuscript_numbers.py` lists literals that bypass the macros.
- Schematics redrawn and added (block scores and the two recursions, the partition lattice, cohesion versus gap hazard, the hierarchy ladder, the template MM cycle, error propagation, the prediction protocol, the provenance pipeline); the claim-to-evidence map is generated from the experiment registry (`scripts/figures/schematic_claim_map.py`).
- Results text, figure and table definitions are shared between paper and book (`shared/results/`, `shared/figures/defs/`, `shared/tables/defs/`); `scripts/check_manuscript_sync.py` checks the mirror.
- **Environment with R.** `environment.yml` (Python 3.13, R 4.5, rpy2, DNAcopy, compilers) and `scripts/setup_r_packages.sh` (pinned stepR 2.1-11 and lowpassFilter 1.0-2, from CRAN or its GitHub mirror); `bash setup_env.sh --full`; `docker/Dockerfile` (targets `base` and `manuscripts`, examples in `docker/README.md`). The rpy2 wrappers of CBS, SMUCE and RJMCMC use explicit R vectors under the default converter (rpy2 3.6 removed `numpy2ri.activate`).
- `scripts/check_manuscript_ids.py`: fails if an experiment identifier or output hash reaches either manuscript; `validate_protocols.py` now requires a section label per study instead of the identifier in the text.
- `scripts/package_manuscripts.py` (Overleaf and arXiv zips compiled in isolation), `scripts/build_registry.py` (`results/registry.json`, every float traced to its artifact), `scripts/retire_assets.py`.
- CI: an extras job (ruptures, datasets, plots) with the provenance and registry gates, and a LaTeX job building both manuscripts.
- Tests for the new statements: the template criterion as a reweighted mixture likelihood, the expected score gap as a Kullback--Leibler divergence, one-sided block errors (`tests/test_manuscript_statements.py`).

### Manuscripts

- Title of the paper, the book and the software record: "Generalised Hierarchical Bayesian Segmentation with Multi-Sequence Hierarchies, and Irregular and Grouped/Latent-Group Designs" (British spelling; the repeated "Designs" removed).
- One arXiv replacement carrying the integrity corrections and the strengthening (D0 option b). The paper has no revision-history appendix; the changes that affect reported results, for the arXiv comments field, are:
  1. The well-log, array CGH and methylation figures of version 2.1.0 were drawn from simulated sequences that the loaders returned when a raw file could not be obtained, although the captions and text described the real datasets. The raw files are now distributed with the code and verified by SHA-256, the loaders no longer return simulated data, and every real-data fit is extended until the segment count is resolved or marked as truncated.
  2. The expectation-propagation site normaliser for logistic-normal blocks omitted the cavity and tilted mean terms; the nonconjugate study was rerun with the complete normaliser and the earlier statements on EP accuracy are withdrawn.
  3. The statement that PELT and BayesBreak boundaries agreed with F1 0 came from a comparison run without the BayesBreak boundaries; it is replaced by a comparison with PELT, optimal partitioning, binary segmentation, circular binary segmentation and SMUCE.
  4. A latent-template stress study and methylation held-out scores without a stored run are removed; held-out prediction is now reported for all three real datasets.
  5. The Poisson boundary hazard integrates the intensity over the gap between consecutive observations, not over the cell of one observation.
  6. The irregular-design study now compares partition priors on the same datasets; the calibration, shared-boundary and real-data studies were rerun to store the quantities for the new diagnostics and reproduce the shared values; timings are those of the vectorised recursions.
  7. New material: normal-inverse-gamma and beta-binomial segment models, the posterior variance of the signal, the mixture-likelihood form of the template criterion, the Kullback--Leibler form of the consistency condition, one-sided error bounds and an error certificate, Bayes factors between normalised partition priors, and schematics of the computation.
- Real-data section rebuilt from E09-R, E09-X, E09-C and E08-M, including CBS and SMUCE in the comparison table; the S&P 500 analysis and the unarchived stress study and methylation held-out numbers are removed.
- Experiment identifiers, output hashes and the artifact-registry table are removed from both manuscripts; studies are named by what they test and referred to by section. The experimental-protocols section is rewritten in the past tense and describes what was run. The timing figure and table report the vectorised and loop recursions measured in one session.
- New statements with proofs: template criterion as a reweighted mixture likelihood, Kullback--Leibler form of the consistency gap, one-sided block errors, the error certificate, the Poisson gap hazard, Bayes factors between normalised partition priors, exact window events; normal-inverse-gamma and beta-binomial segment models; the empirical-Bayes defaults of each family.
- Figure style D4 (option B) for every data figure; nine new schematics.
- British spelling in both manuscripts (D14, `scripts/british_spelling.py`); short captions for the lists of figures and tables.

## [2.1.0] — 2026-10-26 — First public release

Initial public release. All E00–E10 confirmatory experiments executed and
passing. Scientific completeness notes: E09 execution gate passed but 25 of
31 protocol cells are truncated at their declared k_max; R-based comparators
(CBS, SMUCE) are unavailable in the execution environment.

See [CHANGELOG history](#unreleased) below for the full development record.

## Unreleased

### Confirmatory experiment execution (E03-E10)

- Executed E03 irregular-design experiment: `results/confirmatory/E03_irregular_design/e0d11782dcbd95ff/`, gate_pass=True.
- Executed E04 shared-boundary experiment: `results/confirmatory/E04_shared_boundary/0d135a601bdf32b1/`, gate_pass=True.
- Executed E05 latent-templates experiment: `results/confirmatory/E05_latent_templates/d33f1c5e067d38ff/`, gate_pass=True.
- Executed E06 nonconjugate approximation experiment: `results/confirmatory/E06_nonconjugate/9739f69c790aae6f/`, gate_pass=True. Note: `pg_vb` aliases `jj` in the estimator code path; it is not benchmarked as an independent method. Manuscript table must reflect this before reporting pg_vb and jj as distinct methods.
- Executed E07 misspecification experiment: `results/confirmatory/E07_misspecification/a038ac8e7e4a17b9/`, gate_pass=True.
- Executed E08 posterior-prediction experiment (corrected): `results/confirmatory/E08_posterior_prediction/a23d9fe92c02724c/`, gate_pass=True. Supersedes contaminated run `cc26eda02dc82357` (affected by `likelihood_power_` defects in BetaObs and Binomial families).
- Executed E09 real-data experiment: `results/confirmatory/E09_real_data/0f5281c46ee8976e/`, gate_pass=True (execution), scientific-completeness INCOMPLETE. 31 configurations, 0 execution failures, 25 truncated fits. Welllog full: k_map=83 (geometric_decay_log4), resolved. CGH single_subject0: k_map=71, resolved. CGH pooled and methylation: persistently truncated; true MAP k unknown.
- Executed E10 scaling benchmark: `results/confirmatory/E10_scaling/bece422c9d90093f/`, gate_pass=True. 15 cells (5n x 3k_max), 0 failures. Memory O(n^2) slope 1.98; forward-backward O(k_max * n^1.14) on Apple Silicon / numpy 2.4.6 in practice.

### Supplemental analyses

- Added `scripts/supplemental_e09_ruptures_baselines.py`: ruptures v1.1.10 PELT/Dynp/BinSeg/BottomUp baselines on welllog and CGH single_subject0. Results at `results/supplemental/E09_ruptures_baselines/1aa2500bdfe56fb9/`. Penalty chosen by BIC criterion; BayesBreak MAP boundaries not used as ground truth.
- Added `scripts/supplemental_e09_boundary_marginals.py`: exact boundary-event marginals for 6 resolved E09 configurations via `_dp.boundary_event_marginals_fixed_k`. DP invariant verified (sum = k_map-1 for all configs). Results at `results/supplemental/E09_boundary_marginals/dc8432589c3fa528/`.

### Bug fixes (production code)

- `src/bayesbreak/families/beta_obs.py`: removed `likelihood_power_` scaling of block log-likelihoods; BetaObs now computes ordinary marginal likelihoods. The E08 contaminated run (`cc26eda02dc82357`) was produced with the defective code.
- `src/bayesbreak/families/binomial.py`: same `likelihood_power_` correction.
- `src/bayesbreak/base.py` (`_min_len_prior`): fixed to return `1.0` for valid-length segments (so `log(1.0)=0.0` is added) and `0.0` for invalid segments (fails `value > 0` check and is assigned -inf). Previously returned `0.0` for valid segments, causing all cells to fail in E09 welllog runs before the fix.

### E09 documentation

- Added `docs/manuscripts/revision_artifacts/E09_GATE_RESOLUTION.md`: corrected gate resolution for E09, separating execution PASS from scientific INCOMPLETE status. Removes overclaims present in the initial version (no "arm-level CNV" claim, no "percentage of structural information" language, no comparison of truncated pooled CGH to resolved single-subject, no "possibly 200+" methylation extrapolation, no claim that MCMC is required for boundary uncertainty).
- Added `docs/manuscripts/revision_artifacts/E09_SCIENTIFIC_STATUS.md`: 12-objective tracking document with COMPLETE/INCOMPLETE/UNAVAILABLE/PENDING/NOT PERFORMED statuses for all E09 scientific goals.

### E10 documentation and figures

- Added `docs/manuscripts/revision_artifacts/E10_GATE_RESOLUTION.md`: full E10 gate resolution with per-cell timing table, empirical vs theoretical scaling analysis, and hardware/software environment record.
- Added `docs/manuscripts/shared/tables/defs/tab_E10_scaling.tex` and `results/tab_E10_scaling.tex`: LaTeX timing table for manuscript.
- Generated `docs/manuscripts/shared/figures/results/fig_E10_scaling.png/pdf`: 2-panel E10 figure (E2E runtime and peak memory vs n) with O(n^2) reference curve.
- Added `scripts/run_e10_scaling.py`: E10 benchmark runner with BLAS thread pinning, staged DP timings, and tracemalloc memory measurement.

### Figure and table pipeline

- Added `scripts/generate_all_figures.py`: unified one-command runner that
  regenerates all manuscript figures and tables (exploratory fig1–fig9 plus
  confirmatory E01/E02) and prunes non-manuscript artifacts from the output
  directories.
- Added `scripts/run_e01_gaussian_calibration.py`: confirmatory E01 runner
  with `--regenerate-figures` / `--manuscript-dest` / `--tables-dest` flags.
  Produces `fig_E01_calibration` (2×4 calibration grid) and `fig_E01_recovery`
  using the Paul Tol "muted" palette via `_style.py`.
- Added `scripts/run_e02_family_portability.py`: confirmatory E02 runner for
  the five-family portability experiment. Produces `fig_E02_recovery` with
  per-family colours and circle/triangle markers for weak/strong effect sizes,
  legend positioned outside the plots.
- All exploratory figure scripts (fig1–fig9) and supplementary figure scripts
  now route their output through `_style.py` (seaborn "ticks" context, Paul Tol
  "muted" colour palette, 300 DPI, full four-spine frames).

### Confirmatory experiment results

- Added `results/confirmatory/E01_gaussian_calibration/` and
  `results/confirmatory/E02_family_portability/` with frozen `metrics.json`,
  figure artefacts, and LaTeX tables.

### Manuscript figure and table artefacts

- `docs/manuscripts/shared/figures/results/`: now contains exactly the figures
  referenced by `docs/manuscripts/paper/` and `docs/manuscripts/book/`.
  Deleted stale/supplementary files: `fig3_boundary_calibration_E01`,
  `fig4_latent_groups` (non-cropped), `fig6_mixture_discovery`,
  `fig7_snr_sensitivity`, `fig8_multivariate_shared`, `fig9_model_selection`,
  `fig10_missing_data`, `example_basic_usage`, and CSV/JSON sidecars that were
  not provenance records.
- `docs/manuscripts/shared/tables/results/`: pruned to exactly the six tables
  referenced in the paper/book (removed `table0_metrics_overview` and all
  CSV/MD auxiliary files).

### Bug fixes

- `src/bayesbreak/experiments/_placeholder.py` (`write_run_record`): sidecar
  JSON files now store a repo-relative `figure_path` (e.g.
  `docs/manuscripts/shared/figures/results/fig6_welllog.pdf`) instead of an
  absolute machine-specific path, so `test_result_schema.py` passes on any
  checkout.
- `docs/manuscripts/paper/sections/09-results.tex`: corrected stale
  `\includegraphics` reference from `fig3_boundary_calibration_E01.png` to
  `fig_E01_calibration.png`.
