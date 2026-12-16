# BayesBreak

[![CI](https://github.com/osolari/bayesbreak/actions/workflows/ci.yml/badge.svg)](https://github.com/osolari/bayesbreak/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/bayesbreak.svg)](https://pypi.org/project/bayesbreak/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2603.14681-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2603.14681)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23711343.svg)](https://doi.org/10.5281/zenodo.23711343)

**Generalised hierarchical Bayesian segmentation with a scikit-learn compatible API.**

## Abstract

BayesBreak is an exact Bayesian method for multiple-changepoint segmentation of ordered data on regular or irregular designs. For regular exponential-family observation models with proper conjugate segment priors, cumulative sufficient statistics give the marginal likelihood and posterior moments of every candidate segment, and this table of block scores is the only place where the observation model enters. Sum-product recursions over ordered partitions return the posterior of the number of segments, changepoint and boundary marginals, segment probabilities, exact probabilities of a boundary within any window, and the posterior mean and variance of the piecewise-constant signal; a separate max-sum recursion returns the joint maximum-a-posteriori partition. The recursions accommodate design-dependent partition priors (a Poisson change process on the observation gaps gives the boundary hazard e^Λ − 1), exact pooling of sequences that share changepoints, known groups, and a finite latent-template criterion with monotone minorize-maximize updates, which equals a mixture log likelihood plus a template-prior term counted once per sequence. When block scores are approximated, uniform, one-sided and block-specific error bounds give explicit bounds on posterior odds, the last as a certificate computed by one max-sum pass. Registered experiments (E00 to E10 and their supplements) check the recursions against enumeration, calibration, five observation families, design-aware priors, pooling, template recovery, nonconjugate approximations, misspecification, held-out prediction and computation time, and analyse well-log, array CGH and CpG methylation data.

BayesBreak implements the method developed in the accompanying technical book and
single-column research paper. Supported conjugate exponential-family models use analytic segment
integration; numerical segment integration produces explicitly approximate posterior
quantities under the stated numerical assumptions.

- **Block evidence** — a family-specific integrated single-segment marginal
  likelihood `A^0_{ij}` (Gaussian, Poisson, Binomial, Bernoulli, Beta,
  Beta-observation, NegBin, Logistic-Normal).
- **Dynamic programming** — a distribution-agnostic engine that delivers, from
  that block matrix alone, the marginal evidence `p(y)`, the segment-count
  posterior `P(k|y)`, the conditional boundary-event marginal
  `P(b_i = 1 | y, k_map)`, the joint MAP segmentation
  (max-sum + backtracking), and the Bayesian regression curve.
- **Design-aware partition prior** — pass `length_prior=g(Δ)` and let the DP
  thread the segment-cohesion factor through every recursion (the
  `C_k = Σ_t ∏_q g(Δ_x)` normalizer is computed automatically).

Every estimator inherits from `sklearn.base.BaseEstimator` and can live inside
an `sklearn.pipeline.Pipeline`.

## Install

```bash
pip install bayesbreak                # runtime + core deps
pip install "bayesbreak[plots]"       # + matplotlib/seaborn
pip install "bayesbreak[datasets]"    # + real-data loaders (pooch / rdata / requests)
pip install "bayesbreak[dev]"         # + test/lint/type toolchain
```

Editable dev setup:

```bash
bash setup_env.sh --full              # conda env from environment.yml: Python 3.13, R 4.5,
                                      # rpy2, DNAcopy, stepR (everything the experiments need)
bash setup_env.sh                     # conda env "bayesbreak", Python only
bash setup_env.sh --venv              # or a plain python -m venv, Python only
```

The complete environment by hand (`micromamba` or `conda`):

```bash
micromamba create -f environment.yml && micromamba activate bayesbreak
python -m pip install --no-deps --no-build-isolation -e .
bash scripts/setup_r_packages.sh      # stepR 2.1-11, lowpassFilter 1.0-2 (not on conda-forge for R 4.5)
```

Or as a container (examples in [`docker/README.md`](docker/README.md)):

```bash
docker build -f docker/Dockerfile -t bayesbreak:2.2.0 .
docker run --rm bayesbreak:2.2.0 pytest -q -m "not slow and not network"
docker build -f docker/Dockerfile --target manuscripts -t bayesbreak:2.2.0-tex .   # adds TeX Live
```

## Quickstart

```python
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from bayesbreak import BayesBreakGaussian

rng = np.random.default_rng(0)
n = 200
X = np.arange(n).reshape(-1, 1)
y = np.r_[rng.normal(0, 0.3, 80), rng.normal(2, 0.3, 60), rng.normal(-1, 0.3, 60)]

pipe = Pipeline([("scale", StandardScaler()), ("seg", BayesBreakGaussian(k_max=10))])
pipe.fit(X, y)

seg = pipe.named_steps["seg"]
print("MAP segment count:", seg.k_map_)
print("MAP boundaries    :", seg.map_boundaries_)
print("log p(y)          :", seg.log_evidence_)
print("predictive score  :", pipe.score(X, y))  # mean posterior-predictive log-density
```

Default `p(k)` is geometric-0.5 (`p(k) ∝ 0.5^{k-1}`) — a mildly
concentrated prior that avoids the null oversegmentation of the
uniform prior. Pass `prior_k="uniform"` to use a uniform count prior
or a callable `prior_k=lambda k: ...` for arbitrary shapes. Under
scikit-learn cross validation, `.score()` uses
`extrapolation="nearest"` so out-of-training-range test points don't
raise; `.predict()` still uses `extrapolation="error"` by default.

Key fitted attributes (trailing underscore):


| Attribute               | Meaning                                                           |
| ------------------------- | ------------------------------------------------------------------- |
| `k_map_`                | Posterior-mode segment count                                      |
| `map_boundaries_`       | Joint MAP boundary vector `(0, t_1, …, n)`                       |
| `map_segment_means_`    | Posterior mean per MAP segment                                    |
| `k_posterior_`          | `P(k | y)` as an array of length `k_max`                          |
| `boundary_marginals_`   | `P(b_i = 1 | y, k_map_)` (the §6 calibration target)             |
| `log_evidence_`         | `log p(y)` of the training sequence                               |
| `log_C_k_`              | Partition-prior normalizer `log C_k` (matches the `length_prior`) |
| `boundary_coordinates_` | Candidate boundary coordinates `u_0 < … < u_n`                   |
| `bayes_curve_mean_`     | Posterior-mean latent signal (when `regression_curve != "none"`)  |

## Design-aware partition priors

Irregular designs and physical segment-length cohesions enter through the
constructor:

```python
import numpy as np
from bayesbreak import BayesBreakGaussian

x = np.array([0.0, 0.2, 0.4, 0.6, 1.6, 1.8])  # tight cluster + wide gap + pair
y = np.array([0.1, 0.0, -0.05, 0.05, 1.0, 1.05])

# Segment-length cohesion is not itself a boundary-gap prior; compare the
# explicit gap-hazard option before drawing conclusions about large gaps.
seg = BayesBreakGaussian(k_max=3, length_prior=lambda d: d).fit(x, y)
```

`prior_k=callable` and `boundary_coordinates=ndarray` are also exposed; on a
regular grid pass `boundary_coordinates=np.arange(n + 1)` to fix `u_i = i`.

## Supported families

```python
from bayesbreak import (
    BayesBreakGaussian,        # Normal-Normal (weighted, known variance)
    BayesBreakGaussianNIG,     # Normal-inverse-gamma (segment-specific variance; Student-t predictive)
    BayesBreakPoisson,         # Poisson-Gamma (exposure)
    BayesBreakBinomial,        # Beta-Binomial
    BayesBreakBernoulli,       # Beta-Bernoulli
    BayesBreakBeta,            # fractional Beta-Binomial for y in (0,1)
    BayesBreakBetaObs,         # Beta likelihood + Beta prior (per-obs φ_t, 1-D quadrature)
    BayesBreakNegBin,          # Beta-NegBin overdispersed counts (observation-mean target)
    BayesBreakBetaBinomialMean,# overdispersed proportions, Beta-binomial with mean prior (phi by type-II ML)
    BayesBreakLogisticNormal,  # Bernoulli + Normal prior on log-odds
    make_bayesbreak,           # factory: make_bayesbreak("poisson", k_max=20)
)
```

## Multivariate, replicates, groups, latent groups

- `SharedBoundaryMultivariateSegmenter` — single segmentation across vector-
  valued response channels.
- `IndependentMultivariateSegmenter` — per-channel fit.
- `SharedBoundaryReplicatesSegmenter` — exact **boundary-posterior pooling**
  for multi-subject 1-D sequences (Theorem `multisubject`); subject-specific
  segment posteriors recovered conditionally on the pooled boundary vector.
- `BayesBreakGroupedClassifier` — known-group classification; per-group
  exemplar fits + exported-MAP scoring of new sequences.
- `BayesBreakMixtureClassifier` — latent-group **finite-template score-clustering** via
  Jensen minorization-maximization (Algorithm `multi-em`), monotonically maximizing
  the finite-template objective `ℓ_⋆` — not a generative mixture likelihood.

## Prediction layer (§`sec:prediction`)

```python
from bayesbreak.prediction import (
    posterior_predictive_logpdf,    # Case A: pointwise
    Unit, unit_responsibilities,    # Case B: set-valued / multivariate units
    predict_group, predict_map_signal,  # algorithms predict-group / predict-map
    pit_residuals,                  # PIT diagnostic for closed-CDF families
    held_out_log_likelihood_trace,  # cumulative HLL diagnostic
)
```

Outputs are exactly the five interfaces of `tab:prediction-outputs`:
`ℓ_g`, `P(g | new)`, `f^MAP_g(X)`, `f^Bayes_g(X)`, and unit responsibilities.

## Diagnostics

```python
from bayesbreak import run_dp_diagnostics, run_non_conjugate_diagnostics
```

`run_dp_diagnostics(estimator)` checks the four §4.2 invariants
(`Σ P(k) = 1`, `L_kn = R_k0`, `Σ P(b) = k − 1` per Corollary
`cor:boundary-event-sum`, max-sum vs. terminal score).
`run_non_conjugate_diagnostics(approx, reference)` reports the max / 95th /
median block error over **reachable** blocks, the posterior-sensitivity
summaries, and the absolute-probability TV bound
`exp(2·k_max·ε) − 1` of Corollary `cor:abs-prob` (fields
`pk_tv_empirical`, `pk_tv_upper_bound`). Every check is tagged with a
`failure_mode` matching the rewritten §4 approximation-validation
checklist.

`bayesbreak.diagnostics.run_prior_sensitivity(estimator)` reruns the DP on the
existing `log_block_evidence_` under perturbations of `p(k)` and the length
factor `g`, and reports the resulting variation of `P(k|y)` and the
fixed-`k_map` boundary marginals.

## Baselines (frequentist comparators)

`bayesbreak.baselines` exposes thin wrappers around the canonical
upstream packages — we do **not** re-implement these algorithms. PELT,
optimal partitioning, BS, and WBS are driven through
[`ruptures`](https://github.com/deepcharles/ruptures); CBS is driven
through Bioconductor `DNAcopy` and SMUCE through `stepR`, both via `rpy2`.
The real-data comparison of the paper uses PELT, optimal partitioning,
BS, CBS and SMUCE.

```bash
pip install bayesbreak[baselines]      # ruptures (Python only)
pip install bayesbreak[baselines-r]    # rpy2; you also need R with DNAcopy and stepR
bash setup_env.sh --full               # or: one conda env with all of them (environment.yml)
```

```python
from bayesbreak.baselines import segment_with

res = segment_with("pelt", y, penalty=10.0)
res.boundaries          # array of interior changepoint indices
res.k                   # number of segments
res.package, res.package_version, res.tuning
```

Missing upstream packages raise a single readable `ImportError` rather
than an opaque attribute error. Each :class:`BaselineResult` records the
package name, version, and the tuning kwargs that were used.

Every fitted segmenter exposes `admissibility_mask_` — the boolean mask
of finite cells in `log_block_evidence_`, materializing the
§`sec:setup` "Block-score contract" that the DP and `compute_log_C_k`
share the same admissibility convention. Each family also declares a
`MOMENT_SIGN_CONTRACT` class attribute (`"signed"` for Gaussian,
`"nonneg"` for the others) per §5 paragraph 5-C1.

## How it maps to the paper


| Paper equation / theorem                                     | Implementation                                                                    |
| -------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Block evidence `A^0_{ij}` (Theorem `ef-integral`)            | `_compute_block_evidence` per family in `bayesbreak.families`                     |
| Forward / backward sum-product (eq. `LR`)                    | `bayesbreak.dp.forward_backward`                                                  |
| `P(k | y)`, `log p(y)` (eq. `post-k`)                        | `bayesbreak.dp.posterior_over_k`                                                  |
| Conditional boundary-event marginal (eq. `boundary-event`)   | `bayesbreak.dp.boundary_event_marginals_fixed_k`                                  |
| Length-prior absorption + `C_k` (eq. `Atilde`, `Ck-general`) | `compute_log_C_k` + `log_g_table` everywhere                                      |
| Joint MAP via max-sum + backtracking (eq. `joint-map-k`)     | `bayesbreak.dp.max_sum_segmentation`                                              |
| Bayes regression curve (eq. `segmom`)                        | `bayesbreak.dp.bayes_regression_curve_{fixed,mixed}_k`                            |
| Theorem `multisubject` (replicates)                          | `bayesbreak.replicates.SharedBoundaryReplicatesSegmenter`                         |
| Algorithm `multi-em` (latent-template Jensen MM)             | `bayesbreak.mixture.BayesBreakMixtureClassifier`                                  |
| Posterior-predictive (Prop. `ef-predictive`)                 | `bayesbreak.prediction.posterior_predictive_logpdf`                               |
| Algorithms `predict-group` / `predict-map`                   | `bayesbreak.prediction.{predict_group, predict_map_signal}`                       |
| Non-conjugate block approximations (§`sec:nonconj`)         | `BayesBreakLogisticNormal(approx=...)`, `BayesBreakBetaObs(phi=φ_t)`             |
| Stability bound (Prop. `stability`)                          | `run_non_conjugate_diagnostics` reports reachable-block error                     |
| §6 sanity checks + §`prediction-diagnostics`               | `bayesbreak.run_dp_diagnostics`, `pit_residuals`, `held_out_log_likelihood_trace` |
| Normal-inverse-gamma and beta-binomial blocks (Prop. `nig-family`) | `BayesBreakGaussianNIG`, `BayesBreakBetaBinomialMean` |
| Poisson gap hazard (Prop. `poisson-gap-hazard`)              | `partition_prior` with `boundary_hazard="poisson"`                              |
| Segment and window-event probabilities (Prop. `window-events`) | `segment_probabilities()`, `window_event_probabilities(tau)`                  |
| Error certificate (Prop. `error-certificate`)                | `bayesbreak.dp.max_path_error`                                                    |

## Real-data loaders

`bayesbreak.datasets` loads the three real datasets of the paper from vendored
raw files (`data/raw/`, with source URL, licence and SHA-256 in
`data/raw/SOURCES.json`). A loader never substitutes simulated data: if the
raw file is missing or does not match its checksum it raises
`RealDataUnavailable`. `simulated=True` returns a clearly labelled synthetic
analogue for tutorials.

| Loader               | Source                                                            | Shape check |
| -------------------- | ----------------------------------------------------------------- | ----------- |
| `load_welllog()`     | TCPD `well_log.txt` (NMR response)                                | n = 4050    |
| `load_cgh()`         | R package `ecp`, `ACGH.RData` (log2 ratios, 43 subjects)          | 2215 × 43   |
| `load_methylation()` | `methylKit` `test1.myCpG.txt` (chr21); `counts=True` returns methylated and total reads | n = 1904 |
| `load_spx()`         | `yfinance` `^GSPC` (network; not used in the paper)               |             |

## Reproducing figures and tables

Every figure, table and number in the manuscripts is generated from a stored
output under `results/` (see `results/README.md`):

```bash
python scripts/generate_all_figures.py      # extract -> render -> tables and number macros
python scripts/figures/validate_inventory.py
make -C docs/manuscripts paper book
python scripts/package_manuscripts.py       # Overleaf and arXiv zips, each compiled in isolation
```

## Citing

If you use BayesBreak in your work, please cite the accompanying arXiv
preprint: [arXiv:2603.14681](https://arxiv.org/abs/2603.14681).

```bibtex
@article{solari2026bayesbreak,
  title   = {Exact {B}ayesian segmentation with exponential-family segment models,
             irregular designs and shared changepoints},
  author  = {Solari, Omid Shams},
  journal = {arXiv preprint arXiv:2603.14681},
  year    = {2026},
  url     = {https://arxiv.org/abs/2603.14681},
}
```

See also [`CITATION.cff`](CITATION.cff), the
[single-column paper source](docs/manuscripts/bayesbreak-paper/main.tex),
the [companion book source](docs/manuscripts/bayesbreak-book/book/main.tex),
and [manuscript source and status](docs/manuscript.md).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). The test suite (`pytest tests/`)
includes conceptual-correctness tests covering brute-force DP comparisons,
closed-form predictive checks, length-prior plumbing, EM monotonicity,
Beta-NegBin moment scale, replicates pooling, stability-bound bounds, PIT
uniformity, and the diagnostics module.

## Experiment status and publication source

The single-column paper is `docs/manuscripts/bayesbreak-paper/main.tex` and the companion book is `docs/manuscripts/bayesbreak-book/book/main.tex`; both are built with `make -C docs/manuscripts paper book`. How reported results may be used is set out in `.claude/RESULT_POLICY.md`; outstanding work is tracked in `.claude/CURRENT_WORK.md`.

`results/` holds only the outputs that the manuscripts report; first runs superseded by a registered rerun were removed in release 2.2.0 (`CHANGELOG.md`). Each output has a reason and an acceptance criterion in `experiments.json`; `results/README.md` lists every output with its runner and `results/registry.json` maps every manuscript asset to its outputs. The identifiers below are internal: the manuscripts name the studies and never print an identifier or a hash (`scripts/check_manuscript_ids.py`).

| Study | Output | Runner |
| --- | --- | --- |
| E00 exactness | `confirmatory/E00_exact/03a4d1c38bfe08c1` | `tests/test_confirmatory_E00_oracles.py` |
| E01-R Gaussian calibration and recovery | `supplemental/E01-R/805b1ff102fbebd4` | `scripts/run_e01r_replay.py` |
| E02 observation families | `confirmatory/E02_family_portability/621e2f1812b22ffa` | `scripts/run_e02_family_portability.py` |
| E03-P irregular designs | `supplemental/E03-P/884d7574c3848540` | `scripts/run_e03p_paired.py` |
| E04-R shared changepoints | `supplemental/E04-R/7c87628f8b1d0fc2` | `scripts/run_e04r_replay.py` |
| E05 latent templates | `confirmatory/E05_latent_templates/d33f1c5e067d38ff` | `scripts/run_e05_latent_templates.py` |
| E06-R nonconjugate blocks | `supplemental/E06-R/4819fbd96afe4fd7` | `scripts/run_e06_nonconjugate.py --supplemental E06-R` |
| E07 misspecification | `confirmatory/E07_misspecification/a038ac8e7e4a17b9` | `scripts/run_e07_misspecification.py` |
| E08 prediction (simulated) | `confirmatory/E08_posterior_prediction/a23d9fe92c02724c` | `scripts/run_e08_posterior_prediction.py` |
| E09-R, E09-X real data | `supplemental/E09-R/8415f21f2d8b6fd5`, `supplemental/E09-X/3c1e9a3a64c92053` | `scripts/run_e09r_real_data.py`, `scripts/run_e09x_e08m.py` |
| E08-M prediction (real data) | `supplemental/E08-M/c9740fa8537a0e21` | `scripts/run_e09x_e08m.py --supplemental E08-M` |
| E09-C other methods (ruptures, CBS, SMUCE) | `supplemental/E09-C/7e7d11bb5b1a6c2a` | `scripts/run_e09c_comparators.py` |
| E10-V time and memory | `supplemental/E10-V/329a7c723956c7e1` | `scripts/run_e10v_vectorized.py` |
| EX-1, TOY-S3 worked example, decision toy | `supplemental/EX-1/7866f8a2d443b35f`, `supplemental/TOY-S3/4569062dfcbd9c53` | `scripts/run_worked_example.py`, `scripts/run_toy_s3_decision_rules.py` |

### Execution environment

The outputs E00, E02, E05, E07 and E08 were produced with Python 3.12 and numpy 2.4 to 2.5 on macOS (arm64); the runs of release 2.2.0 used Python 3.13 and numpy 2.5 on Linux (x86-64), and E09-C used the conda environment of `environment.yml` (R 4.5, DNAcopy 1.86.0, stepR 2.1-11). Each output's manifest records its environment.
