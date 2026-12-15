# Installation

BayesBreak runs on Python ≥ 3.10. The release outputs were produced with Python 3.13 in the environment of `environment.yml`.

## Minimal install

```bash
pip install bayesbreak
```

This pulls in `numpy`, `scipy`, and `scikit-learn` only. Everything in
`bayesbreak.dp`, `bayesbreak.families`, `bayesbreak.diagnostics`,
`bayesbreak.mixture`, `bayesbreak.replicates`, and `bayesbreak.prediction`
works under this minimal install.

## Optional extras

The package ships several `pip` extras, each with a focused purpose. You can
combine them, e.g. `pip install bayesbreak[plots,datasets,baselines]`.

| Extra | Pulls in | Use case |
|---|---|---|
| `plots` | `matplotlib`, `seaborn` | The figure-rendering scripts under `scripts/figures/` and the notebook tutorials. |
| `datasets` | `pooch`, `pandas`, `rdata`, `requests` | Cached real-data loaders for the well-log, array-CGH, and methylation case studies. |
| `datasets-live` | `yfinance` | Live S&P 500 download path used by `load_spx()`. |
| `baselines` | `ruptures` | External-baseline wrappers for PELT, optimal partitioning, BS, WBS. |
| `baselines-r` | `rpy2` (plus a working R install) | R-side baselines: CBS via `DNAcopy`, SMUCE via `stepR`, RJMCMC-style MCMC via `mcp`. |
| `notebooks` | `jupyter`, `jupyterlab`, `ipykernel`, `nbconvert`, `nbformat`, `matplotlib`, `pandas` | Run and validate the tutorials locally. |
| `docs` | `mkdocs`, `mkdocs-material`, `mkdocstrings[python]` | Build this site locally. |
| `dev` | `pytest`, `pytest-cov`, `ruff`, `mypy`, `pre-commit`, `nbstripout`, `codespell` | Development workflow. |

## Complete environment with R (recommended for the experiments)

The comparison with circular binary segmentation (Bioconductor `DNAcopy`) and
SMUCE (`stepR`) needs R. `environment.yml` describes one conda environment with
Python 3.13, R 4.5, `rpy2`, `DNAcopy`, the compilers and everything the
experiment runners and tests need:

```bash
micromamba create -f environment.yml          # or: conda env create -f environment.yml
micromamba activate bayesbreak
python -m pip install --no-deps --no-build-isolation -e .
bash scripts/setup_r_packages.sh               # stepR 2.1-11 and lowpassFilter 1.0-2
```

or, in one step, `bash setup_env.sh --full`. conda-forge has no `stepR` build
for R 4.5, so `scripts/setup_r_packages.sh` installs the pinned versions from
source: from CRAN (current or archive), or, where CRAN is unreachable, from the
read-only CRAN mirror on GitHub. It does nothing when the pinned versions are
already installed.

The same environment is available as a container: `docker/Dockerfile`, with
examples in `docker/README.md`.

### R packages in an existing R installation

With your own R installation, `pip install "bayesbreak[baselines-r]"` installs
`rpy2`; install the R packages in R:

```r
if (!requireNamespace("BiocManager")) install.packages("BiocManager")
BiocManager::install("DNAcopy")                                   # CBS
install.packages("stepR", repos = "https://cloud.r-project.org")  # SMUCE
```

The optional RJMCMC-style wrapper needs `mcp` and JAGS
(`install.packages(c("mcp", "rjags"))` and `brew install jags` or
`apt install jags`); it is not part of `environment.yml` and not used by the
experiments.

## Development install

```bash
git clone https://github.com/osolari/bayesbreak.git
cd bayesbreak
pip install -e ".[dev,plots,datasets,docs,notebooks]"
pre-commit install
pytest
```

The `pre-commit` hooks run `ruff`, `ruff-format`, `codespell`, `nbstripout`,
and a few other safety checks. They run automatically on `git commit`.

## Verifying the install

```python
import bayesbreak as bb

print(bb.__version__)
print(sorted(bb.__all__))
```

You should see a version string and a list of public surfaces including
`BayesBreakGaussian`, `BayesBreakMixtureClassifier`,
`SharedBoundaryReplicatesSegmenter`, `SlidingWindowSegmenter`,
`run_dp_diagnostics`, `run_non_conjugate_diagnostics`,
`run_prior_sensitivity`, and `select_n_groups_by_holdout`.
