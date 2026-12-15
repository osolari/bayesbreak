# Development and contribution

## Environment setup

The recommended development environment is the `bayesbreak` conda environment
(Python 3.11):

```bash
bash setup_env.sh          # creates conda env "bayesbreak"
bash setup_env.sh --venv   # or a plain venv
```

Install in editable mode with all dev dependencies:

```bash
pip install -e ".[dev]"
```

## Running the test suite

```bash
pytest tests/              # full suite with coverage
pytest tests/ -x -q        # fast, stop on first failure
pytest tests/ -m "not slow"  # skip long-running tests
```

The suite includes conceptual-correctness tests (brute-force DP comparisons,
closed-form predictive checks, length-prior plumbing, EM monotonicity), numerical
regression tests for E00–E10 confirmatory artifacts, and manuscript-asset
immutability checks.

**Required condition for release:** zero unexplained test failures.

## Building the documentation

```bash
mkdocs build --strict      # build site to site/
mkdocs serve               # local preview at http://127.0.0.1:8000
```

The site is excluded from version control (`site/` is gitignored). The
`docs/` source is committed on `main`; the built site is deployed to
`gh-pages`.

## Updating API and tutorial pages

The API reference (`docs/api.md`) is generated from docstrings via
`mkdocstrings`. Run `mkdocs build` to verify that all referenced symbols
resolve. Tutorial notebooks in `docs/tutorials/` are executed on demand by
`mkdocs-jupyter`; set `execute: false` in `mkdocs.yml` to skip execution
during builds.

## Regenerating figures, tables and numbers

Every figure, table and number in the manuscripts is generated from an archived
artifact in two stages:

```bash
# Stage A: read artifacts, write figure data (JSON with source hashes)
python scripts/figures/extract.py --all
# Stage B: render figures (PDF + PNG + sidecar) from the figure data only
python scripts/figures/render.py --all
# Tables and number macros (shared/generated/results_macros.tex)
python scripts/tables/build_tables.py
# Generated schematic: claim-to-evidence map from the experiment registry
python scripts/figures/schematic_claim_map.py
# All of the above
python scripts/generate_all_figures.py
```

Outputs are written to `docs/manuscripts/bayesbreak-paper/shared/` and mirrored
into the book (`scripts/_paths.py::sync_shared`; check with
`python scripts/check_manuscript_sync.py`). `python scripts/figures/validate_inventory.py`
fails when a figure's sidecar does not name an artifact, or when a real-data figure
was drawn from anything other than the verified raw files. Generators never
modify `results/`.

## Updating the manuscript

The paper is `docs/manuscripts/bayesbreak-paper/main.tex` and the book
`docs/manuscripts/bayesbreak-book/book/main.tex`; build both with
`make -C docs/manuscripts paper book`. Shared statements (`shared/theory/`),
results text (`shared/results/`) and figure and table definitions are written
once in the paper package and mirrored into the book. Each package is an Overleaf
project; always run `scripts/overleaf_sync.sh compare <name>` before `push`.
`python scripts/package_manuscripts.py` writes Overleaf-ready zips and checks
that each compiles in isolation.

Results text quotes numbers only through the macros of
`shared/generated/results_macros.tex`; `python scripts/tables/check_manuscript_numbers.py`
lists numeric literals in the results text that are not macros. Do not adjust
reported numbers manually.

## Experiment runners and diagnostics

`results/` keeps only the outputs that the manuscripts report (`results/README.md`).
First-run runners (`scripts/run_e01..e10_*.py`) remain for the studies whose
outputs are reported directly (E02, E05, E07, E08) and to regenerate a
superseded first run when a rerun's reproduction check is to be repeated. A
registered run (replay, corrective or new design) is entered in
`.claude/skills/bayesbreak-release-audit/protocols/experiments.json` before it
runs and writes to `results/supplemental/<ID>/<sha16>/` through
`scripts/_supplemental.py`:

| Script | Run |
|---|---|
| `run_e01r_replay.py` | E01-R: Gaussian calibration with per-cut boundary and window probabilities |
| `run_e03p_paired.py` | E03-P: design-aware priors on common simulated datasets |
| `run_e04r_replay.py` | E04-R: shared changepoints with own-truth, union and known-group metrics |
| `run_e06_nonconjugate.py --supplemental E06-R` | E06-R: corrected expectation propagation and the error certificate |
| `run_e09r_real_data.py` | E09-R: real data from verified raw files, extended `k_max` ladders |
| `run_e09x_e08m.py --supplemental E09-X` / `E08-M` | declared real-data model sets; held-out prediction on the real data |
| `run_e09c_comparators.py` | E09-C: ruptures, CBS and SMUCE against the E09-R MAP (needs the R environment of `environment.yml`) |
| `run_e10v_vectorized.py` | E10-V: timing grid with the loop and vectorised recursions |
| `run_toy_s3_decision_rules.py`, `run_worked_example.py` | TOY-S3 and EX-1 |

The `diag_*.py` scripts are one-off checks written while the first runs were
prepared (quadrature convergence for the Beta response, the E03 prior and
unit-gap degeneracy, the E04 pooled factorisation, the E05 objective, the E06
approximations); they write nothing under `results/` and are kept as executable
documentation.

Experiment identifiers are for the repository only: `python scripts/check_manuscript_ids.py`
fails if an identifier or output hash reaches either manuscript.

## Publishing GitHub Pages

GitHub Pages is published from the `gh-pages` branch. To deploy an update:

```bash
# 1. Build from main
mkdocs build --strict

# 2. Deploy to gh-pages using mike (preserves branch history)
#    or use the worktree procedure:
git worktree add /tmp/gh-pages gh-pages
rsync -av --delete --exclude='.git' site/ /tmp/gh-pages/
cd /tmp/gh-pages
git add -A
git commit -m "Deploy site from $(git -C /path/to/repo rev-parse --short HEAD)"
git push origin gh-pages
git worktree remove /tmp/gh-pages
```

Do not force-push `gh-pages`. Do not modify `_legacy/` if it exists.

## Validating a release

Before committing to `main`:

1. All tests pass (`pytest tests/`).
2. `mkdocs build --strict` completes without errors.
3. Stored manifests are unmodified (`pytest tests/test_confirmatory_manifest_immutability.py`).
4. Figure and table inventory validates (`python scripts/figures/validate_inventory.py`),
   the registry validates (`python .claude/skills/bayesbreak-release-audit/scripts/validate_protocols.py`)
   the mirrored trees are in sync (`python scripts/check_manuscript_sync.py`) and no
   experiment identifier reaches a manuscript (`python scripts/check_manuscript_ids.py`).
5. Git diff contains no unintended scientific artifact changes.

## Contributing

See [`CONTRIBUTING.md`](https://github.com/osolari/bayesbreak/blob/main/CONTRIBUTING.md)
in the repository root. Bug reports and feature requests: GitHub Issues.
