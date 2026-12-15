# BayesBreak in Docker

`docker/Dockerfile` builds the environment of `environment.yml` (Python 3.13,
numpy, scipy, scikit-learn, ruptures, R 4.5, rpy2, Bioconductor DNAcopy) on
Ubuntu 24.04, adds the R packages that conda-forge does not provide for R 4.5
(`stepR` 2.1-11 and `lowpassFilter` 1.0-2, via `scripts/setup_r_packages.sh`),
and installs BayesBreak from the source tree in editable mode. Every command
runs inside the activated environment.

| Target | Contents | Typical size |
|---|---|---|
| `base` (default) | library, tests, experiment runners, Python and R comparators | about 3 GB |
| `manuscripts` | `base` plus TeX Live (pdfLaTeX, latexmk, poppler) for the paper and the book | about 4.5 GB |

The recipe has not yet been built in a Docker daemon (the development
container has none); its steps are the ones used to create the conda
environment that produced the comparator run. Report any build failure with
the full log.

## Build

From the repository root:

```bash
docker build -f docker/Dockerfile -t bayesbreak:2.2.0 .
docker build -f docker/Dockerfile --target manuscripts -t bayesbreak:2.2.0-tex .
```

## Run

The image contains a copy of the repository at `/work/bayesbreak`. To read
from and write to your checkout instead, bind-mount it there and run as your
own user so that new files are yours:

```bash
alias bb='docker run --rm -it -v "$PWD":/work/bayesbreak --user "$(id -u):$(id -g)" bayesbreak:2.2.0'
alias bbtex='docker run --rm -it -v "$PWD":/work/bayesbreak --user "$(id -u):$(id -g)" bayesbreak:2.2.0-tex'
```

Interactive shell:

```bash
docker run --rm -it bayesbreak:2.2.0
```

Fit a model:

```bash
docker run --rm bayesbreak:2.2.0 python - <<'PY'
import numpy as np
from bayesbreak import BayesBreakGaussian
rng = np.random.default_rng(0)
y = np.r_[rng.normal(0, 0.3, 80), rng.normal(2, 0.3, 60), rng.normal(-1, 0.3, 60)]
X = np.arange(y.size).reshape(-1, 1)
seg = BayesBreakGaussian(k_max=10).fit(X, y)
print("segments:", seg.k_map_, "boundaries:", seg.map_boundaries_.tolist())
PY
```

Compare with circular binary segmentation and SMUCE (R) and PELT (Python):

```bash
docker run --rm bayesbreak:2.2.0 python - <<'PY'
import numpy as np
from bayesbreak.baselines import segment_with
rng = np.random.default_rng(1)
y = np.r_[rng.normal(0, 1, 100), rng.normal(3, 1, 100), rng.normal(0, 1, 100)]
for method in ("cbs", "smuce", "pelt"):
    kw = {"penalty": 3 * np.log(y.size)} if method == "pelt" else {}
    r = segment_with(method, y, **kw)
    print(f"{method:6s} {r.package} {r.package_version}: boundaries {r.boundaries.tolist()}")
PY
```

Tests (the slow tests take several minutes; tests marked `network` need internet access):

```bash
docker run --rm bayesbreak:2.2.0 pytest -q -m "not slow and not network"
docker run --rm bayesbreak:2.2.0 pytest -q -m "slow and not network"
```

Repository checks:

```bash
bb python .claude/skills/bayesbreak-release-audit/scripts/validate_protocols.py
bb python scripts/build_registry.py --check
bb python scripts/check_manuscript_ids.py
```

Rerun the comparison with other methods on the real data (writes
`results/supplemental/E09-C/<hash>/` in your checkout; about one minute):

```bash
bb python scripts/run_e09c_comparators.py
```

Any other registered run works the same way, for example the timing study
(about an hour on two cores):

```bash
bb python scripts/run_e10v_vectorized.py
```

Regenerate every figure, table and number macro from the stored outputs, then
build and package the manuscripts:

```bash
bbtex python scripts/generate_all_figures.py
bbtex make -C docs/manuscripts paper book        # PDFs in docs/manuscripts/build/
bbtex python scripts/package_manuscripts.py      # Overleaf and arXiv zips in docs/manuscripts/dist/
```

Timings measured in a container depend on the host and on the CPU limits of
the container; the image fixes BLAS and OpenMP to one thread, as in the
timing study.
