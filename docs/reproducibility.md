# Reproducibility and experiments

The single-column paper source is `docs/manuscripts/bayesbreak-paper/main.tex` and the companion technical book is `docs/manuscripts/bayesbreak-book/book/main.tex`. Build commands:

```bash
make -C docs/manuscripts paper
make -C docs/manuscripts book
python scripts/package_manuscripts.py   # Overleaf and arXiv zips, each compiled in isolation
```

## Experiments

The protocols of the studies were written before execution in `.claude/skills/bayesbreak-release-audit/protocols/experiments.json` and `references/experiment_protocols.md`. `results/` holds only the outputs that the manuscripts report: first runs that a registered rerun superseded were removed in release 2.2.0. Reruns and additions (replay, corrective or new) carry a reason and an acceptance criterion, are registered before they run and are written to `results/supplemental/<ID>/<config_sha16>/` by `scripts/_supplemental.py`. `results/README.md` lists every output with its runner, and `results/registry.json` (from `scripts/build_registry.py`) maps every manuscript asset to its output.

## Environment

`environment.yml` (Python 3.13, R 4.5, rpy2, DNAcopy) with `scripts/setup_r_packages.sh` (stepR, lowpassFilter) is the environment of the release runs; `bash setup_env.sh --full` creates it, and `docker/Dockerfile` builds it as a container (examples in `docker/README.md`). Each output's `manifest.json` records the environment it ran in.

Run the validators before and after any change:

```bash
python .claude/skills/bayesbreak-release-audit/scripts/check_active_repository.py
python .claude/skills/bayesbreak-release-audit/scripts/validate_protocols.py
pytest -q
```

## Real data

The well-log, array CGH and methylation files are vendored in `data/raw/` with their sources, licences and SHA-256 checksums; the loaders verify the checksum and return simulated data only when called with `allow_simulated=True`. The S&P 500 loader needs network access and is not used by the manuscripts.

## Figures, tables and numbers

`python scripts/generate_all_figures.py` regenerates every figure, table and number macro from the artifacts in a few seconds; it fits no model. See `docs/manuscripts/bayesbreak-paper/shared/FIGURES.md` for the pipeline and the plot style, and `.claude/RESULT_POLICY.md` for the rules on reported numbers. Never edit a reported number by hand.
