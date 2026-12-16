# BayesBreak: outstanding work

**State (2026-12-16).** Release 2.2.0 is one arXiv replacement of the paper (decision D0, option b) together with the companion book. Code corrections, new families, registered runs, the figure pipeline, schematics and both manuscripts are updated, committed on `main` and pushed to GitHub; both Overleaf projects are pushed. Every stored output was re-executed with the release code (`results/REPRODUCTION.md`). Remaining: tag `v2.2.0`, publish the GitHub release (this triggers the PyPI upload and the Zenodo version under concept DOI 10.5281/zenodo.23711343), and replace the arXiv version. Superseded outputs have been deleted (see `RESULT_POLICY.md`); experiment IDs no longer appear in either manuscript. The review process (`docs/review/bayesbreak/step01/`) has not started.

## Reported runs

`RESULT_POLICY.md` lists every output behind the manuscripts. Runs added for this release:

| ID | Type | Output | Status |
|---|---|---|---|
| E01-R | replay | `805b1ff102fbebd4` | done; 856 first-run values reproduced before the first run was removed |
| E03-P | corrective | `884d7574c3848540` | done; 100 datasets per gap width and template, each analysed under all five priors |
| E04-R | replay | `7c87628f8b1d0fc2` | done; 516 first-run values reproduced |
| E06-R | corrective | `4819fbd96afe4fd7` | done; reference, Laplace and JJ columns of the first run reproduced |
| E08-M | new | `c9740fa8537a0e21` | done; 10 interior blocks per dataset, every declared model |
| E09-R | corrective | `8415f21f2d8b6fd5` | done; 31 of 31 first-run fits reproduced; every ladder resolved except the Beta-response methylation fit with a uniform count prior (truncated at n/4) |
| E09-X | new | `3c1e9a3a64c92053` | done |
| E09-C | new | `7e7d11bb5b1a6c2a` | done; ruptures, CBS (DNAcopy 1.86.0) and SMUCE (stepR 2.1-11) in the conda environment of `environment.yml` |
| E10-V | replay | `329a7c723956c7e1` | done; loop and vectorised recursions agree in all 15 cells; n = 4096 added |
| TOY-S3, EX-1 | new | `4569062dfcbd9c53`, `7866f8a2d443b35f` | done |

## Outstanding

- [ ] **Review process.** Start step 01 of the review workflow on the updated manuscripts (report session reviews, dev session executes the resulting plans).
- [ ] **Docker image.** `docker/Dockerfile` has not been built in a Docker daemon yet; build it once on a machine with Docker and run the examples of `docker/README.md`.
- [ ] **CGH coordinates.** CGH analyses use probe indices; no probe-to-chromosome map is applied, so no arm-level statements are made.
- [ ] **Release.** Set the version and date in both `shared/metadata.tex`, `CITATION.cff` and `.zenodo.json` (still 2.1.0); build both packages from a clean checkout and read every page; `scripts/overleaf_sync.sh compare all` before any push; `python scripts/package_manuscripts.py` for the Overleaf and arXiv zips; arXiv comments field from the 2.2.0 manuscript entry of `CHANGELOG.md`; tag the software release that produced the outputs.

## Gates before release

`pytest -q` (fast and slow), `python .claude/skills/bayesbreak-release-audit/scripts/validate_protocols.py`, `python .claude/skills/bayesbreak-release-audit/scripts/check_active_repository.py`, `python scripts/build_registry.py --check`, `python scripts/figures/validate_inventory.py`, `python scripts/tables/check_manuscript_numbers.py`, `python scripts/check_manuscript_sync.py`, `python scripts/check_manuscript_ids.py`, and `make -C docs/manuscripts paper book` with no undefined references and no overfull boxes.

## Release acceptance

Both manuscripts compile from `docs/manuscripts/`; the paper is single column with proofs immediately below every theorem-like statement and no em dashes; British spelling (`scripts/british_spelling.py` reports no replacements); no experiment identifier or output hash in either manuscript. No stale plan or history directory, duplicate source, superseded output, unregistered result or unsupported claim.
