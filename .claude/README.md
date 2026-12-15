# BayesBreak working instructions

This directory is the only location for active coding-agent instructions. Do not search for older edit plans, archived run histories or auxiliary handoffs. Follow `CURRENT_WORK.md`, `RESULT_POLICY.md`, and `skills/bayesbreak-release-audit/SKILL.md`.

## Canonical sources

- Single-column paper: `docs/manuscripts/bayesbreak-paper/main.tex`.
- Technical book: `docs/manuscripts/bayesbreak-book/book/main.tex`.
- Shared LaTeX resources: `docs/manuscripts/bayesbreak-paper/shared/` (canonical; `scripts/_paths.py sync_shared` mirrors generated figures, tables, macros and the shared theory statements `shared/theory/*.tex` into the book).
- Review workflow: `docs/review/<project>/stepXX/` (reviews, plans and dev reports). These files are allowed in the repository.
- Agent attribution: the AI agent must not be added as a co-author of commits, the paper or the book.
- Experiment definitions: `skills/bayesbreak-release-audit/protocols/experiments.json` with its `references/experiment_protocols.md`.
- Pending scientific tasks and publication gates: `CURRENT_WORK.md`.
- Retention / regeneration decisions for existing paper results: `RESULT_POLICY.md`.

## Methodological invariants

Preserve the generalized exponential-family framework, proper block marginalization, normalized partition priors, sum-product posterior calculations, max-sum joint MAP, irregular-design priors, shared-boundary pooling, and the **finite-template score-clustering/MM** objective. Do not substitute generative EM without explicit approval. Enforce family-specific observation descriptors and do not mix ordinary precision/exposure with arbitrary likelihood powers. Keep proofs adjacent to theorem statements. Do not invent results. Both publications use the same verified results.

Real-data loaders never substitute simulated data; vendored raw files in `data/raw/` are SHA-256 verified. Supplemental runs are registered before they run (see `results/README.md`). `results/` keeps only the outputs the manuscripts report; a superseded output is deleted when its replacement lands. Experiment identifiers and output hashes never appear in the manuscripts (`scripts/check_manuscript_ids.py`).

Environment: `environment.yml` (Python 3.13, R 4.5, rpy2, DNAcopy) plus `scripts/setup_r_packages.sh` (stepR, lowpassFilter), or `bash setup_env.sh --full`; container recipe `docker/Dockerfile` (examples in `docker/README.md`). Run the R comparators only in that environment.

Run `python .claude/skills/bayesbreak-release-audit/scripts/validate_protocols.py`, `python .claude/skills/bayesbreak-release-audit/scripts/check_active_repository.py`, `python scripts/check_manuscript_ids.py`, and both LaTeX build targets after changing sources. Document actual failures in the current task report, not in new phase/history files.
