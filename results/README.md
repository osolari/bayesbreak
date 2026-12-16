# Stored outputs behind the manuscripts

This directory holds only the runs whose numbers, figures and tables appear in
the current paper and book. Superseded first runs were removed in release
2.2.0; the release notes list them.

## Layout

| Path | Study (internal ID) | Runner |
|---|---|---|
| `confirmatory/E00_exact/03a4d1c38bfe08c1/` | exactness against enumeration and quadrature (E00) | `tests/test_confirmatory_E00_oracles.py` (writes a fresh copy to a temporary directory and compares it with this one) |
| `confirmatory/E02_family_portability/621e2f1812b22ffa/` | five observation families (E02) | `scripts/run_e02_family_portability.py` |
| `confirmatory/E05_latent_templates/d33f1c5e067d38ff/` | latent templates (E05) | `scripts/run_e05_latent_templates.py` |
| `confirmatory/E07_misspecification/a038ac8e7e4a17b9/` | misspecification and missing data (E07) | `scripts/run_e07_misspecification.py` |
| `confirmatory/E08_posterior_prediction/a23d9fe92c02724c/` | prediction on simulated data (E08) | `scripts/run_e08_posterior_prediction.py` |
| `supplemental/E01-R/805b1ff102fbebd4/` | Gaussian calibration and recovery, count-prior ablation | `scripts/run_e01r_replay.py` |
| `supplemental/E03-P/884d7574c3848540/` | irregular designs, priors compared on the same datasets | `scripts/run_e03p_paired.py` |
| `supplemental/E04-R/7c87628f8b1d0fc2/` | shared changepoints with own-boundary, union and oracle scoring | `scripts/run_e04r_replay.py` |
| `supplemental/E06-R/4819fbd96afe4fd7/` | nonconjugate blocks with the corrected EP normaliser | `scripts/run_e06_nonconjugate.py --supplemental E06-R` |
| `supplemental/E09-R/8415f21f2d8b6fd5/` | real data, resolved `k_max` ladders | `scripts/run_e09r_real_data.py` |
| `supplemental/E09-X/3c1e9a3a64c92053/` | declared real-data model sets | `scripts/run_e09x_e08m.py --supplemental E09-X` |
| `supplemental/E08-M/c9740fa8537a0e21/` | held-out prediction on the real data | `scripts/run_e09x_e08m.py --supplemental E08-M` |
| `supplemental/E09-C/7e7d11bb5b1a6c2a/` | other segmentation methods (ruptures, CBS, SMUCE) | `scripts/run_e09c_comparators.py` (needs the R environment) |
| `supplemental/E10-V/329a7c723956c7e1/` | time and memory, loop and vectorised recursions | `scripts/run_e10v_vectorized.py` |
| `supplemental/TOY-S3/4569062dfcbd9c53/` | three boundary summaries that differ | `scripts/run_toy_s3_decision_rules.py` |
| `supplemental/EX-1/7866f8a2d443b35f/` | worked Gaussian example | `scripts/run_worked_example.py` |
| `registry.json` | every figure and table of both manuscripts with its definition, generator and source files | `scripts/build_registry.py` |

Experiment identifiers are internal to the repository. The manuscripts name
studies by what they test and never print an identifier or a hash
(`scripts/check_manuscript_ids.py`).

Every output directory holds `manifest.json` (configuration and its SHA-256,
environment, seed scheme, source hashes, registry reason), the metrics files
named in the registry and, where applicable, compressed per-replicate arrays.
Outputs are never edited; a changed configuration writes a new directory.

`REPRODUCTION.md` records that every output was executed again with the
release code and reproduced (2026-12-16).

## Reruns of superseded first runs

Several studies are reported from a rerun (`-R`, `-P`, `-V`) of a first run
that was removed. The rerun is self-contained: it regenerates its data from
the same seeds. Its reproduction check against the first run is skipped
unless that run is regenerated first with the original runner
(`scripts/run_e01_gaussian_calibration.py`, `run_e03_irregular_design.py`,
`run_e04_shared_boundary.py`, `run_e06_nonconjugate.py`, `run_e09_real_data.py`,
`run_e10_scaling.py`); the stored reruns record that the check passed when
they were made.

## From outputs to the manuscripts

`scripts/figures/extract.py` (outputs to figure data),
`scripts/figures/render.py` (figure data to PDF) and
`scripts/tables/build_tables.py` (tables and the number macros of
`shared/generated/results_macros.tex`) write into
`docs/manuscripts/bayesbreak-paper/shared/` and mirror the generated trees
into the book package. `python scripts/generate_all_figures.py` runs all of
them. A missing output stops the build; nothing is skipped silently.
