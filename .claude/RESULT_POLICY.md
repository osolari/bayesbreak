# Reported results: provenance and permitted use

Every number, figure and table in the paper and the book is generated from a stored output under `results/` by `scripts/figures/extract.py`, `scripts/figures/render.py` and `scripts/tables/build_tables.py`. Numbers in the prose are LaTeX macros from `shared/generated/results_macros.tex`; each macro carries the output path and field it came from. Never type a reported number by hand; never edit a generated file. To change a number: fix the code, register the run, execute it, and regenerate.

## Rules

1. `results/` holds only the outputs that the current manuscripts report (table below). A superseded output is deleted in the same change that replaces it, so that no reader or agent can cite it by mistake. The registry entry of the superseded run stays, with `reported_by` naming its replacement and `first_run_artifact_retained: false`.
2. Outputs are immutable. A correction or extension is a registered run in `experiments.json` (`type`: `replay`, `corrective` or `new`) with a `reason` and an `acceptance` criterion, written to `results/supplemental/<ID>/<sha16>/` by `scripts/_supplemental.py`.
3. A rerun must reproduce the values it shares with the run it replaces before any new column is used. Its runner skips that check when the replaced output is absent; regenerate the replaced output with its original runner to repeat the check.
4. Experiment identifiers (E00-E10, E01-R, ..., EX-1, TOY-S3) and output hashes never appear in the manuscripts. Studies are named by what they test and referred to by section (`sec:e00` ... `sec:e10`). `scripts/check_manuscript_ids.py` enforces this.
5. A result is cited under the observation model, prior and design that produced it. Evidence is compared only within one observation model and partition-prior family; across observation models, held-out log scores on identical splits are used.
6. Fits whose posterior puts mass `P(k_max | y) >= 0.01` on the largest allowed count are reported as truncated; the count is then a lower bound.
7. Agreement with another method's boundaries is agreement, not accuracy. The real datasets have no annotated boundaries.
8. Figures, tables and macros not produced by the current generators are removed by `scripts/retire_assets.py`; `scripts/build_registry.py --check` fails if a manuscript asset has no source output. The generators fail, rather than skip, when an output is missing.

## Outputs behind the manuscripts

| Study | Output | Used for |
|---|---|---|
| exactness (E00) | `confirmatory/E00_exact/03a4d1c38bfe08c1` | table of oracle errors |
| calibration and recovery (E01-R) | `supplemental/E01-R/805b1ff102fbebd4` | equal-mass ECE (recomputed from the stored per-cut probabilities), logit-bin calibration, recovery table, count-prior ablation |
| observation families (E02) | `confirmatory/E02_family_portability/621e2f1812b22ffa` | recovery table and figure |
| irregular designs (E03-P) | `supplemental/E03-P/884d7574c3848540` | paired prior comparison including the Poisson gap hazard |
| shared changepoints (E04-R) | `supplemental/E04-R/7c87628f8b1d0fc2` | common/own/union scoring and known-group pooling |
| latent templates (E05) | `confirmatory/E05_latent_templates/d33f1c5e067d38ff` | table and figure |
| nonconjugate blocks (E06-R) | `supplemental/E06-R/4819fbd96afe4fd7` | corrected EP normaliser, signed errors, certificate |
| misspecification (E07) | `confirmatory/E07_misspecification/a038ac8e7e4a17b9` | table and figure |
| prediction, simulated (E08) | `confirmatory/E08_posterior_prediction/a23d9fe92c02724c` | log-score gains; coverage split by window type |
| real data (E09-R, E09-X) | `supplemental/E09-R/8415f21f2d8b6fd5`, `supplemental/E09-X/3c1e9a3a64c92053` | k_max ladders to resolution; declared model sets and figures |
| prediction, real data (E08-M) | `supplemental/E08-M/c9740fa8537a0e21` | held-out comparison of declared models |
| other methods (E09-C) | `supplemental/E09-C/7e7d11bb5b1a6c2a` | ruptures PELT/Dynp/BinSeg, CBS (DNAcopy), SMUCE (stepR) against the MAP boundaries |
| time and memory (E10-V) | `supplemental/E10-V/329a7c723956c7e1` | timings of the loop and vectorised recursions, memory, n = 4096 |
| worked example, decision toy | `supplemental/EX-1/7866f8a2d443b35f`, `supplemental/TOY-S3/4569062dfcbd9c53` | worked Gaussian example and the decision figure |

Removed in release 2.2.0 (superseded; listed in `CHANGELOG.md`): the first runs of E01, E03, E04, E06, E09 and E10, the older E02 and E08 runs, the unregistered E09 supplements, E09-B (replaced by E09-C) and `docs/revision_artifacts/`.

## Exclusions

The S&P 500 series is not analysed (no verifiable source in the execution environment); no simulated series is labelled as real data. CGH positions are probe indices, not genomic coordinates; no arm-level copy-number claims are made. Wild binary segmentation and a Fearnhead-type sampler were not run.
