# Results and their scope

The reported results are those of the paper (`docs/manuscripts/bayesbreak-paper`, Section 9) and the book (Chapters 13 and 14). Every number there is generated from a stored output under `results/` (see `results/README.md` and `results/registry.json`); this page lists what each study tested and where its numbers come from, without repeating them. The internal identifiers in the first column are used in the repository only; the manuscripts name the studies.

| ID | What it tests | Output |
|---|---|---|
| E00 | Recursions, normalisers, boundary probabilities and moments against exhaustive enumeration and one-dimensional quadrature | `confirmatory/E00_exact` |
| E01-R | Calibration of boundary probabilities and recovery for Gaussian data; count-prior ablation | `supplemental/E01-R` |
| E02 | The same recursions with five observation families | `confirmatory/E02_family_portability` |
| E03-P | Design-aware partition priors on an irregular design, compared on the same datasets | `supplemental/E03-P` |
| E04-R | Exact pooling of sequences that share changepoints, and what happens when some do not | `supplemental/E04-R` |
| E05 | Finite-template score clustering: recovery, collapse under weak separation, monotone ascent | `confirmatory/E05_latent_templates` |
| E06-R | Nonconjugate block scores (Laplace, Jaakkola--Jordan, expectation propagation) against quadrature; error certificate | `supplemental/E06-R` |
| E07 | Misspecified observation models and missing data | `confirmatory/E07_misspecification` |
| E08 | Held-out prediction on simulated data | `confirmatory/E08_posterior_prediction` |
| E09-R, E09-X, E08-M, E09-C | Well-log, array CGH and methylation data: resolved segment counts, declared model sets, held-out prediction, agreement with other methods (ruptures, CBS, SMUCE) | `supplemental/E09-R`, `E09-X`, `E08-M`, `E09-C` |
| E10-V | Computation time and memory of the loop and vectorised recursions | `supplemental/E10-V` |
| EX-1, TOY-S3 | Worked example; three boundary summaries that differ | `supplemental/EX-1`, `TOY-S3` |

## Scope

- Simulation results hold for the stated generating models, priors and designs.
- The real datasets have no annotated boundaries; reported boundaries are posterior summaries of the fitted models. Agreement with other methods' change points is agreement, not accuracy.
- Evidence is compared only within one observation model and partition-prior family; observation models are compared by held-out prediction on identical splits.
- CGH analyses use probe indices; no arm-level copy-number statements are made.
- The S&P 500 series is not analysed; wild binary segmentation and a Fearnhead-type sampler were not run.
