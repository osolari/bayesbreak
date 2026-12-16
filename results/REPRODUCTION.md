# Reproduction of the stored outputs with the release code (2.2.0)

On 2026-12-16 every output under `results/` was executed again, unchanged
and with its documented runner (`results/README.md`), in a copy of the
repository at the release state of the code. The new outputs were compared
field by field with the stored ones. Times, dates, paths, environment and
source-hash fields were left out of the comparison. A value counts as
different when it differs by more than 1e-12 absolutely and by more than
1e-9 relative to the larger value.

Code: `src/bayesbreak` (all `.py`) SHA-256 `fe78eb203fdd506aee75d77b48632fe83d37914ef067a4625a8c812f8fb67a6e`.
Environment: Python 3.13.18, numpy 2.5.5, scipy 1.18.1, Linux x86-64, one
BLAS thread; R 4.5 with DNAcopy 1.86.0 and stepR 2.1-11 for the comparison
with other methods (`environment.yml`). The confirmatory outputs E02, E05, E07
and E08 were first produced on macOS (arm64) with Python 3.12.

| Output | Values compared | Largest relative difference | Result |
|---|---:|---:|---|
| `confirmatory/E00_exact/03a4d1c38bfe08c1` | 416 tests; every oracle check | within 1e-12 (test tolerance) | reproduced |
| `confirmatory/E02_family_portability/621e2f1812b22ffa` | 783 | 1.4e-6, on a quadrature-convergence check of size 1.5e-8 (absolute difference 2e-14) | reproduced |
| `confirmatory/E05_latent_templates/d33f1c5e067d38ff` | 16,056 | 1.1e-14 | reproduced |
| `confirmatory/E07_misspecification/a038ac8e7e4a17b9` | 47,308 | 4.0e-12 | reproduced |
| `confirmatory/E08_posterior_prediction/a23d9fe92c02724c` | 24,050 | 5.9e-10 | reproduced |
| `supplemental/E01-R/805b1ff102fbebd4` | 4,600,149 | 0 | reproduced exactly |
| `supplemental/E03-P/884d7574c3848540` | 64,104 | 0 | reproduced exactly |
| `supplemental/E04-R/7c87628f8b1d0fc2` | 12,555 | 0 | reproduced exactly |
| `supplemental/E06-R/4819fbd96afe4fd7` | 33,729 | 1.2e-11 | reproduced |
| `supplemental/E09-R/8415f21f2d8b6fd5` | 153,967 | 0 | reproduced exactly (see note 1) |
| `supplemental/E09-X/3c1e9a3a64c92053` | 179,647 | 0 | reproduced exactly |
| `supplemental/E08-M/c9740fa8537a0e21` | 1,452 | 0 | reproduced exactly |
| `supplemental/E09-C/7e7d11bb5b1a6c2a` | 374 | 0 | reproduced exactly |
| `supplemental/E10-V/329a7c723956c7e1` | 97 non-timing values | 4.9e-5 (traced memory, a few hundred bytes) | reproduced; times vary (note 2) |
| `supplemental/TOY-S3/4569062dfcbd9c53` | 183 | 0 | reproduced exactly |
| `supplemental/EX-1/7866f8a2d443b35f` | 1,219 | 0 | reproduced exactly |

No reported number changes at the precision printed in the manuscripts, so
no output was replaced.

1. The current `run_e09r_real_data.py` describes its data check against the
   data hashes stored in the runner instead of the removed first run, so its
   configuration hash, and with it the output directory, is now
   `cbdc73630d3ba125`. All values are identical. The stored directory is kept
   because it also records the reproduction of the removed first run
   (`reproduction_rel_err`).
2. Times of the second execution, stored first: speed-up of the vectorised
   recursions at n = 2048, k_max = 20, 4.3 and 4.0; at n = 128, 73 and 54;
   log-log slope over n = 512 to 2048, 2.36 and 2.34 (loop implementation
   1.29 and 1.26); complete fit at n = 2048, 4.71 s and 5.01 s; at n = 4096,
   16.14 s and 18.23 s. Peak memory and the loop/vectorised agreement
   (4.5e-13) were the same.

`scripts/run_e02_family_portability.py` and `scripts/run_e01_gaussian_calibration.py`
stopped at their own figure step because the figure style module was
rewritten in this release. They now skip that figure with a warning, as the
other first-run runners already did. The manuscript figures come from
`scripts/figures/render.py`.
