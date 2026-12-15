# Review of PLANS_01 to PLANS_03

Method: each plan item was checked against (1) the evidence in `REVIEW.md` and the repo, (2) dependency order, (3) conflicts with `.claude/RESULT_POLICY.md`, `CLAUDE.md` and the stated workflow, (4) statistical validity of the proposed analyses (selection after seeing data, pairing, metric choice), (5) user-facing breakage in the library, (6) whether acceptance criteria are testable, (7) ownership between report and dev sessions. Findings PR-x below; "applied" means the plans in this folder already contain the amendment.

## Findings and amendments

| ID | Finding on the draft plans | Amendment | Status |
|---|---|---|---|
| PR-1 | The draft mixed integrity fixes with long strengthening work. The public v2.1.0 shows simulated data as real-data results (S0-1); tying the correction to new families, theory and replays delays it by weeks. | Track A (integrity and correctness, minimal reruns: E06-R, E09-R, comparator fix, figure pipeline) vs Track B1 (strengthening for the same release if time allows) vs B2 (optional). Decision D0 chose a single combined replacement (b), so the split now orders the work and gates the release. | applied (all plans, README) |
| PR-2 | Real-data model changes (counts for methylation, NIG for well-log and CGH) are motivated by misfit already seen. Without safeguards this is selection after seeing data. | Model sets written into `experiments.json` before any fit; every declared model reported, including the originals; evidence compared only within an observation model; cross-model comparison by held-out log score on identical splits; E08-M widened to all three datasets to supply that rule; text labels the refinements as model criticism. | applied (PLANS_03 E09-X, E08-M; PLANS_01 M2.4) |
| PR-3 | Corrective reruns change reported numbers, which `RESULT_POLICY.md` forbids ("do not rerun confirmatory experiments to change reported numbers"). | D6 amends the policy: replays (same config and seeds, extended outputs, must reproduce stored metrics) and corrective runs (new artifact, parent link, reason, superseded columns listed). Originals stay immutable; R0.6 rewrites the policy files. | applied |
| PR-4 | "Bitwise identical" acceptance for replays is fragile across numpy versions and platforms (the test suite already shows a `4.4e-16` vs `0` divergence). | Acceptance is `1e-12` relative in the locked `uv.lock` environment, with the environment recorded in the manifest. | applied |
| PR-5 | Extended `k_max` ladders may never resolve the Beta-response methylation fit. | Declared ceiling `k_max <= n/4`; a fit still truncated at the ceiling is reported as truncated with its criterion. | applied |
| PR-6 | Correcting the Poisson hazard interval (T5) changes the premise of "Score preservation under grid refinement": refining an observation gap splits its integrated intensity across sub-cuts, so "each retained boundary keeps its hazard factor" no longer holds automatically. | Re-derivation item under T5 in PLANS_01 M3. | applied |
| PR-7 | Draft estimated Beta-Binomial overdispersion by moments across CpGs, which needs the segmentation it is meant to inform. | Type-II maximum likelihood over a declared grid using the full DP evidence, with the evidence profile reported. | applied (R2.4) |
| PR-8 | E03-P adds a Poisson-gap prior; its intensity was unspecified, inviting tuning. | Intensity fixed before the run so the prior expected number of changes equals `k*-1`. | applied |
| PR-9 | Draft changed `score()` to reject out-of-support coordinates and changed the default count prior. Both are silent behaviour changes for users (cross-validation would error; fitted segmentations would shift). | Keep library defaults; fix contradictory docstrings; the manuscript states the defaults exactly (M1.12). | applied (R1.5, R1.6, PLANS_01 M1.12) |
| PR-10 | Book synchronisation would duplicate every theorem and proof, recreating drift. | Shared theorem snippets `shared/theory/<label>.tex` synced into both packages; numbers via generated macros. | applied (M7.1, M0.2, R4.2, R4.3) |
| PR-11 | Report and dev sessions both write under `shared/`. | Ownership table in `README.md`: dev owns `shared/generated/`, `shared/figures/results|data|defs`, `shared/tables/**`; report owns prose, `shared/theory/`, TikZ sources, components. | applied |
| PR-12 | Cleanup and `git` operations on the user's machine need deletion permission for the repo folder (deletion is off by default there; git also deletes lock files). | Operational note in PLANS_03; request once at R0.5. | applied |
| PR-13 | Draft accepted "R baselines unavailable" as permanent. CBS is the standard comparator for array CGH and installs from conda without root. | E09-C (Track B1, decision D16). | applied |
| PR-14 | Event-window calibration was specified as a sum of marginals, which double counts when several boundaries fall in the window. | Exact window-event probability from block-cover sums (one minus the probability that one segment covers the window), implemented in R1.6 and stored by E01-R. | applied |
| PR-15 | New theory (T1 to T6) could enter the paper unchecked. T1 was derived here (factorisation, bijection of the simplex with `Z = (sum_h pi'_h/w_h)^{-1}`, Jensen); T2 requires correct specification and integrable `D_s(t)`; T3 and T4 follow from monotone scaling of path weights. | R2.7 numerical tests are a prerequisite for M3.1; T2 stated with its integrability and correct-specification hypotheses. | applied |
| PR-16 | The "union of boundaries" explanation for the E04 plateau at 0.667 is a hypothesis; the artifact cannot confirm it. | M4.7 uses it only if E04-R confirms it. | applied |
| PR-17 | Draft required E09-R raw-data hashes to equal those in the E09 manifest; the manifest records none (`real_data_ok: true` only). | Reproduction of summary numbers is the link; mismatch triggers a data-version investigation; E09-R records hashes. | applied |
| PR-18 | One REVIEW sentence asserted how the well-log data are "classically" analysed without a checked source. | Reworded to what the paper lacks. | applied |
| PR-19 | No effort sizing; hard to schedule the D0 choice. | Sizing table in `README.md`. | applied |
| PR-20 | M6.6 spelling conversion could touch bibliography titles and code identifiers. | Scripted pass with a reviewed word list; bibliography and code excluded. | applied |
| PR-21 | F-R3 under Track A uses the old Beta-response model, which may remain truncated. | Caption must state truncation and the criterion; the count model (B1) is the substantive fix. | open: enforce at execution |
| PR-22 | The plans assume E09 configurations are fully recoverable from `scripts/run_e09_real_data.py` and the manifest `config_sha256`. | Dev session verifies by recomputing the config hash before E09-R. | open: verify at R3 start |

## Residual risks

1. **Compute budget.** E09-R ladders with the current `O(k_max n)` interpreter loop may be slow at `n=4050` and `k_max` in the hundreds. Trigger: if any ladder exceeds its declared budget, R2.5 (vectorisation) moves into Track A.
2. **Reproduction drift.** Laplace, JJ and quadrature columns of E06 must reproduce before E06-R can supersede only the EP column; if they do not, the whole E06 is re-reported from E06-R with the reason documented.
3. **Data licences** for vendoring the three raw files are unchecked.
4. **Stress study.** If an archived run of the 400-dataset study exists outside the repo, D8 can keep it; otherwise it is removed.
5. **Book scope (D5).** Full synchronisation roughly doubles manuscript work in Track B1 unless shared snippets and macros are adopted first.
6. **Hazard correction scope.** If D9 keeps the cell-interval definition, the manuscript must define it as a snap-to-edge model and stop calling it the occupancy model of the gap; the inconsistency with E03 must then be explained.

## Items checked and left unchanged

- E00 text and oracle: supported by `03a4d1c38bfe08c1` and the oracle test; no change beyond wording.
- E05, E07, E10 numbers: spot-checked against artifacts (E05 duplicate-template rates 0.72 and 0.98 at `Delta=0.5, S=48`; E07 F1 0.918, 0.804, 0.709; E10 3.25 s and 500 MB at `n=2048, k_max=20`), all consistent; full verification happens automatically once numbers come from macros (R4.3). The E07 MCAR contrast (0.767 to 0.804) has overlapping intervals ([0.721, 0.814] and [0.758, 0.848]), which supports removing the causal sentence (M4.6).
- Exact recursions in `dp.py`: correct against the paper's equations on inspection and by the E00 oracle; only performance work (R2.5) is proposed.
- Pooling and normaliser code paths: minimum-length constraints enter `log_g` and `compute_log_C_k` consistently (basis for T6 and M1.11).
