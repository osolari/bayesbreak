# BayesBreak: one active research workflow

Read only the following authoritative files at the start of a Claude Code session:

1. `.claude/README.md` for navigation and fixed methodological requirements.
2. `.claude/CURRENT_WORK.md` for outstanding code, manuscript and experiment tasks.
3. `.claude/RESULT_POLICY.md` before changing any reported number, figure or table.
4. `.claude/skills/bayesbreak-release-audit/SKILL.md` and its E00-E10 protocol references when implementing or running experiments.

The only maintained paper is `docs/manuscripts/bayesbreak-paper/main.tex` (single column). The companion book is `docs/manuscripts/bayesbreak-book/book/main.tex`. Each is a self-contained Overleaf project with its own `shared/` copy; generated figures, tables, macros and shared theory statements are produced in the paper's `shared/` and mirrored into the book by `scripts/_paths.py` (`sync_shared`). Build: `make -C docs/manuscripts paper` or `make -C docs/manuscripts book`. Do not introduce an alternate paper, a history directory or competing experiment definitions. Reviews and plans live only under `docs/review/<project>/stepXX/`. Supplemental runs are registered in `experiments.json` before they run and write to `results/supplemental/<ID>/` (see `results/README.md`). The AI agent must not be added as a co-author. Preserve all existing verified results under their stated models and leave unrun figures/tables labeled Planned. No new experiment is completed until actually executed and checked.

Source code is in `src/bayesbreak/`; tests are in `tests/`. Work on the current code and E00-E10 specifications, not on hypothetical migrations or historical tasks.

## Manuscripts (docs/manuscripts/)
Each package is connected to an Overleaf project over Overleaf's git integration: develop here,
review on Overleaf. Tool `scripts/overleaf_sync.sh` (mirror clone + rsync), registry
`docs/manuscripts/overleaf-projects.tsv`, mirrors under gitignored `.overleaf/`.

Always `overleaf_sync.sh compare <name>` before `push` — push mirrors with `--delete` and will
destroy Overleaf-only files. Full detail: the `overleaf` skill (`.claude/skills/overleaf.md`).
