# Figures, tables and reported numbers

Everything under `shared/figures/data`, `shared/figures/results`, `shared/tables/results` and `shared/generated` is generated; do not edit it. The paper's `shared/` tree is canonical and `scripts/_paths.py` (`sync_shared`) mirrors it into the book.

## Pipeline

| Step | Script | Reads | Writes |
|---|---|---|---|
| extract | `scripts/figures/extract.py` | archived artifacts under `results/`, verified raw files in `data/raw/` | `shared/figures/data/<fig>.json` with a `provenance` block (artifact path, SHA-256 of every file read) |
| render | `scripts/figures/render.py` | the extracted JSON only | `shared/figures/results/<fig>.pdf` and `.png`, plus a sidecar `<fig>.json` |
| tables and macros | `scripts/tables/build_tables.py` | archived artifacts | `shared/tables/results/<tab>.tex` and `shared/generated/results_macros.tex` (each macro commented with its source file and field) |
| schematic map | `scripts/figures/schematic_claim_map.py` | `experiments.json` | `shared/generated/claim_evidence_map*.tex` |
| checks | `scripts/build_registry.py --check`, `scripts/figures/validate_inventory.py`, `scripts/tables/check_manuscript_numbers.py`, `scripts/check_manuscript_sync.py` | manuscripts and artifacts | non-zero exit on an asset without an artifact, a numeric literal in result prose, or a book copy that differs from the paper |

`python scripts/generate_all_figures.py` runs extract, render, tables and the sync in order. `scripts/retire_assets.py` lists (and with `--apply` removes) shared files that no manuscript includes and no generator writes.

Each figure has a definition file in `shared/figures/defs/` (float, caption, label) and each table one in `shared/tables/defs/`; the paper and the book input the same definitions.

## Plot style (decision D4, Option B)

Defined once in `scripts/figures/_style.py`:

* full box: four black spines at 0.5 pt, ticks inward on all sides, no grid;
* unordered categories in steelblue, forestgreen, black, crimson and goldenrod; crimson marks truth; an ordered variable takes a light-to-dark steelblue ramp (`ramp`);
* series named by direct labels in the series colour (`direct_labels`), a frameless legend only where labels would collide;
* summary lines 1.1 pt with open markers; reference guides grey, dashed and labelled inline (`guide`);
* Computer Modern type, 8 pt labels and 7 pt ticks at final size; bold lower-case panel letters outside the top-left corner (`panel_label`);
* figures drawn at final width (`FULL_W` 6.05 in, `HALF_W` 2.95 in) and saved as vector PDF.

## Schematics

TikZ sources are in `shared/figures/tikz/{workflows,theory,models,experiments}/`. Colours (`bbSteel`, `bbForest`, `bbGold`, `bbCrimson` and the steel tints) are in `shared/components/colors.tex`; node and arrow styles (`sblock`, `sop`, `sdata`, `struth`, `sarrow`, `sguide`, `snote`, `shead`, `splate`) in `shared/components/tikz.tex`. Schematics use the same words and symbols as the text and the data figures.
