# Manuscripts

## Research paper

The single-column research paper is
[`docs/manuscripts/bayesbreak-paper/main.tex`](https://github.com/osolari/bayesbreak/tree/main/docs/manuscripts/bayesbreak-paper),
a self-contained LaTeX project maintained in Overleaf and mirrored here. Build with

```bash
make -C docs/manuscripts paper
```

The paper reports the registered experiments E00 to E10 and their registered
supplements (replays, corrective reruns and new designs); every number,
table and figure is generated from an archived artifact under `results/`.

## Companion technical book

The book is
[`docs/manuscripts/bayesbreak-book/book/main.tex`](https://github.com/osolari/bayesbreak/tree/main/docs/manuscripts/bayesbreak-book/book).
Build with

```bash
make -C docs/manuscripts book
```

It covers the mathematical background and extended derivations. The theorem
statements added in release 2.2.0 (`shared/theory/`), the results text
(`shared/results/`) and all figure and table definitions are written once in
the paper package and mirrored into the book, so both report the same results.

## Generated content

```bash
python scripts/generate_all_figures.py        # figures, tables, number macros
python scripts/figures/schematic_claim_map.py # claim-to-evidence map from the registry
python scripts/check_manuscript_sync.py       # book mirrors the paper's generated trees
python scripts/tables/check_manuscript_numbers.py
python scripts/build_registry.py --check      # every float traces to an artifact
```

## Overleaf and arXiv packages

```bash
python scripts/package_manuscripts.py
```

writes `docs/manuscripts/dist/bayesbreak-paper-overleaf.zip`,
`bayesbreak-paper-arxiv.zip` (with the `.bbl`) and
`bayesbreak-book-overleaf.zip`, each containing only the files LaTeX reads,
and compiles every zip in an empty directory. Both manuscripts are also
connected to Overleaf through its git integration; always run
`scripts/overleaf_sync.sh compare <name>` before `push`.

## Numerical updates

A reported number changes only through a registered run: register it, run it,
regenerate. Do not edit numbers by hand.
