# Vendored raw data

The three small real-data files used by the E09 real-data analyses are kept
here so that runs do not depend on the network. Each file is byte-identical to
the upstream file at the URL in `SOURCES.json`, which also records its
SHA-256, size and licence. The loaders in `bayesbreak.datasets` look in
`$BAYESBREAK_RAW_DIR` (if set), then here, then in the download cache, then on
the network, and verify the SHA-256 before parsing. If no verified copy can be
found they raise `RealDataUnavailable`; they never substitute simulated data
unless called with `allow_simulated=True` or `simulated=True`.

| File | Dataset | Licence |
|---|---|---|
| `well_log.txt` | well-log NMR series, n = 4050 | MIT (TCPD) |
| `ACGH.RData` | array CGH, 2215 probes x 43 subjects | GPL (>= 2) (R package `ecp`) |
| `test1.myCpG.txt` | methylKit CpG table, 1904 CpGs | Artistic-2.0 (R package `methylKit`) |

These files are distributed under their own licences, not under the
repository's MIT licence.
