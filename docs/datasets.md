# Real-data loaders

`bayesbreak.datasets.load_with_provenance(dataset_id, config)` returns the
normalized `DatasetBundle` together with a versioned `DatasetCard`. The card
hashes the post-preprocessing coordinate/response arrays and any family
descriptor, records source kind/date/URI, stride, coordinate semantics, family,
and sequence count, and keeps external annotations separate from model-derived
MAP markers. See the [data cards](data_cards/index.md) for the four application
sources and their unresolved provenance limitations.

`bayesbreak.datasets` ships four loaders. The three used by the manuscripts read raw files vendored in `data/raw/` (source URL, licence and SHA-256 in `data/raw/SOURCES.json`), verify the checksum before parsing, and raise `RealDataUnavailable` when no verified copy is found. Simulated data are returned only when requested with `simulated=True` (or `allow_simulated=True`), and such bundles have `source == "simulated"`.

```python
from bayesbreak import BayesBreakGaussian
from bayesbreak.datasets import load_welllog

bundle = load_welllog()                    # verified raw file; raises RealDataUnavailable if missing
est = BayesBreakGaussian(k_max=20).fit(
    bundle.X, bundle.y, sample_weight=bundle.sample_weight
)
print(bundle.source, est.k_map_, est.map_boundaries_[:5])
```

## Available loaders

| Loader | Source | Size | Used in |
|---|---|---|---|
| `load_welllog()` | Ó Ruanaidh and Fitzgerald well-log NMR series, as distributed by the Turing Change Point Dataset | n = 4050 | E09 |
| `load_cgh()` | array-CGH data of Bleakley and Vert (2011), as distributed in the R package `ecp` | 2215 probes, 43 subjects | E09 |
| `load_methylation()` | `methylKit` example CpG table (chromosome 21); `counts=True` returns methylated and total reads | n = 1904 | E09, E08-M |
| `load_spx()` | S&P 500 daily closes via `yfinance` (network) | | not used |

## `DatasetBundle` fields

```python
@dataclass
class DatasetBundle:
    X: np.ndarray                     # (n, 1) design matrix
    y: np.ndarray                     # (n,)  response or (n, S) for multi-subject CGH
    sample_weight: np.ndarray | None  # optional per-observation weight
    true_boundaries: list[int]        # ground truth (populated only for simulated bundles)
    name: str                         # "welllog", "cgh", "spx", "methylation"
    source: str                       # "downloaded" or "simulated"
    description: str
    metadata: dict
```

`bundle.is_simulated` is the convenience predicate the figure scripts
check before rendering provenance badges.

## Caching and offline policy

- Raw files are looked up in `$BAYESBREAK_RAW_DIR`, then in the vendored `data/raw/`, then in the download cache (`~/.cache/bayesbreak`, override with `$BAYESBREAK_DATA`), then the network; every copy is checked against its SHA-256.
- Downloads require `pip install "bayesbreak[datasets]"`; live S&P prices require `pip install "bayesbreak[datasets-live]"`.
- Without a verified copy the loader raises `RealDataUnavailable`. Pass `simulated=True` for the deterministic simulated bundles used in tests and tutorials; they carry known `true_boundaries`.
