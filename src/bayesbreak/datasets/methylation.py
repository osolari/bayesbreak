"""CpG methylation loader for the methylKit ``test1.myCpG`` chr21 example.

Source file: https://github.com/al2na/methylKit/raw/master/inst/extdata/test1.myCpG.txt.
The returned observations are methylation fractions ``freqC/100`` and known
per-CpG coverages used as working Beta-response precision descriptors.
The scientific suitability of coverage as a precision parameter must be
validated for the applied experiment. This loader is not the Loyfer cell-type
methylation atlas; the two datasets must not be conflated. Failure to obtain
the verified raw file raises :class:`RealDataUnavailable`; simulated data
are returned only on request (``simulated=True`` or ``allow_simulated=True``).
"""

from __future__ import annotations

import io
import pathlib

import numpy as np

from . import DatasetBundle
from ._cache import (
    RealDataUnavailable,
    banner,
    describe_fallback,
    raw_file_metadata,
    resolve_raw_file,
)
from ._simulate import simulate_methylation

_METHYLKIT_URL = "https://raw.githubusercontent.com/al2na/methylKit/master/inst/extdata/test1.myCpG.txt"


def _parse_methylkit_table(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse a methylKit-style table; return (positions, freqC/100, coverage).

    The file is tab-separated with a header line ``chrBase chr base strand
    coverage freqC freqT``.
    """

    rows: list[tuple[int, float, float]] = []
    header_seen = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t")
        if not header_seen:
            header_seen = True
            continue
        if len(parts) < 7:
            continue
        try:
            base = int(parts[2])
            coverage = float(parts[4])
            freqC = float(parts[5])
        except ValueError:
            continue
        if not np.isfinite(coverage) or coverage <= 0:
            continue
        if not np.isfinite(freqC):
            continue
        rows.append((base, freqC / 100.0, coverage))
    if not rows:
        raise ValueError("No parseable rows found in methylKit table.")
    rows.sort(key=lambda r: r[0])
    pos = np.array([r[0] for r in rows], dtype=float)
    y = np.array([r[1] for r in rows], dtype=float)
    cov = np.array([r[2] for r in rows], dtype=float)
    # Clamp y away from {0, 1} for the Beta likelihood.
    eps = 1e-3
    y = np.clip(y, eps, 1.0 - eps)
    return pos, y, cov


def _parse_methylkit_counts(text: str) -> dict[str, np.ndarray]:
    """Parse the methylKit table into position-sorted arrays.

    Returns positions, unclipped fractions ``freqC/100``, coverage, the
    methylated-read counts ``numCs = round(coverage * freqC / 100)``,
    strand and chromosome labels.
    """

    rows = []
    lines = text.splitlines()
    for raw in lines[1:]:
        parts = raw.rstrip("\n").split("\t")
        if len(parts) < 7:
            continue
        try:
            base = int(parts[2])
            coverage = float(parts[4])
            freqC = float(parts[5])
        except ValueError:
            continue
        if not (np.isfinite(coverage) and coverage > 0 and np.isfinite(freqC)):
            continue
        rows.append((base, freqC / 100.0, coverage, parts[3], parts[1]))
    if not rows:
        raise ValueError("No parseable rows found in methylKit table.")
    rows.sort(key=lambda r: r[0])
    cov = np.array([r[2] for r in rows], dtype=float)
    frac = np.array([r[1] for r in rows], dtype=float)
    return {
        "position": np.array([r[0] for r in rows], dtype=float),
        "fraction": frac,
        "coverage": cov,
        "num_c": np.rint(cov * frac),
        "strand": np.array([r[3] for r in rows]),
        "chromosome": np.array([r[4] for r in rows]),
    }


def _load_methylkit_real(*, counts: bool) -> DatasetBundle:
    path, source = resolve_raw_file("test1.myCpG.txt")
    parsed = _parse_methylkit_counts(path.read_text(encoding="utf-8"))
    n = parsed["position"].size
    if n != 1904:
        raise RealDataUnavailable(f"test1.myCpG.txt parsed to {n} CpGs, expected 1904")
    banner(f"methylation: loaded n_CpGs={n} (chr21, methylKit test1.myCpG, {source}).")
    meta = raw_file_metadata(path, source, "test1.myCpG.txt")
    meta.update(
        {
            "num_c": parsed["num_c"],
            "coverage": parsed["coverage"],
            "fraction_unclipped": parsed["fraction"],
            "strand": parsed["strand"],
            "chromosome": parsed["chromosome"],
            "response": "counts" if counts else "fraction",
        }
    )
    if counts:
        y = parsed["num_c"].astype(float)
        weight = None
        desc = (
            f"methylKit chr21 CpG methylated-read counts (n={n}); "
            "metadata['coverage'] holds the Binomial trials."
        )
    else:
        # Beta-response model: fractions clipped away from {0, 1}.
        y = np.clip(parsed["fraction"], 1e-3, 1.0 - 1e-3)
        weight = parsed["coverage"]
        desc = (
            f"methylKit chr21 CpG methylation fractions (n={n}, clipped to "
            "[0.001, 0.999]); sample_weight is per-CpG read coverage."
        )
    return DatasetBundle(
        X=parsed["position"].reshape(-1, 1),
        y=y,
        sample_weight=weight,
        true_boundaries=[],
        name="methylation",
        source=source,
        description=desc,
        metadata=meta,
    )


def _load_methylkit_csv(path: pathlib.Path) -> DatasetBundle | None:
    """Try to parse a user-supplied CSV.

    Two schemas are accepted:
    - methylKit-style: ``chrBase, chr, base, strand, coverage, freqC, freqT``.
    - Single-column: one methylation fraction per line, ``y_t ∈ (0, 1)``.
    """

    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        describe_fallback("methylation", f"read failed: {exc}")
        return None

    # Detect schema by sniffing the header.
    head = text.splitlines()[:3]
    if head and "coverage" in head[0].lower() and "freqc" in head[0].lower():
        try:
            positions, y, cov = _parse_methylkit_table(text)
        except ValueError:
            describe_fallback("methylation", "methylKit-style parse failed")
            return None
        banner(f"methylation: loaded {y.size} CpGs from {path}")
        return DatasetBundle(
            X=positions.reshape(-1, 1),
            y=y,
            sample_weight=cov,
            true_boundaries=[],
            name="methylation",
            source="user-file",
            description=f"User-provided methylKit-style table (n={y.size}) from {path}.",
            metadata={"csv_path": str(path)},
        )

    # Single-column fallback.
    try:
        raw = np.loadtxt(io.StringIO(text), delimiter=",", ndmin=1)
    except Exception as exc:
        describe_fallback("methylation", f"parse failed: {exc}")
        return None
    y = np.asarray(raw, dtype=float).ravel()
    y = y[np.isfinite(y) & (y > 0.0) & (y < 1.0)]
    if y.size < 50:
        describe_fallback("methylation", f"only {y.size} valid rows after filtering")
        return None
    banner(f"methylation: loaded {y.size} fractions from {path}")
    return DatasetBundle(
        X=np.arange(y.size, dtype=float).reshape(-1, 1),
        y=y,
        sample_weight=None,
        true_boundaries=[],
        name="methylation",
        source="user-file",
        description=f"User-provided methylation fractions (n={y.size}) from {path}.",
        metadata={"csv_path": str(path)},
    )


def load_methylation(
    *,
    simulated: bool = False,
    csv_path: str | pathlib.Path | None = None,
    allow_simulated: bool = False,
    counts: bool = False,
) -> DatasetBundle:
    """Load the methylKit chr21 CpG example (1904 CpGs) with per-CpG coverage.

    Parameters
    ----------
    simulated : bool, default False
        Return the deterministic simulated analog and ignore ``csv_path``.
    csv_path : str or Path or None
        Optional path to a user methylKit-style table or a single-column CSV
        of methylation fractions (used instead of the bundled example).
    allow_simulated : bool, default False
        Fall back to the simulated analog when no verified raw file is
        available; by default :class:`RealDataUnavailable` is raised.
    counts : bool, default False
        Return methylated-read counts ``numCs`` as ``y`` (with the coverage
        as Binomial trials in ``metadata["coverage"]``) instead of clipped
        fractions with coverage as ``sample_weight``.

    Returns
    -------
    DatasetBundle
        Positions are genomic coordinates (bp) sorted increasingly.
    """

    if simulated:
        return DatasetBundle.from_dict(simulate_methylation())

    if csv_path is not None:
        path = pathlib.Path(csv_path).expanduser()
        bundle = _load_methylkit_csv(path) if path.exists() else None
        if bundle is None:
            raise RealDataUnavailable(f"methylation: could not read {path}")
        return bundle

    try:
        return _load_methylkit_real(counts=counts)
    except RealDataUnavailable as exc:
        if not allow_simulated:
            raise
        describe_fallback("methylation", str(exc))
        return DatasetBundle.from_dict(simulate_methylation())
