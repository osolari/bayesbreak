"""Array-CGH (copy-number) loader.

Real source: the ``ACGH`` dataset from CRAN package ``ecp``
(``https://github.com/cran/ecp/blob/master/data/ACGH.RData``), 2215 probes
across 43 individuals as floating-point log-2 copy-number ratios (the
array-CGH data of Bleakley and Vert, 2011), parsed with the ``rdata``
Python package.

The loader returns a multi-subject :class:`DatasetBundle` with ``y`` of
shape ``(n_probes, n_subjects)`` and ``sample_weight`` populated by
rolling-MAD-based per-probe inverse-variance precisions. Pass
``individuals=...`` to subset.

The raw ``ACGH.RData`` is SHA-256 verified (``data/raw`` or download) and
parsed with ``rdata``; without it :class:`RealDataUnavailable` is raised
unless simulated data are requested explicitly. A single-column CSV path is
still accepted for user data.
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
from ._simulate import simulate_cgh

_ACGH_URL = "https://raw.githubusercontent.com/cran/ecp/master/data/ACGH.RData"


def _rolling_mad(y: np.ndarray, window: int = 21) -> np.ndarray:
    """Rolling MAD-based per-position σ estimate, scaled to a Gaussian σ."""

    n = y.size
    out = np.zeros(n, dtype=float)
    half = max(1, window // 2)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = y[lo:hi]
        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med)))
        out[i] = max(mad * 1.4826, 1e-3)
    return out


def _load_acgh_real(individuals: list[int] | None) -> DatasetBundle:
    """Parse the verified ``ACGH.RData``; raise RealDataUnavailable on failure."""

    try:
        import rdata  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RealDataUnavailable("cgh: the 'rdata' package is required to parse ACGH.RData") from exc
    path, source = resolve_raw_file("ACGH.RData")
    try:
        parsed = rdata.parser.parse_file(io.BytesIO(path.read_bytes()))
        converted = rdata.conversion.convert(parsed)
        acgh = converted["ACGH"]
        data = np.asarray(acgh["data"].values, dtype=float)  # (n_probes, n_subj)
    except Exception as exc:  # pragma: no cover - parsing edge cases
        raise RealDataUnavailable(f"cgh: could not parse {path}: {exc}") from exc
    if data.shape != (2215, 43):
        raise RealDataUnavailable(f"cgh: unexpected ACGH shape {data.shape}")

    n_probes, n_subj = data.shape
    if individuals is not None:
        idx = [int(i) for i in individuals if 0 <= int(i) < n_subj]
        if not idx:
            raise ValueError(f"cgh: no valid subject indices in {individuals}")
        y = data[:, idx]
    else:
        y = data

    # Per-probe heteroscedastic precision: inverse rolling-MAD variance,
    # averaged across selected subjects (heteroscedastic Gaussian §replicates).
    sigma = np.stack([_rolling_mad(y[:, s]) for s in range(y.shape[1])], axis=1)
    sigma_avg = float(np.median(sigma))
    sample_weight = (sigma_avg / sigma) ** 2  # shape (n, S)

    banner(f"cgh: loaded n_probes={n_probes}, n_subj={y.shape[1]} from cran/ecp ACGH.RData.")
    return DatasetBundle(
        X=np.arange(n_probes, dtype=float).reshape(-1, 1),
        y=y if y.shape[1] > 1 else y[:, 0],
        sample_weight=sample_weight if y.shape[1] > 1 else sample_weight[:, 0],
        true_boundaries=[],
        name="cgh",
        source=source,
        description=(
            f"Array-CGH log2-ratios from cran/ecp ACGH (n_probes={n_probes}, n_subj={y.shape[1]})."
        ),
        metadata={**raw_file_metadata(path, source, "ACGH.RData"), "individuals": individuals},
    )


def load_cgh(
    *,
    simulated: bool = False,
    csv_path: str | pathlib.Path | None = None,
    individuals: list[int] | None = None,
    allow_simulated: bool = False,
) -> DatasetBundle:
    """Load array-CGH log2-ratios (Bleakley and Vert 2011; R package ``ecp``).

    Parameters
    ----------
    simulated : bool, default False
        Return the deterministic simulated analog.
    csv_path : str or Path or None
        Optional user file: a single column of log2-ratios (used instead of
        the bundled ACGH data).
    individuals : list of int or None
        Subset of subject column indices to keep. ``None`` returns all 43.
    allow_simulated : bool, default False
        Fall back to the simulated analog when no verified raw file can be
        found or parsed; by default :class:`RealDataUnavailable` is raised.

    Returns
    -------
    DatasetBundle
        ``y`` is ``(n_probes,)`` for single-subject and ``(n_probes, n_subjects)``
        for multi-subject. ``sample_weight`` is the per-probe inverse-variance
        precision matching ``y.shape`` (rolling-MAD estimate).
    """

    if simulated:
        return DatasetBundle.from_dict(simulate_cgh())

    if csv_path is not None:
        path = pathlib.Path(csv_path).expanduser()
        raw = np.loadtxt(path, delimiter=",", ndmin=1)
        y = np.asarray(raw, dtype=float).ravel()
        y = y[np.isfinite(y)]
        sigma = _rolling_mad(y)
        sigma_avg = float(np.median(sigma))
        banner(f"cgh: loaded {y.size} points from {path}")
        return DatasetBundle(
            X=np.arange(y.size, dtype=float).reshape(-1, 1),
            y=y,
            sample_weight=(sigma_avg / sigma) ** 2,
            true_boundaries=[],
            name="cgh",
            source="user-file",
            description=f"User-provided array-CGH log2-ratios (n={y.size}) from {path}.",
            metadata={"csv_path": str(path)},
        )

    try:
        return _load_acgh_real(individuals)
    except RealDataUnavailable as exc:
        if not allow_simulated:
            raise
        describe_fallback("cgh", str(exc))
        return DatasetBundle.from_dict(simulate_cgh())
