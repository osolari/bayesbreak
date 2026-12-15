"""Load the classical 4050-observation well-log NMR signal via TCPD.

Uses the TCPD ``well_log.txt`` file (the TCPD JSON is a 675-point subset and
is not used). For comparison with R implementations, the well-log NMR series
is ``changepoint.influence::welldata`` (the unrelated
``changepoint::Lai2005fig4`` object is an array-CGH example). The raw file is
verified by SHA-256; without a verified copy the loader raises
:class:`RealDataUnavailable` unless simulated data are requested explicitly.
"""

from __future__ import annotations

import json

import numpy as np

from . import DatasetBundle
from ._cache import RealDataUnavailable, describe_fallback, raw_file_metadata, resolve_raw_file
from ._simulate import simulate_welllog

_WELLLOG_TXT = (
    "https://raw.githubusercontent.com/alan-turing-institute/TCPD/master/"
    "datasets/well_log/well_log.txt"
)
_WELLLOG_JSON = (
    "https://raw.githubusercontent.com/alan-turing-institute/TCPD/master/"
    "datasets/well_log/well_log.json"
)


def _parse_txt(path) -> np.ndarray:
    # TCPD .txt format: one numeric value per line.
    y = np.loadtxt(path, dtype=float)
    return y[np.isfinite(y)]


def _parse_json(path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    raw = payload.get("series") or payload.get("data") or []
    values: list[float] = []
    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
        values = [float(v) for v in raw[0].get("raw", [])]
    elif isinstance(raw, list):
        values = [float(v) for v in raw]
    y = np.asarray(values, dtype=float)
    return y[np.isfinite(y)]


def load_welllog(*, simulated: bool = False, allow_simulated: bool = False) -> DatasetBundle:
    """Load the well-log change-point dataset (Ó Ruanaidh & Fitzgerald 1996,
    n = 4050, as distributed by the Turing Change Point Dataset).

    Parameters
    ----------
    simulated : bool, default False
        Return the deterministic simulated analog (``source="simulated"``).
    allow_simulated : bool, default False
        Fall back to the simulated analog when no verified copy of the raw
        file can be found. By default a :class:`RealDataUnavailable` error is
        raised instead, so no real-data analysis can run on simulated data.
    """

    if simulated:
        return DatasetBundle.from_dict(simulate_welllog())
    try:
        path, source = resolve_raw_file("well_log.txt")
        y = _parse_txt(path)
        if y.size != 4050:
            raise RealDataUnavailable(f"well_log.txt parsed to {y.size} values, expected 4050")
    except RealDataUnavailable as exc:
        if not allow_simulated:
            raise
        describe_fallback("welllog", str(exc))
        return DatasetBundle.from_dict(simulate_welllog())
    return DatasetBundle(
        X=np.arange(y.size, dtype=float).reshape(-1, 1),
        y=y,
        sample_weight=None,
        true_boundaries=[],
        name="welllog",
        source=source,
        description=f"Ó Ruanaidh well-log NMR tool response (n={y.size}) via TCPD.",
        metadata=raw_file_metadata(path, source, "well_log.txt"),
    )
