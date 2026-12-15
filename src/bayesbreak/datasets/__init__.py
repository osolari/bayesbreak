"""Real-data loaders shipped with BayesBreak.

Every loader returns a :class:`DatasetBundle` with a consistent schema:

- ``X``           : ``(n, 1)`` design points / locations.
- ``y``           : ``(n,)``    response (univariate) or ``(n, d)`` multivariate.
- ``sample_weight``: ``(n,)`` or ``None``.
- ``true_boundaries`` : list of ints when ground truth is available (always for
  simulated fallbacks; often unknown for real data).
- ``name``        : short identifier (``"welllog"``, ``"cgh"``, …).
- ``source``      : ``"vendored"``, ``"cached"`` or ``"downloaded"`` for real
  data (all SHA-256 verified), ``"simulated"`` for the simulated analogs.
- ``description`` : human-readable one-liner.

Real-data loaders read a SHA-256-verified copy of the raw file (the
repository's ``data/raw``, ``$BAYESBREAK_RAW_DIR``, the cache, or a download)
and raise :class:`RealDataUnavailable` when none is available. They never
substitute simulated data silently: the deterministic analogs in
:mod:`bayesbreak.datasets._simulate` are returned only with
``simulated=True`` or, as an explicit opt-in fallback, ``allow_simulated=True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._cache import RealDataUnavailable, banner, cache_dir, describe_fallback

FloatArray = NDArray[np.floating]


@dataclass(frozen=True)
class ExternalAnnotation:
    """A single external changepoint annotation.

    ``interior_boundaries`` are strict interior positions in the loader's
    native coordinate axis (``0 < b < n``). ``source_uri`` and ``citation``
    identify the primary literature or supplement where the annotation was
    curated. ``notes`` records any restriction (e.g. per-chromosome scope
    for CGH). This is a curator-level record, not a re-derivation of the
    published changepoints.
    """

    dataset_id: str
    interior_boundaries: tuple[int, ...]
    source_uri: str
    citation: str
    notes: str = ""


@dataclass
class DatasetBundle:
    """Normalised schema returned by every ``load_*`` loader."""

    X: FloatArray
    y: FloatArray
    sample_weight: FloatArray | None
    true_boundaries: list[int]
    name: str
    source: str  # "downloaded" or "simulated"
    description: str
    metadata: dict[str, Any] = field(default_factory=dict)
    external_annotations: list[ExternalAnnotation] = field(default_factory=list)

    @property
    def is_simulated(self) -> bool:
        return self.source == "simulated"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DatasetBundle:
        return cls(
            X=np.asarray(d["X"], dtype=float),
            y=np.asarray(d["y"], dtype=float),
            sample_weight=(
                None
                if d.get("sample_weight") is None
                else np.asarray(d["sample_weight"], dtype=float)
            ),
            true_boundaries=list(d.get("true_boundaries") or []),
            name=str(d["name"]),
            source=str(d["source"]),
            description=str(d["description"]),
            metadata=dict(d.get("metadata") or {}),
            external_annotations=[
                ExternalAnnotation(**item) if isinstance(item, dict) else item
                for item in (d.get("external_annotations") or [])
            ],
        )


from .base import DatasetCard, load_with_provenance  # noqa: E402
from .cgh import load_cgh  # noqa: E402
from .methylation import load_methylation  # noqa: E402
from .spx import load_spx  # noqa: E402
from .welllog import load_welllog  # noqa: E402

__all__ = [
    "DatasetBundle",
    "DatasetCard",
    "RealDataUnavailable",
    "ExternalAnnotation",
    "banner",
    "cache_dir",
    "describe_fallback",
    "load_cgh",
    "load_with_provenance",
    "load_methylation",
    "load_spx",
    "load_welllog",
]
