"""Pooch-based dataset cache.

``pooch`` is an optional dependency (it ships in the ``bayesbreak[datasets]``
extra). When it is not importable, loaders gracefully fall back to the
simulated analogs in :mod:`bayesbreak.datasets._simulate`.
"""

from __future__ import annotations

import os
import pathlib
from typing import Any


def cache_dir() -> pathlib.Path:
    """Return the directory used to cache downloaded datasets.

    Defaults to ``~/.cache/bayesbreak``; override via the
    ``BAYESBREAK_DATA`` environment variable.
    """

    env = os.environ.get("BAYESBREAK_DATA")
    if env:
        path = pathlib.Path(env).expanduser()
    else:
        path = pathlib.Path.home() / ".cache" / "bayesbreak"
    path.mkdir(parents=True, exist_ok=True)
    return path


def try_fetch(*, url: str, known_hash: str | None, fname: str) -> pathlib.Path | None:
    """Try to fetch ``url`` with pooch; return ``None`` on any failure.

    Parameters
    ----------
    url : str
        Remote URL of the file.
    known_hash : str or None
        SHA256 hash (``sha256:...``) to verify against, or ``None`` to skip.
    fname : str
        Local file name inside the cache directory.
    """

    try:
        import pooch
    except ImportError:
        return None

    try:
        path = pooch.retrieve(
            url=url,
            known_hash=known_hash,
            path=str(cache_dir()),
            fname=fname,
            progressbar=False,
        )
        return pathlib.Path(path)
    except Exception:  # pragma: no cover - network / hash failures
        return None


def banner(msg: str) -> None:
    """Print a visible one-line banner announcing dataset provenance."""

    print(f"[bayesbreak.datasets] {msg}", flush=True)


def describe_fallback(name: str, reason: str) -> None:
    banner(
        f"{name}: falling back to simulated analog ({reason}). "
        "Install the 'datasets' extra and retry for the real dataset."
    )


def _ensure_loaded(obj: Any) -> Any:
    """Identity helper used by loaders that want a single place to hook tests."""

    return obj


# ---------------------------------------------------------------------------
# Verified raw files (no silent simulation)
# ---------------------------------------------------------------------------

import hashlib  # noqa: E402

RAW_FILES: dict[str, dict[str, str]] = {
    "well_log.txt": {
        "url": (
            "https://raw.githubusercontent.com/alan-turing-institute/TCPD/master/"
            "datasets/well_log/well_log.txt"
        ),
        "sha256": "cd2a1be7dd895e92e28f00cc522d8c2721b67208ecb6ef942547b797d6dccb7a",
    },
    "ACGH.RData": {
        "url": "https://raw.githubusercontent.com/cran/ecp/master/data/ACGH.RData",
        "sha256": "b82da97ffe6b5c431a60c3f811ee5c339708562126ed4a3d0b0344f2f2e09a63",
    },
    "test1.myCpG.txt": {
        "url": (
            "https://raw.githubusercontent.com/al2na/methylKit/master/inst/extdata/"
            "test1.myCpG.txt"
        ),
        "sha256": "f823f0eebd6ec44994c28882c1b7d16ea21eaf32ee49c93a1a149c5096b5b54e",
    },
}


class RealDataUnavailable(RuntimeError):
    """Raised when a real dataset cannot be found, verified or parsed.

    Loaders raise this instead of substituting simulated data; pass
    ``allow_simulated=True`` (or ``simulated=True``) to opt in to the
    simulated analog explicitly.
    """


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _repo_raw_dir() -> pathlib.Path:
    # src/bayesbreak/datasets/_cache.py -> repository root / data / raw
    return pathlib.Path(__file__).resolve().parents[3] / "data" / "raw"


def resolve_raw_file(name: str) -> tuple[pathlib.Path, str]:
    """Return ``(path, source)`` for a verified copy of a registered raw file.

    Search order: ``$BAYESBREAK_RAW_DIR``, the repository's ``data/raw``
    (``source="vendored"``), the download cache (``"cached"``), then a
    download into the cache (``"downloaded"``). Every candidate must match
    the registered SHA-256. Raises :class:`RealDataUnavailable` otherwise.
    """

    spec = RAW_FILES[name]
    want = spec["sha256"]
    candidates: list[tuple[pathlib.Path, str]] = []
    env = os.environ.get("BAYESBREAK_RAW_DIR")
    if env:
        candidates.append((pathlib.Path(env).expanduser() / name, "vendored"))
    candidates.append((_repo_raw_dir() / name, "vendored"))
    candidates.append((cache_dir() / name, "cached"))
    mismatched: list[str] = []
    for path, source in candidates:
        if path.is_file():
            got = _sha256_file(path)
            if got == want:
                return path, source
            mismatched.append(f"{path} (sha256 {got[:12]})")

    target = cache_dir() / name
    try:
        import urllib.request

        tmp = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(spec["url"], timeout=60) as resp, open(tmp, "wb") as fh:
            fh.write(resp.read())
        got = _sha256_file(tmp)
        if got != want:
            mismatched.append(f"{spec['url']} (sha256 {got[:12]})")
        else:
            tmp.replace(target)
            return target, "downloaded"
    except Exception as exc:  # network failures
        detail = f"download failed: {exc}"
    else:
        detail = "downloaded file failed verification"
    msg = f"{name}: no verified copy found ({detail})"
    if mismatched:
        msg += "; hash mismatch for " + ", ".join(mismatched)
    raise RealDataUnavailable(msg)


def raw_file_metadata(path: pathlib.Path, source: str, name: str) -> dict[str, Any]:
    return {
        "url": RAW_FILES[name]["url"],
        "raw_file": name,
        "raw_sha256": RAW_FILES[name]["sha256"],
        "raw_source": source,
        "path": str(path),
    }
