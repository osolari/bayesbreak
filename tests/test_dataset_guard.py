"""Real-data loaders never return simulated data unless asked to."""

import hashlib
import json
from pathlib import Path

import pytest

from bayesbreak.datasets import (
    RealDataUnavailable,
    load_cgh,
    load_methylation,
    load_welllog,
)
from bayesbreak.datasets import _cache

ROOT = Path(__file__).parents[1]


def test_vendored_files_match_registered_hashes():
    sources = json.loads((ROOT / "data/raw/SOURCES.json").read_text())
    for name, spec in _cache.RAW_FILES.items():
        digest = hashlib.sha256((ROOT / "data/raw" / name).read_bytes()).hexdigest()
        assert digest == spec["sha256"] == sources[name]["sha256"]


@pytest.fixture
def no_raw_files(monkeypatch, tmp_path):
    """No vendored copy, empty cache, and no network."""
    monkeypatch.setattr(_cache, "_repo_raw_dir", lambda: tmp_path / "missing")
    monkeypatch.setenv("BAYESBREAK_DATA", str(tmp_path / "cache"))
    monkeypatch.delenv("BAYESBREAK_RAW_DIR", raising=False)

    def _offline(*a, **k):
        raise OSError("network disabled in test")

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", _offline)


@pytest.mark.parametrize("loader", [load_welllog, load_cgh, load_methylation])
def test_loaders_raise_without_verified_data(no_raw_files, loader):
    with pytest.raises(RealDataUnavailable):
        loader()


@pytest.mark.parametrize("loader", [load_welllog, load_cgh, load_methylation])
def test_simulation_is_opt_in(no_raw_files, loader):
    assert loader(allow_simulated=True).source == "simulated"
    assert loader(simulated=True).source == "simulated"


def test_tampered_file_is_rejected(monkeypatch, tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "well_log.txt").write_text("1.0\n" * 4050)
    monkeypatch.setattr(_cache, "_repo_raw_dir", lambda: raw)
    monkeypatch.setenv("BAYESBREAK_DATA", str(tmp_path / "cache"))

    def _offline(*a, **k):
        raise OSError("network disabled in test")

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", _offline)
    with pytest.raises(RealDataUnavailable, match="hash mismatch"):
        load_welllog()


def test_real_loaders_report_verified_sources():
    wl = load_welllog()
    assert wl.source in {"vendored", "cached", "downloaded"}
    assert wl.y.size == 4050
    m = load_methylation(counts=True)
    assert m.y.size == 1904
    assert (m.y <= m.metadata["coverage"]).all()
    assert (m.X[1:, 0] > m.X[:-1, 0]).all()
