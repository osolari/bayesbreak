"""No experiment identifier or output hash may reach either manuscript."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("check_manuscript_ids", ROOT / "scripts" / "check_manuscript_ids.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_experiment_ids_in_manuscript_text() -> None:
    mod = _load()
    hits = [(str(p), line, tok) for p in mod.tex_files() for line, tok in mod.scan_tex(p)]
    assert hits == []


def test_id_pattern_catches_identifiers_but_not_labels() -> None:
    mod = _load()
    tmp = ROOT / "tests" / "_ids_probe.tex"
    try:
        tmp.write_text("E06-R corrected; see Section~\\ref{sec:e06} and \\input{fig_E06_nonconjugate}; "
                       "\\EoneEqMassEceMin % E01 in a comment\nartifact 0f5281c46ee8976e\n")
        found = [tok for _, tok in mod.scan_tex(tmp)]
    finally:
        tmp.unlink()
    assert found == ["E06-R", "0f5281c46ee8976e"]
