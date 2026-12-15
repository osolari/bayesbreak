"""Helpers for registered supplemental runs (replays, corrective reruns, new designs).

Confirmatory artifacts under ``results/confirmatory/`` are never edited. A
supplemental run is registered in
``.claude/skills/bayesbreak-release-audit/protocols/experiments.json`` before
it runs, writes to ``results/supplemental/<ID>/<config_sha16>/`` and records
its parent artifact, the reason for the run, the environment and SHA-256
hashes of the library and runner sources in ``manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SUPPLEMENTAL = ROOT / "results" / "supplemental"
REGISTRY = ROOT / ".claude" / "skills" / "bayesbreak-release-audit" / "protocols" / "experiments.json"


def add_cli(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--supplemental", default=None, help="registered supplemental ID, e.g. E06-R")
    parser.add_argument("--quick", action="store_true", help="smoke-test configuration (not for reporting)")


def registered(exp_id: str) -> dict[str, Any]:
    payload = json.loads(REGISTRY.read_text())
    for item in payload["experiments"]:
        if item["id"] == exp_id:
            return item
    raise SystemExit(f"{exp_id} is not registered in {REGISTRY}; register it before running")


def config_sha(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def source_hashes(extra: list[Path] | None = None) -> dict[str, str]:
    files = sorted((ROOT / "src" / "bayesbreak").rglob("*.py"))
    lib = hashlib.sha256()
    for f in files:
        lib.update(str(f.relative_to(ROOT)).encode())
        lib.update(f.read_bytes())
    out = {"src/bayesbreak (all .py)": lib.hexdigest()}
    for f in extra or []:
        out[str(Path(f).resolve().relative_to(ROOT))] = hashlib.sha256(Path(f).read_bytes()).hexdigest()
    return out


def git_state() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:  # pragma: no cover
        return "unavailable"


def environment() -> dict[str, str]:
    import numpy
    import scipy

    return {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def prepare(exp_id: str, cfg: dict[str, Any], runner: Path) -> tuple[Path, str, dict[str, Any]]:
    """Create the output directory and the initial manifest for a registered run."""

    spec = registered(exp_id)
    full_cfg = dict(cfg)
    full_cfg["experiment_id"] = exp_id
    sha = config_sha(full_cfg)
    out = SUPPLEMENTAL / exp_id / sha[:16]
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment_id": exp_id,
        "parent_artifact": spec.get("parent"),
        "reason": spec.get("reason"),
        "config_sha256": sha,
        "config": full_cfg,
        "environment": environment(),
        "git": git_state(),
        "source_sha256": source_hashes([runner]),
        "utc_start": datetime.now(timezone.utc).isoformat(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return out, sha, full_cfg


def finalize(out: Path, **extra: Any) -> None:
    path = out / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(extra)
    manifest["utc_complete"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
