"""Print the recorded source of every paper result-figure sidecar.

Usage (repo root):  python docs/review/bayesbreak/step01/evidence/figure_provenance_check.py
"""
import json
import pathlib

root = pathlib.Path("docs/manuscripts/bayesbreak-paper/shared/figures")
for path in sorted((root / "results").glob("fig*.json")):
    d = json.loads(path.read_text())
    keys = ("dataset", "source", "status", "n", "k_map")
    print(path.name, {k: d.get(k) for k in keys if k in d})
for path in sorted((root / "data").glob("*.json")):
    d = json.loads(path.read_text())
    if "provenance_status" in d or "source_artifact" in d:
        print(path.name, d.get("provenance_status", ""), d.get("source_artifact", ""))
