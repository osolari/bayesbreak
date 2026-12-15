"""Fail when the book's mirrored trees differ from the paper's (generated content is written once).

Usage::

    python scripts/check_manuscript_sync.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths  # noqa: E402


def main() -> int:
    diffs = [d for d in _paths.sync_shared(check_only=True) if not d.startswith("book-only:")]
    if diffs:
        print("book differs from paper in mirrored files:")
        for d in diffs:
            print("  " + d)
        print("run any generator (or `python -c 'import _paths; _paths.sync_shared()'`) to resync")
        return 1
    print("mirrored trees in sync")
    return 0


if __name__ == "__main__":
    sys.exit(main())
