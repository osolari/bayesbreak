"""The two maintained manuscript packages exist and share generated assets."""

import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import _paths  # noqa: E402


def test_one_authoritative_paper_and_book():
    assert _paths.PAPER_MAIN.is_file()
    assert _paths.BOOK_MAIN.is_file()
    assert "onecolumn" in _paths.PAPER_MAIN.read_text(encoding="utf-8")
    doc = _paths.MANUSCRIPTS
    assert not (doc / "paper").exists()
    assert not (doc / "book").exists()
    assert not (doc / "executive").exists()
    assert not (ROOT / "docs/revision").exists()


def test_generated_trees_are_mirrored_into_the_book():
    """Every generated figure, table and macro file is identical in both packages."""
    diffs = [d for d in _paths.sync_shared(check_only=True) if not d.startswith("book-only")]
    assert diffs == [], diffs[:10]
