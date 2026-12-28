"""Tripwire: the frozen study tables must match tests/frozen_manifest.json.

A failure means a frozen table changed. If that was deliberate (an approved
regeneration), run ``python -m cryptorisk.study.freeze_manifest --write`` and
commit the manifest with the tables; if not, restore the table.
"""

import json

import pytest

from cryptorisk.config import repo_root
from cryptorisk.study.freeze_manifest import MANIFEST, build

ROOT = repo_root()


@pytest.mark.skipif(not (ROOT / "data" / "results" / "backtests.parquet").exists(), reason="no results")
def test_frozen_tables_match_manifest():
    expected = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    actual = build(ROOT)
    changed = sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    assert not (changed or missing or extra), (
        f"changed={changed} missing={missing} untracked-frozen={extra}"
    )
