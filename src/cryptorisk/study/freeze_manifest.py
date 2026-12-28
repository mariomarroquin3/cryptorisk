"""SHA-256 manifest of the frozen study tables (a tripwire, not a build step).

The study tables under ``data/results`` are frozen: they must change only on a
deliberate regeneration. ``tests/test_frozen_tables.py`` compares them with
``tests/frozen_manifest.json``. After an *intended* regeneration, rewrite the
manifest and commit it together with the tables:

    python -m cryptorisk.study.freeze_manifest --write

Text files are hashed after CRLF -> LF so a Windows checkout and the repo agree.
The bot-updated files (``price_history``, ``backtests_live``, ``explain_*``) are
deliberately not listed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cryptorisk.config import repo_root

FROZEN_GLOBS = (
    "backtests.parquet",
    "backtests_summary.csv",
    "eval_*.csv",
    "eval_*.md",
    "decision_*.csv",
    "decision_*.md",
    "conformal_*",
    "portfolio_*",
)
MANIFEST = Path("tests") / "frozen_manifest.json"


def digest(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix not in {".parquet", ".duckdb"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def frozen_files(results: Path) -> list[Path]:
    found = {p for g in FROZEN_GLOBS for p in results.glob(g) if p.is_file()}
    return sorted(found)


def build(root: Path | None = None) -> dict[str, str]:
    root = root or repo_root()
    results = root / "data" / "results"
    return {p.name: digest(p) for p in frozen_files(results)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="rewrite tests/frozen_manifest.json")
    args = ap.parse_args()
    root = repo_root()
    manifest = build(root)
    if args.write:
        (root / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"[freeze] wrote {len(manifest)} hashes -> {MANIFEST}")
        return
    old = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    bad = sorted(k for k in old.keys() | manifest.keys() if old.get(k) != manifest.get(k))
    print("frozen tables match the manifest" if not bad else f"MISMATCH: {bad}")


if __name__ == "__main__":
    main()
