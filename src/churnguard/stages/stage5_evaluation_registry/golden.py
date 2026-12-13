"""Golden metrics files: the block shape and the comparison against tests/golden/<version>/metrics.json."""

from __future__ import annotations

import json
from collections.abc import Mapping
from numbers import Number
from pathlib import Path

from churnguard.core.paths import REPO_ROOT


class GoldenMismatch(AssertionError):
    """Our metrics differ from the pinned golden file; `diffs` lists them, `rows` holds every compared metric."""

    def __init__(self, message: str, diffs: list[dict] | None = None, rows: list[dict] | None = None) -> None:
        super().__init__(message)
        self.diffs = list(diffs or [])
        self.rows = list(rows or [])


def golden_block(version: str, algorithm: str, threshold: float, val: Mapping, test: Mapping, gates: Mapping) -> dict:
    """The golden metrics.json shape: version, algorithm, threshold, val, test, gates (v1 file shape)."""
    return {
        "version": version,
        "algorithm": algorithm,
        "threshold": threshold,
        "val": dict(val),
        "test": dict(test),
        "gates": dict(gates),
    }


def _is_number(value: object) -> bool:
    return isinstance(value, Number) and not isinstance(value, bool)


def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def compare_golden(ours: Mapping, golden_path: Path, *, abs_tol: float) -> dict:
    """Compares 'threshold' and every numeric key of the golden val and test blocks (bools and strings skipped).
    A golden key missing on our side is a difference, never skipped. One row per metric: {'metric', 'expected',
    'actual', 'diff', 'pass'} (actual and diff None when missing). Returns {'status': 'match', 'golden': path,
    'compared': n, 'rows': [...], 'diffs': []}; raises GoldenMismatch(f'{n} metrics differ from {golden_dir}: ...')
    otherwise."""
    golden = json.loads(Path(golden_path).read_text(encoding="utf-8"))
    pairs = [("threshold", ours.get("threshold"), golden["threshold"])]
    for block in ("val", "test"):
        mine, theirs = ours.get(block, {}), golden.get(block, {})
        for key, value in theirs.items():
            if _is_number(value):
                pairs.append((f"{block}.{key}", mine.get(key), value))
    rows = []
    for key, actual, expected in pairs:
        if not _is_number(actual):
            rows.append({"metric": key, "expected": expected, "actual": None, "diff": None, "pass": False})
            continue
        diff = abs(float(actual) - float(expected))
        rows.append({"metric": key, "expected": expected, "actual": actual, "diff": diff, "pass": diff <= abs_tol})
    diffs = [{"key": r["metric"], "ours": r["actual"], "golden": r["expected"]} for r in rows if not r["pass"]]
    if diffs:
        listed = ", ".join(
            f"{d['key']} missing" if d["ours"] is None else f"{d['key']} {d['ours']} != {d['golden']}" for d in diffs
        )
        raise GoldenMismatch(
            f"{len(diffs)} metrics differ from {_rel(Path(golden_path).parent)}: {listed}", diffs, rows
        )
    return {"status": "match", "golden": _rel(golden_path), "compared": len(rows), "rows": rows, "diffs": []}
