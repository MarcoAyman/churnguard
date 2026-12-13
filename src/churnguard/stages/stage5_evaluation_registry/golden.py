"""Golden metrics files: the block shape and the comparison against tests/golden/<version>/metrics.json."""

from __future__ import annotations

import json
from collections.abc import Mapping
from numbers import Number
from pathlib import Path

from churnguard.core.paths import REPO_ROOT


class GoldenMismatch(AssertionError):
    """Our metrics differ from the pinned golden file; `diffs` lists them."""

    def __init__(self, message: str, diffs: list[dict] | None = None) -> None:
        super().__init__(message)
        self.diffs = list(diffs or [])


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
    """Compares 'threshold' and every numeric key present in both val blocks and both test blocks (bools and
    strings skipped). Returns {'status': 'match', 'golden': path, 'compared': n, 'diffs': []}; raises
    GoldenMismatch(f'{n} metrics differ from {golden_dir}: key ours != golden, ...') otherwise."""
    golden = json.loads(Path(golden_path).read_text(encoding="utf-8"))
    pairs = [("threshold", ours["threshold"], golden["threshold"])]
    for block in ("val", "test"):
        mine, theirs = ours.get(block, {}), golden.get(block, {})
        for key, value in theirs.items():
            if key in mine and _is_number(value) and _is_number(mine[key]):
                pairs.append((f"{block}.{key}", mine[key], value))
    diffs = [{"key": key, "ours": a, "golden": b} for key, a, b in pairs if abs(float(a) - float(b)) > abs_tol]
    if diffs:
        listed = ", ".join(f"{d['key']} {d['ours']} != {d['golden']}" for d in diffs)
        raise GoldenMismatch(f"{len(diffs)} metrics differ from {_rel(Path(golden_path).parent)}: {listed}", diffs)
    return {"status": "match", "golden": _rel(golden_path), "compared": len(pairs), "diffs": []}
