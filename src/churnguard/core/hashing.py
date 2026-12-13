"""sha256 helpers: files, canonical JSON, ordered feature names, row content and code bytes."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(obj: object) -> str:
    return sha256_text(canonical_json(obj))


def feature_set_sha256(names: Sequence[str]) -> str:
    """Hash of the ordered model input names (v1's feature_set_hash rule)."""
    return sha256_text("\n".join(names))


def format_cell(value: object) -> str:
    """One cell as hashed: NULL/NaN empty, bool 1/0, int as digits, float with repr."""
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, bool | np.bool_):
        return "1" if value else "0"
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        return "" if math.isnan(float(value)) else repr(float(value))
    return str(value)


def rows_sha256(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    """sha256 of a header line plus one tab-joined line per row, in the frame's row order."""
    cols = list(columns)
    lines = ["\t".join(cols)]
    for row in frame[cols].itertuples(index=False, name=None):
        lines.append("\t".join(format_cell(v) for v in row))
    return sha256_text("\n".join(lines))


def code_sha256(package_dir: Path) -> str:
    """Hash of every .py file under package_dir (relative path + bytes), __pycache__ skipped."""
    root = Path(package_dir)
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        h.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(path.read_bytes() + b"\0")
    return h.hexdigest()


def git_info(root: Path) -> dict:
    """Short commit sha and dirty flag; None values when git is not available."""

    def _git(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=10
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    sha = _git("rev-parse", "--short=7", "HEAD")
    status = _git("status", "--porcelain")
    return {"git_sha": sha, "git_dirty": None if status is None else bool(status)}
