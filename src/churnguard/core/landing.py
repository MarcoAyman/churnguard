"""The landing seam (STAGE_PIPELINE_PLAN.md 2.3): landing/incoming holds only work still to do. A processed
file moves to landing/processed/<run_id>/, a refused one to landing/rejected/ with a .reason.txt beside it."""

from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path

FILE_PATTERN = re.compile(r"^(customers|outcomes)_(\d{4}-\d{2}-\d{2})\.csv$")
KIND_OF_PREFIX = {"customers": "scoring", "outcomes": "labels"}


class LandingError(ValueError):
    pass


def parse_name(path: str | Path) -> tuple[str, date]:
    name = Path(path).name
    match = FILE_PATTERN.match(name)
    if not match:
        raise LandingError(f"{name}: expected customers_YYYY-MM-DD.csv or outcomes_YYYY-MM-DD.csv")
    try:
        return match.group(1), date.fromisoformat(match.group(2))
    except ValueError:
        raise LandingError(f"{name}: {match.group(2)} is not a date") from None


def kind_of(path: str | Path) -> str:
    return KIND_OF_PREFIX[parse_name(path)[0]]


def _order(path: Path) -> tuple:
    try:
        prefix, as_of = parse_name(path)
        return (0, as_of, 0 if prefix == "outcomes" else 1, path.name)
    except LandingError:
        return (1, date.max, 2, path.name)  # unknown names last; the watcher rejects them


def landed_files(incoming: Path) -> list[Path]:
    """Files waiting in incoming/, oldest as_of first, an outcomes file before the customers file of the same
    date (its labels run grades the previous month before the next scoring run). Skips *.tmp and dotfiles."""
    if not incoming.is_dir():
        return []
    files = [p for p in incoming.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix != ".tmp"]
    return sorted(files, key=_order)


def next_landed_file(incoming: Path) -> Path | None:
    files = landed_files(incoming)
    return files[0] if files else None


def _free_name(folder: Path, name: str) -> Path:
    target = folder / name
    stem, suffix, n = Path(name).stem, Path(name).suffix, 1
    while target.exists():
        target = folder / f"{stem}-{n}{suffix}"
        n += 1
    return target


def move_processed(path: Path, processed_dir: Path) -> Path:
    processed_dir.mkdir(parents=True, exist_ok=True)
    target = processed_dir / path.name
    os.replace(path, target)
    return target


def move_rejected(path: Path, rejected_dir: Path, reason: str) -> Path:
    rejected_dir.mkdir(parents=True, exist_ok=True)
    target = _free_name(rejected_dir, path.name)
    os.replace(path, target)
    (rejected_dir / f"{target.name}.reason.txt").write_text(reason.rstrip() + "\n", encoding="utf-8")
    return target


def processed_by(conn, sha256: str) -> str | None:
    """run_dir of a non-failed scoring or labels run that already took a file with this sha256."""
    row = conn.execute(
        "SELECT run_dir FROM batch_runs WHERE source_sha256 = %s AND status <> 'failed' AND run_type <> 'training' "
        "LIMIT 1",
        (sha256,),
    ).fetchone()
    return None if row is None else (row[0] or "an earlier run")
