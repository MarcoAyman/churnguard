"""manifest.json, one schema for all nine stages: churnguard.stage_manifest/2 (STAGE_PIPELINE_PLAN.md 6.1).

Own output paths are relative to the stage folder, same-run inputs relative to the run folder, everything
else relative to the repo root. metrics is flat key -> number so the dashboard can chart it.
"""

from __future__ import annotations

import json
import math
import platform
import re
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from churnguard.core.hashing import sha256_file

MANIFEST_FORMAT = "churnguard.stage_manifest/2"
LEVELS = ("ok", "warn", "critical", "error")
STEP_STATUSES = ("ok", "warn", "failed", "skipped")
ROLES = ("truth", "export", "artifact", "report", "copy", "moved")
_RANK = {level: i for i, level in enumerate(LEVELS)}
_URL_PASSWORD = re.compile(r"(\w+(?:\+\w+)?://[^:/@\s]+:)[^@\s]+@")
_STACK = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("scikit_learn", "scikit-learn"),
    ("xgboost", "xgboost"),
    ("optuna", "optuna"),
    ("mlflow_skinny", "mlflow-skinny"),
    ("pyarrow", "pyarrow"),
)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def to_jsonable(obj: object) -> object:
    """JSON-safe copy: numpy to Python, NaN and inf to None, Path and dates to strings."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, bool | np.bool_):
        return bool(obj)
    if isinstance(obj, int | np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, datetime | date):
        return obj.isoformat()
    return obj


def redact(text: str, secrets: Sequence[str] = ()) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return _URL_PASSWORD.sub(r"\1***@", text)


@dataclass
class StepRecord:
    name: str
    status: str
    detail: str
    duration_ms: int

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "detail": self.detail, "duration_ms": self.duration_ms}


@dataclass
class Manifest:
    stage: str
    stage_number: int
    run_id: str
    run_kind: str
    batch_run_id: str
    started_at: str
    model_version: str | None = None
    status: str = "running"
    level: str = "ok"
    finished_at: str | None = None
    duration_ms: int | None = None
    code: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    environment: dict = field(default_factory=dict)
    inputs: list[dict] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    outputs: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    decisions: list[dict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    next: list[dict] = field(default_factory=list)
    error: dict | None = None

    def raise_level(self, level: str) -> None:
        if level not in _RANK:
            raise ValueError(f"unknown level {level!r}; one of {LEVELS}")
        if _RANK[level] > _RANK[self.level]:
            self.level = level

    def to_dict(self) -> dict:
        return to_jsonable(
            {
                "manifest_format": MANIFEST_FORMAT,
                "stage": self.stage,
                "stage_number": self.stage_number,
                "run_id": self.run_id,
                "run_kind": self.run_kind,
                "batch_run_id": self.batch_run_id,
                "model_version": self.model_version,
                "status": self.status,
                "level": self.level,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "duration_ms": self.duration_ms,
                "code": self.code,
                "config": self.config,
                "environment": self.environment,
                "inputs": self.inputs,
                "steps": [s.to_dict() for s in self.steps],
                "outputs": self.outputs,
                "metrics": self.metrics,
                "decisions": self.decisions,
                "checks": self.checks,
                "warnings": self.warnings,
                "next": self.next,
                "error": self.error,
            }
        )

    def write(self, folder: Path) -> Path:
        path = Path(folder) / "manifest.json"
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        return path


def read_manifest(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("manifest_format") != MANIFEST_FORMAT:
        raise ValueError(f"{path}: not a {MANIFEST_FORMAT} file")
    return data


def file_entry(
    path: Path,
    *,
    rel_path: str,
    role: str | None = None,
    rows: int | None = None,
    columns: int | None = None,
    from_stage: str | None = None,
    primary: bool = False,
) -> dict:
    if role is not None and role not in ROLES:
        raise ValueError(f"unknown role {role!r}; one of {ROLES}")
    entry: dict = {"kind": "file", "path": rel_path, "sha256": sha256_file(path), "bytes": Path(path).stat().st_size}
    for key, value in (("rows", rows), ("columns", columns), ("from_stage", from_stage), ("role", role)):
        if value is not None:
            entry[key] = int(value) if key in ("rows", "columns") else value
    if primary:
        entry["primary"] = True
    return entry


def db_entry(
    table: str,
    *,
    role: str | None = None,
    from_stage: str | None = None,
    where: str | None = None,
    rows: int | None = None,
    columns: int | None = None,
    rows_written: int | None = None,
    verified_rows: int | None = None,
    content_sha256: str | None = None,
) -> dict:
    if role is not None and role not in ROLES:
        raise ValueError(f"unknown role {role!r}; one of {ROLES}")
    entry: dict = {"kind": "db", "table": table}
    for key, value in (
        ("role", role),
        ("from_stage", from_stage),
        ("filter", where),
        ("rows", rows),
        ("columns", columns),
        ("rows_written", rows_written),
        ("verified_rows", verified_rows),
        ("content_sha256", content_sha256),
    ):
        if value is not None:
            entry[key] = value
    return entry


def environment_info() -> dict:
    out: dict = {"python": platform.python_version()}
    for key, dist in _STACK:
        try:
            out[key] = version(dist)
        except PackageNotFoundError:
            out[key] = None
    return out


def error_block(exc: BaseException, failed_step: str | None, secrets: Sequence[str] = ()) -> dict:
    lines = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).splitlines()[-30:]
    return {
        "type": type(exc).__name__,
        "message": redact(str(exc), secrets),
        "failed_step": failed_step,
        "traceback_tail": [redact(line, secrets) for line in lines],
    }
