"""Run-folder reads for the console. A stage file is read only when its sha256 equals the entry in its stage
manifest (the rule the Streamlit dashboard used); hashes are cached by path, mtime and size, so polling a run every
1.5 s does not re-hash unchanged files."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from churnguard.api.reader import jsonable
from churnguard.core.hashing import sha256_file
from churnguard.core.manifest import read_manifest

ENCODING = "utf-8"


def run_id_of(run_dir: str) -> str:
    """`runs/<run_id>/` -> `<run_id>` (batch_runs.run_dir always has this shape)."""
    return run_dir.strip("/").split("/")[-1]


def manifests(run_dir: Path) -> dict[str, dict]:
    return {p.parent.name: read_manifest(p) for p in sorted(run_dir.glob("stage*/manifest.json"))}


@lru_cache(maxsize=4096)
def _sha(path: str, mtime_ns: int, size: int) -> str:
    return sha256_file(Path(path))


def file_sha(path: Path) -> str:
    stat = path.stat()
    return _sha(str(path), stat.st_mtime_ns, stat.st_size)


def output_entry(manifest: dict, filename: str) -> dict | None:
    return next((o for o in manifest.get("outputs", []) if o.get("kind") == "file" and o.get("path") == filename), None)


def file_state(run_dir: Path, stage: str, filename: str, manifest: dict | None) -> str:
    """ok (sha256 matches), changed (file differs from the run), or missing (no file or no manifest entry)."""
    entry = output_entry(manifest or {}, filename)
    path = run_dir / stage / filename
    if entry is None or not path.is_file():
        return "missing"
    return "ok" if file_sha(path) == entry["sha256"] else "changed"


def verified(run_dir: Path, stage: str, filename: str, manifest: dict | None = None) -> Path | None:
    if manifest is None:
        manifest = manifests(run_dir).get(stage)
    return run_dir / stage / filename if file_state(run_dir, stage, filename, manifest) == "ok" else None


def state_note(stage: str, filename: str, state: str) -> str:
    return f"{stage}/{filename}: {'changed since the run' if state == 'changed' else 'missing'}"


def changed_files(run_dir: Path, stage: str, manifest: dict) -> list[str]:
    """The stage's own files (not registry copies or moved landing files) that no longer match the run."""
    out = []
    for entry in manifest.get("outputs", []):
        if entry.get("kind") != "file" or entry.get("role") in ("copy", "moved"):
            continue
        state = file_state(run_dir, stage, entry["path"], manifest)
        if state != "ok":
            out.append(state_note(stage, entry["path"], state))
    return out


def read_json(path: Path):
    return json.loads(path.read_text(encoding=ENCODING))


def json_or_none(path: Path):
    return read_json(path) if path.is_file() else None


def read_csv(path: Path) -> list[dict]:
    return jsonable(pd.read_csv(path).to_dict("records"))
