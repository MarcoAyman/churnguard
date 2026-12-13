"""The staged model registry: copy the files to a hidden staging folder, check every sha256, write the registry
manifest, then rename into models/registry/<version>/ only after the model_versions row is in place."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path

from psycopg.types.json import Jsonb

from churnguard.core.hashing import sha256_file

REGISTRY_FILES = (
    "model.ubj",
    "feature_bundle.json",
    "reference_profile.json",
    "thresholds.json",
    "metrics.json",
    "shap_summary.json",
    "manifest.json",
)
REGISTRY_FORMAT = "churnguard.registry_manifest/1"


class RegistryError(RuntimeError):
    """A registry copy or rename that must not go ahead."""


def stage_files(
    sources: Mapping[str, Path],
    registry_dir: Path,
    version: str,
    id8: str,
    meta: Mapping,
    *,
    expected_sha256: Mapping[str, str] | None = None,
) -> Path:
    """Copy the 6 source files to registry_dir/.staging-<version>-<id8>/, check each copy's sha256 against
    expected_sha256 (the producing stage manifests) and against the source, then write manifest.json =
    {'format': 'churnguard.registry_manifest/1', 'version', 'files': {name: sha256}, **meta}. RegistryError on
    any mismatch (message names the file and both sha256 prefixes)."""
    staging = Path(registry_dir) / f".staging-{version}-{id8}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    files: dict[str, str] = {}
    try:
        for name, src in sources.items():
            source_sha = sha256_file(src)
            if expected_sha256 is not None and expected_sha256.get(name) != source_sha:
                want = str(expected_sha256.get(name))
                raise RegistryError(f"{name}: sha256 {source_sha[:8]} differs from its stage manifest ({want[:8]})")
            target = staging / name
            shutil.copyfile(src, target)
            copy_sha = sha256_file(target)
            if copy_sha != source_sha:
                raise RegistryError(f"{name}: copy sha256 {copy_sha[:8]} differs from the source ({source_sha[:8]})")
            files[name] = copy_sha
        manifest = {"format": REGISTRY_FORMAT, "version": version, "files": files, **meta}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return staging


def finalize_staging(staging: Path, registry_dir: Path, version: str) -> Path:
    """os.rename to registry_dir/<version>; RegistryError('models/registry/v2.0.0 already exists') if present."""
    final = Path(registry_dir) / version
    if final.exists():
        raise RegistryError(f"models/registry/{version} already exists")
    os.rename(staging, final)
    return final


def find_version(conn, version: str) -> dict | None:
    """model_versions row (model_version_id, stage, model_sha256, artifact_dir, trained_by_run_id and the
    trained_by_run_dir of that batch run) or None."""
    row = conn.execute(
        "SELECT m.model_version_id, m.stage::text, m.model_sha256, m.artifact_dir, m.trained_by_run_id::text, "
        "b.run_dir FROM model_versions m LEFT JOIN batch_runs b ON b.batch_run_id = m.trained_by_run_id "
        "WHERE m.version = %s",
        (version,),
    ).fetchone()
    if row is None:
        return None
    keys = ("model_version_id", "stage", "model_sha256", "artifact_dir", "trained_by_run_id", "trained_by_run_dir")
    return dict(zip(keys, row, strict=True))


def register(conn, row: Mapping, *, passed: bool) -> int:
    """INSERT the row with stage 'candidate', then UPDATE stage to 'staging' (passed) or 'rejected'; returns the
    model_version_id. One transaction: the caller commits after finalize_staging succeeds."""
    data = {k: (Jsonb(v) if isinstance(v, dict | list) else v) for k, v in row.items() if k != "stage"}
    columns = ", ".join(data)
    marks = ", ".join(["%s"] * len(data))
    model_version_id = conn.execute(
        f"INSERT INTO model_versions ({columns}, stage) VALUES ({marks}, 'candidate') RETURNING model_version_id",
        tuple(data.values()),
    ).fetchone()[0]
    conn.execute(
        "UPDATE model_versions SET stage = %s WHERE model_version_id = %s",
        ("staging" if passed else "rejected", model_version_id),
    )
    return int(model_version_id)
