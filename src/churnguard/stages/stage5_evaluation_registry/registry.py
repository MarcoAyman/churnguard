"""The staged model registry: copy the files to a hidden staging folder, check every sha256, write the registry
manifest, then rename into models/registry/<version>/ only after the model_versions row is in place."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping, Sequence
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


VERIFIED_FIELDS = ("model_sha256", "bundle_sha256", "reference_profile_sha256", "decision_threshold", "medium_floor")
_ROW_KEYS = (
    "model_version_id",
    "stage",
    "artifact_dir",
    "manifest_sha256",
    *VERIFIED_FIELDS,
    "trained_by_run_id",
    "trained_by_run_dir",
)


def find_version(conn, version: str) -> dict | None:
    """model_versions row (_ROW_KEYS: ids, stage, artifact_dir, manifest_sha256, the VERIFIED_FIELDS,
    trained_by_run_id and the trained_by_run_dir of that batch run) or None."""
    row = conn.execute(
        "SELECT m.model_version_id, m.stage::text, m.artifact_dir, m.manifest_sha256, m.model_sha256, "
        "m.bundle_sha256, m.reference_profile_sha256, m.decision_threshold, m.medium_floor, "
        "m.trained_by_run_id::text, b.run_dir FROM model_versions m "
        "LEFT JOIN batch_runs b ON b.batch_run_id = m.trained_by_run_id WHERE m.version = %s",
        (version,),
    ).fetchone()
    if row is None:
        return None
    return dict(zip(_ROW_KEYS, row, strict=True))


def _short(value: object) -> str:
    return value[:8] if isinstance(value, str) else repr(value)


def verify_registered(
    row: Mapping, current: Mapping, final_dir: Path | None, registry_files: Sequence[str]
) -> list[str]:
    """Differences between a registered version and this run; [] means verified. Compares each VERIFIED_FIELDS
    value of this run (current) with the row, exactly. With final_dir (the registry copy): the folder holds
    exactly registry_files, manifest.json has the row's manifest_sha256, and every file listed in it has its
    sha256 on disk."""
    diffs = [
        f"{key}: this run {_short(current[key])} != registered {_short(row[key])}"
        for key in VERIFIED_FIELDS
        if current[key] != row[key]
    ]
    if final_dir is None:
        return diffs
    final_dir = Path(final_dir)
    on_disk = {p.name for p in final_dir.iterdir()} if final_dir.is_dir() else set()
    for name in sorted(set(registry_files) - on_disk):
        diffs.append(f"{name}: missing from {final_dir.name}/")
    for name in sorted(on_disk - set(registry_files)):
        diffs.append(f"{name}: not a registry file, found in {final_dir.name}/")
    manifest_path = final_dir / "manifest.json"
    if not manifest_path.exists():
        return diffs
    if sha256_file(manifest_path) != row["manifest_sha256"]:
        diffs.append(
            f"manifest.json: sha256 differs from model_versions.manifest_sha256 ({_short(row['manifest_sha256'])})"
        )
    files = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    for name, entry in files.items():
        want = entry["sha256"] if isinstance(entry, Mapping) else entry
        if (final_dir / name).exists() and sha256_file(final_dir / name) != want:
            diffs.append(f"{name}: sha256 differs from the registry manifest ({_short(want)})")
    return diffs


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
