"""Load the production model from models/registry/<version>/ after checking every hash against
model_versions and the registry manifest (STAGE_PIPELINE_PLAN.md 5.6 step 4)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import xgboost as xgb

from churnguard.core.hashing import sha256_file
from churnguard.stages.stage3_feature_engineering.bundle import FeatureBundle

CHECKED = {
    "model.ubj": "model_sha256",
    "feature_bundle.json": "bundle_sha256",
    "reference_profile.json": "reference_profile_sha256",
}


class ModelHashMismatch(RuntimeError):
    pass


@dataclass(frozen=True)
class LoadedModel:
    model_version_id: int
    version: str
    folder: Path
    booster: xgb.Booster
    bundle: FeatureBundle
    threshold: float
    medium_floor: float
    method: str
    hashes: dict[str, str]


def verify_registry(row: Mapping, base: Path) -> dict[str, str]:
    """sha256 of the three files, checked against the DB row and the registry manifest.json."""
    folder = Path(base) / row["artifact_dir"]
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        raise ModelHashMismatch(f"{row['artifact_dir']}/manifest.json is missing")
    # The registry manifest lists {name: {"sha256", "produced_by"}} (stage5 registry.stage_files).
    listed = {
        name: entry["sha256"] if isinstance(entry, Mapping) else entry
        for name, entry in json.loads(manifest_path.read_text(encoding="utf-8"))["files"].items()
    }
    out: dict[str, str] = {}
    for name, column in CHECKED.items():
        path = folder / name
        if not path.exists():
            raise ModelHashMismatch(f"{row['artifact_dir']}/{name} is missing")
        digest = sha256_file(path)
        for label, expected in (("model_versions", row[column]), ("registry manifest", listed.get(name))):
            if digest != expected:
                raise ModelHashMismatch(
                    f"{row['artifact_dir']}/{name} sha256 {digest[:8]} differs from {label} ({str(expected)[:8]})"
                )
        out[name] = digest
    return out


def load_production(row: Mapping, base: Path) -> LoadedModel:
    hashes = verify_registry(row, base)
    folder = Path(base) / row["artifact_dir"]
    booster = xgb.Booster()
    booster.load_model(str(folder / "model.ubj"))
    return LoadedModel(
        row["model_version_id"],
        row["version"],
        folder,
        booster,
        FeatureBundle.load(folder / "feature_bundle.json"),
        float(row["decision_threshold"]),
        float(row["medium_floor"]),
        row["threshold_method"],
        hashes,
    )
