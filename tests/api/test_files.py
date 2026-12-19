"""Offline: the JSON-safe conversion and the sha256 rule for stage files."""

import json
import uuid
from datetime import UTC, date, datetime
from decimal import Decimal

import numpy as np
import pandas as pd

from churnguard.api import files
from churnguard.api.reader import jsonable
from churnguard.core.hashing import sha256_file
from churnguard.core.manifest import MANIFEST_FORMAT


def test_jsonable_converts_database_and_numpy_types():
    value = {
        "d": Decimal("5895.50"),
        "u": uuid.UUID("4e9d291c-b31f-4f9e-94b8-2458983b92ef"),
        "t": datetime(2026, 12, 18, 15, 26, tzinfo=UTC),
        "day": date(2027, 8, 17),
        "nan": float("nan"),
        "na": pd.NA,
        "n": np.int64(3),
        "rows": [(np.float64(0.5), None)],
    }
    assert jsonable(value) == {
        "d": 5895.5,
        "u": "4e9d291c-b31f-4f9e-94b8-2458983b92ef",
        "t": "2026-12-18T15:26:00+00:00",
        "day": "2027-08-17",
        "nan": None,
        "na": None,
        "n": 3,
        "rows": [[0.5, None]],
    }


def _stage(tmp_path, files_: dict[str, str], role="report"):
    folder = tmp_path / "run" / "stage2-eda"
    folder.mkdir(parents=True)
    outputs = []
    for name, text in files_.items():
        (folder / name).write_text(text)
        outputs.append({"kind": "file", "path": name, "sha256": sha256_file(folder / name), "role": role})
    manifest = {"manifest_format": MANIFEST_FORMAT, "stage": "stage2-eda", "outputs": outputs}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path / "run", manifest


def test_verified_file_ok_changed_and_missing(tmp_path):
    run, manifest = _stage(tmp_path, {"a.csv": "x,y\n1,\n", "b.json": "{}"})
    assert files.file_state(run, "stage2-eda", "a.csv", manifest) == "ok"
    assert files.verified(run, "stage2-eda", "a.csv") == run / "stage2-eda" / "a.csv"
    (run / "stage2-eda" / "b.json").write_text('{"edited": true}')
    assert files.file_state(run, "stage2-eda", "b.json", manifest) == "changed"
    assert files.verified(run, "stage2-eda", "b.json", manifest) is None
    assert files.file_state(run, "stage2-eda", "nope.csv", manifest) == "missing"
    assert files.changed_files(run, "stage2-eda", manifest) == ["stage2-eda/b.json: changed since the run"]


def test_manifests_and_csv_rows(tmp_path):
    run, _ = _stage(tmp_path, {"a.csv": "x,y\n1,\n2,b\n"})
    assert list(files.manifests(run)) == ["stage2-eda"]
    assert files.read_csv(run / "stage2-eda" / "a.csv") == [{"x": 1, "y": None}, {"x": 2, "y": "b"}]
    assert files.run_id_of("runs/20261218-162120_training_6423f8d9/") == "20261218-162120_training_6423f8d9"
    assert files.json_or_none(run / "missing.json") is None
