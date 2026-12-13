import json
from io import StringIO

import pandas as pd
import pytest

from churnguard.core.events import MemoryEventSink
from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_training
from churnguard.stages.stage0_ingest.profile import build_profile
from fakes import MemoryRunStore


def _run(tmp_path, **opts):
    out = StringIO()
    result = run_training(
        RunOptions(to_stage=0, mlflow=False, **opts),
        paths=Paths(work=tmp_path),
        out=out,
        run_store=MemoryRunStore(),
        event_sink=MemoryEventSink(),
    )
    return result, out.getvalue()


def test_build_profile():
    raw = pd.DataFrame(
        {"CustomerID": [1, 2, 3], "Churn": [0, 1, 0], "Tenure": [1.0, None, 3.0], "Gender": ["Male", "Female", "Male"]}
    )
    p = build_profile(raw, label="Churn", text_columns=["Gender"])
    assert (p["rows"], p["columns"], p["null_cells"], p["null_columns"], p["churned"]) == (3, 4, 1, 1, 1)
    assert p["nulls"] == {"Tenure": 1}
    assert p["levels"] == {"Gender": {"Male": 2, "Female": 1}}
    assert p["numeric"]["Tenure"] == {"min": 1.0, "max": 3.0, "mean": 2.0, "median": 2.0}


def test_missing_file_names_the_download_command(tmp_path):
    result, text = _run(tmp_path, config_overrides={"stage0-ingest": {"file": "data/raw/absent.xlsx"}})
    m = read_manifest(result.run_dir / "stage0-ingest" / "manifest.json")
    assert result.exit_code == 1 and m["error"]["failed_step"] == "check_file"
    assert (
        "kaggle datasets download -d ankitverma2010/ecommerce-customer-churn-analysis-and-prediction "
        "--unzip -p data/raw"
    ) in m["error"]["message"]


@pytest.mark.data
def test_stage0_on_the_real_file(tmp_path):
    result, text = _run(tmp_path)
    folder = result.run_dir / "stage0-ingest"
    m = read_manifest(folder / "manifest.json")
    assert (result.exit_code, m["level"]) == (0, "ok")
    assert m["metrics"] == {
        "rows": 5630,
        "columns": 20,
        "bytes": 555610,
        "churned": 948,
        "null_cells": 1856,
        "null_columns": 7,
    }
    assert m["inputs"][0]["sha256"].startswith("db70f1e3") and m["inputs"][0]["sheets"] == ["Data Dict", "E Comm"]
    raw = pd.read_parquet(folder / "raw.parquet")
    assert raw.shape == (5630, 20) and raw["CustomerID"].is_monotonic_increasing
    profile = json.loads((folder / "raw_profile.json").read_text())
    assert profile["levels"]["PreferredLoginDevice"] == {"Mobile Phone": 2765, "Computer": 1634, "Phone": 1231}
    assert "  .. sha256                   sha256 db70f1e3 = pinned" in text
