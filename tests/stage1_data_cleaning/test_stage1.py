import io
import json

import pandas as pd
import pytest

from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_training

pytestmark = [pytest.mark.db, pytest.mark.data]
LEAK = "duplicate-customer leak: 3,553 copies removed, 2,077 customers kept; 5 exact pairs remain"


def test_stage1_outputs(training_run_factory):
    result, text = training_run_factory(1)
    folder = result.run_dir / "stage1-data_cleaning"
    m = read_manifest(folder / "manifest.json")
    assert (result.exit_code, m["level"], m["warnings"]) == (0, "warn", [LEAK])
    assert {
        k: m["metrics"][k]
        for k in (
            "rows_in",
            "aliases_mapped",
            "rejected",
            "families",
            "copies_removed",
            "exact_copies_removed",
            "exact_pairs_all",
            "exact_pairs_kept",
            "rows_out",
            "train_rows",
            "val_rows",
            "test_rows",
        )
    } == {
        "rows_in": 5630,
        "aliases_mapped": 2924,
        "rejected": 0,
        "families": 2077,
        "copies_removed": 3553,
        "exact_copies_removed": 274,
        "exact_pairs_all": 557,
        "exact_pairs_kept": 5,
        "rows_out": 2077,
        "train_rows": 1453,
        "val_rows": 312,
        "test_rows": 312,
    }
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        [
            "clean.parquet",
            "cleaning_report.json",
            "cleaning_steps.csv",
            "duplicate_families.csv",
            "split_summary.csv",
            "manifest.json",
        ]
    )
    assert pd.read_parquet(folder / "clean.parquet").shape == (2077, 21)
    steps = pd.read_csv(folder / "cleaning_steps.csv")
    assert list(steps.columns) == ["step", "column", "rule", "rows_affected", "detail"]  # design 5.1 names first
    assert steps["step"].value_counts().to_dict() == {
        "clip": 12,
        "aliases": 4,
        "dedupe_id": 1,
        "reject": 1,
        "dedupe_families": 1,
    }
    assert len(pd.read_csv(folder / "duplicate_families.csv")) == 3553
    split = pd.read_csv(folder / "split_summary.csv").set_index("split")
    assert split.loc[
        ["train", "val", "test"], ["rows", "churned", "tenure0_rows", "scoreable_rows", "scoreable_churned"]
    ].values.tolist() == [[1453, 235, 272, 1181, 94], [312, 51, 49, 263, 25], [312, 50, 50, 262, 25]]
    report = json.loads((folder / "cleaning_report.json").read_text())
    assert report["leak"]["copies_removed"] == 3553 and report["dedupe"] == "one_per_family"
    assert report["leak"]["near_pairs_kept"] == 12
    assert report["leak"]["cross_split_pairs"] == {
        "total": 4,
        "train-val": 2,
        "train-test": 1,
        "val-test": 1,
        "exact": 1,
    }
    db = next(o for o in m["outputs"] if o["kind"] == "db")
    assert db["table"] == "training_rows" and db["verified_rows"] == 2077 and len(db["content_sha256"]) == 64
    assert "  status  WARN" in text and "training_rows" in text


def test_a_second_run_verifies_instead_of_writing(training_run_factory, settings, tmp_path):
    training_run_factory(1)
    out = io.StringIO()
    result = run_training(
        RunOptions(to_stage=1, database="test", mlflow=False), settings=settings, paths=Paths(work=tmp_path), out=out
    )
    m = read_manifest(result.run_dir / "stage1-data_cleaning" / "manifest.json")
    db = next(o for o in m["outputs"] if o["kind"] == "db")
    assert (db["rows_written"], db["verified_rows"]) == (0, 2077)
    assert "training_rows verified (2,077 rows)" in out.getvalue()
