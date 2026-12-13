import re

import numpy as np
import pytest

from churnguard.core.manifest import (
    MANIFEST_FORMAT,
    Manifest,
    StepRecord,
    db_entry,
    environment_info,
    error_block,
    file_entry,
    read_manifest,
    redact,
    to_jsonable,
    utc_now_iso,
)

ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
KEYS = [
    "manifest_format",
    "stage",
    "stage_number",
    "run_id",
    "run_kind",
    "batch_run_id",
    "model_version",
    "status",
    "level",
    "started_at",
    "finished_at",
    "duration_ms",
    "code",
    "config",
    "environment",
    "inputs",
    "steps",
    "outputs",
    "metrics",
    "decisions",
    "checks",
    "warnings",
    "next",
    "error",
]


def _manifest() -> Manifest:
    return Manifest(
        stage="stage1-data_cleaning",
        stage_number=1,
        run_id="20261220-101500_training_3f9a2c1d",
        run_kind="training",
        batch_run_id="3f9a2c1d-5d1b-4f0e-9a43-0c2b8e61d7aa",
        started_at="2026-12-20T10:15:01.204Z",
    )


def test_level_only_goes_up():
    m = _manifest()
    m.raise_level("warn")
    m.raise_level("ok")
    assert m.level == "warn"
    m.raise_level("error")
    assert m.level == "error"
    with pytest.raises(ValueError):
        m.raise_level("fatal")


def test_to_dict_has_the_design_keys_in_order():
    m = _manifest()
    m.steps.append(StepRecord("families", "ok", "2,077 families", 88))
    m.metrics.update(rows_in=np.int64(5630), churn_rate=np.float64(0.16), nan_metric=float("nan"))
    d = m.to_dict()
    assert list(d) == KEYS
    assert d["manifest_format"] == MANIFEST_FORMAT == "churnguard.stage_manifest/2"
    assert d["steps"] == [{"name": "families", "status": "ok", "detail": "2,077 families", "duration_ms": 88}]
    assert d["metrics"] == {"rows_in": 5630, "churn_rate": 0.16, "nan_metric": None}


def test_write_and_read_round_trip(tmp_path):
    m = _manifest()
    path = m.write(tmp_path)
    assert path == tmp_path / "manifest.json"
    assert read_manifest(path)["run_id"] == m.run_id
    bad = tmp_path / "bad.json"
    bad.write_text('{"manifest_format": "other"}')
    with pytest.raises(ValueError):
        read_manifest(bad)


def test_file_and_db_entries(tmp_path):
    f = tmp_path / "clean.parquet"
    f.write_bytes(b"abc")
    assert file_entry(f, rel_path="clean.parquet", role="export", rows=2077, columns=21, primary=True) == {
        "kind": "file",
        "path": "clean.parquet",
        "sha256": ABC,
        "bytes": 3,
        "rows": 2077,
        "columns": 21,
        "role": "export",
        "primary": True,
    }
    with pytest.raises(ValueError):
        file_entry(f, rel_path="clean.parquet", role="nonsense")
    assert db_entry(
        "training_rows", role="truth", rows_written=0, verified_rows=2077, content_sha256="a" * 64, columns=21
    ) == {
        "kind": "db",
        "table": "training_rows",
        "role": "truth",
        "columns": 21,
        "rows_written": 0,
        "verified_rows": 2077,
        "content_sha256": "a" * 64,
    }
    assert db_entry("training_rows", from_stage="stage1-data_cleaning", where="split = train", rows=1453) == {
        "kind": "db",
        "table": "training_rows",
        "from_stage": "stage1-data_cleaning",
        "filter": "split = train",
        "rows": 1453,
    }


def test_redact_hides_secrets_and_url_passwords():
    text = "postgresql+psycopg2://churnguard_app:s3cr3t@postgres:5432/db failed; token s3cr3t"
    assert redact(text, ("s3cr3t",)) == "postgresql+psycopg2://churnguard_app:***@postgres:5432/db failed; token ***"
    assert redact("x://u:pw@h/db") == "x://u:***@h/db"


def test_error_block_redacts_and_keeps_the_tail():
    try:
        raise RuntimeError("password pw-9 rejected")
    except RuntimeError as exc:
        block = error_block(exc, "load", ("pw-9",))
    assert (block["type"], block["failed_step"], block["message"]) == ("RuntimeError", "load", "password *** rejected")
    assert 0 < len(block["traceback_tail"]) <= 30
    assert all("pw-9" not in line for line in block["traceback_tail"])


def test_environment_info_lists_the_stack():
    env = environment_info()
    assert env["python"].startswith("3.11")
    assert (env["xgboost"], env["scikit_learn"], env["pandas"]) == ("3.2.0", "1.7.2", "2.3.3")


def test_utc_now_iso_format():
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", utc_now_iso())


def test_to_jsonable():
    assert to_jsonable({"a": np.array([1, 2]), 3: (np.bool_(True), float("inf"))}) == {"a": [1, 2], "3": [True, None]}
