"""The snapshot holds exactly the API bodies (run details through publishable), is byte-identical when exported
twice, and never holds raw dataset rows."""

import json

import pytest

from churnguard.api import export
from churnguard.api.bodies import common, runs

pytestmark = [pytest.mark.db, pytest.mark.data]
SAME_AS_API = {
    "overview.json": "/api/overview",
    "training.json": "/api/training",
    "eda.json": "/api/eda",
    "model.json": "/api/model",
    "risk.json": "/api/risk",
    "trend.json": "/api/trend",
    "monitoring.json": "/api/monitoring",
    "cohorts.json": "/api/cohorts",
    "db/schema.json": "/api/db/schema",
}


@pytest.fixture
def exported(console_reader, tmp_path):
    return export.write_export(console_reader, tmp_path / "data")


def _file(out, rel):
    return json.loads((out / rel).read_text(encoding="utf-8"))


def test_export_bodies_equal_the_api_bodies(exported, console, console_reader):
    for rel, url in SAME_AS_API.items():
        assert _file(exported, rel) == console.get(url).json(), rel
    meta = _file(exported, "meta.json")
    project = common.latest_project(console_reader)
    assert meta["runs"] == project.ids and meta["project_run_id"] == project.ids[0]
    assert meta["format"] == export.FORMAT
    for run_id in meta["runs"]:
        api = console.get(f"/api/runs/{run_id}").json()
        assert _file(exported, f"runs/{run_id}.json") == runs.publishable(api), run_id
    assert (
        _file(exported, f"replay/{meta['project_run_id']}.json")
        == console.get(f"/api/runs/{meta['project_run_id']}/replay").json()
    )
    listed = _file(exported, "runs.json")
    assert [r["run_id"] for r in listed["runs"]] == meta["runs"] and listed["default"] == meta["project_run_id"]
    assert [r for r in listed["runs"]] == [console.get(f"/api/runs/{i}").json()["run"] for i in meta["runs"]]
    for pid in meta["lineage_ids"]:
        assert _file(exported, f"lineage/{pid}.json") == console.get(f"/api/lineage/{pid}").json()
    assert len(meta["lineage_ids"]) <= export.LINEAGE_TOP


def test_export_twice_is_byte_identical(console_reader, tmp_path):
    first = export.write_export(console_reader, tmp_path / "a")
    second = export.write_export(console_reader, tmp_path / "b")
    names = sorted(p.relative_to(first).as_posix() for p in first.rglob("*.json"))
    assert names == sorted(p.relative_to(second).as_posix() for p in second.rglob("*.json"))
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_export_never_holds_raw_dataset_rows(exported):
    for path in (exported / "runs").glob("*.json"):
        for item in json.loads(path.read_text())["drawers"].values():
            shown = item["preview"]
            if shown and item["stage"] in runs.RAW_ROW_STAGES and shown["path"].endswith(".parquet"):
                assert shown["kind"] == "withheld" and "rows" not in shown, shown["path"]
    assert not (exported / "db" / "training_rows.json").exists()
    assert sorted(p.name for p in (exported / "db").iterdir()) == ["schema.json"]


def test_export_refuses_without_a_run_project(console_reader, tmp_path, monkeypatch):
    monkeypatch.setattr(common, "latest_project", lambda reader: None)
    out = tmp_path / "data"
    out.mkdir()
    (out / "keep.json").write_text("{}")
    with pytest.raises(export.NothingToExport):
        export.write_export(console_reader, out)
    assert [p.name for p in out.iterdir()] == ["keep.json"]


def test_every_snapshot_path_can_be_committed():
    """`runs/` in .gitignore (the pipeline's run folders) once also matched web/public/data/runs/."""
    import subprocess

    from churnguard.core.paths import REPO_ROOT

    paths = [
        f"web/public/data/{p}"
        for p in ("meta.json", "runs/x.json", "replay/x.json", "lineage/1.json", "db/schema.json")
    ]
    found = subprocess.run(["git", "check-ignore", "--no-index", *paths], cwd=REPO_ROOT, capture_output=True, text=True)
    assert found.stdout == "", f"git-ignored: {found.stdout}"
