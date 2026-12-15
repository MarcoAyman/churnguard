import io
import json
from types import SimpleNamespace

from churnguard.core.events import MemoryEventSink
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, StageFailed, run_project, run_scoring, run_training


class StoreStub:
    def __init__(self):
        self.rows, self.lock_depth, self.n = {}, 0, 0

    def acquire_lock(self):
        self.lock_depth += 1

    def release_lock(self):
        self.lock_depth -= 1

    def reap_stale(self):
        return []

    def open_run(self, run_type, triggered_by, config_sha256, code_version):
        from datetime import UTC, datetime

        self.n += 1
        rid = f"{self.n:08x}-0000-4000-8000-000000000000"
        self.rows[rid] = {"type": run_type, "trigger": triggered_by, "status": "running"}
        return rid, datetime(2027, 1, 19, 10, 0, self.n, tzinfo=UTC)

    def set_run_dir(self, rid, run_dir):
        self.rows[rid]["dir"] = run_dir

    def close_completed(self, rid, model_version_id=None):
        self.rows[rid]["status"] = "completed"

    def close_failed(self, rid, stage, step, message):
        self.rows[rid].update(status="failed", stage=stage, message=message)


def _loader(fail: str | None = None, alert: str | None = None):
    def load(spec):
        def run(ctx):
            first = ctx.spec.steps[0] if ctx.spec.name != "stage7-monitoring" else "drift_data"
            with ctx.step(first) as s:
                s.detail = f"{spec.name} ran"
            if spec.name == fail:
                raise StageFailed("boom", "x")
            if spec.name == alert:
                ctx.alert = True
            ctx.model_version_id = 7 if spec.name == "stage5-evaluation_registry" else ctx.model_version_id

        return SimpleNamespace(run=run)

    return load


def _landed(paths, name="customers_2027-01-19.csv"):
    paths.incoming_dir.mkdir(parents=True, exist_ok=True)
    (paths.incoming_dir / name).write_text("CustomerID\n")
    return paths.incoming_dir / name


def test_a_scoring_run_has_stages_6_to_8_and_a_file_trigger(tmp_path):
    store, paths, out = StoreStub(), Paths(work=tmp_path), io.StringIO()
    result = run_scoring(
        _landed(paths),
        RunOptions(triggered_by="file_arrival"),
        paths=paths,
        out=out,
        run_store=store,
        event_sink=MemoryEventSink(),
        stage_loader=_loader(),
    )
    assert result.status == "completed" and list(result.levels) == [
        "stage6-batch_scoring",
        "stage7-monitoring",
        "stage8-reporting",
    ]
    row = next(iter(store.rows.values()))
    assert row["type"] == "scoring" and row["trigger"] == "file_arrival" and "_scoring_" in row["dir"]
    manifest = json.loads((result.run_dir / "stage6-batch_scoring" / "manifest.json").read_text())
    assert manifest["config"]["file"] == "config/pipeline.yaml"


def test_an_outcomes_file_runs_stages_7_and_8(tmp_path):
    paths = Paths(work=tmp_path)
    result = run_scoring(
        _landed(paths, "outcomes_2027-02-18.csv"),
        paths=paths,
        out=io.StringIO(),
        run_store=StoreStub(),
        event_sink=MemoryEventSink(),
        stage_loader=_loader(),
    )
    assert list(result.levels) == ["stage7-monitoring", "stage8-reporting"] and result.run_dir.name.count("_labels_")


def test_an_alert_gives_exit_2(tmp_path):
    paths = Paths(work=tmp_path)
    result = run_scoring(
        _landed(paths),
        paths=paths,
        out=io.StringIO(),
        run_store=StoreStub(),
        event_sink=MemoryEventSink(),
        stage_loader=_loader(alert="stage7-monitoring"),
    )
    assert result.exit_code == 2


def test_the_request_file_moves_into_the_run_folder(tmp_path):
    paths = Paths(work=tmp_path)
    claimed = tmp_path / "claimed.json"
    claimed.write_text('{"kind": "training"}')
    result = run_training(
        RunOptions(request_file=str(claimed), mlflow=False),
        paths=paths,
        out=io.StringIO(),
        run_store=StoreStub(),
        event_sink=MemoryEventSink(),
        stage_loader=_loader(),
    )
    assert (result.run_dir / "request.json").read_text() == '{"kind": "training"}' and not claimed.exists()


def test_project_runs_training_then_the_simulated_month_under_one_lock(tmp_path):
    store, paths, out = StoreStub(), Paths(work=tmp_path), io.StringIO()
    depths = []

    def simulate(scenario, **kwargs):
        depths.append(store.lock_depth)
        return [_landed(paths, "outcomes_2027-02-18.csv"), _landed(paths, "customers_2027-02-18.csv")]

    result = run_project(
        RunOptions(mlflow=False),
        simulate=simulate,
        paths=paths,
        out=out,
        run_store=store,
        event_sink=MemoryEventSink(),
        stage_loader=_loader(),
    )
    assert [r["type"] for r in store.rows.values()] == ["training", "labels", "scoring"]
    assert depths == [1] and store.lock_depth == 0 and result.exit_code == 0
    assert "ChurnGuard run project" in out.getvalue()


def test_a_failed_training_blocks_the_scoring_stages(tmp_path):
    store, paths, out = StoreStub(), Paths(work=tmp_path), io.StringIO()
    result = run_project(
        RunOptions(mlflow=False),
        simulate=lambda *a, **k: [],
        paths=paths,
        out=out,
        run_store=store,
        event_sink=MemoryEventSink(),
        stage_loader=_loader(fail="stage5-evaluation_registry"),
    )
    text = out.getvalue()
    assert result.exit_code == 1 and result.scoring is None and len(store.rows) == 1
    assert "--- stage6-batch_scoring" in text and "BLOCKED (stage5-evaluation_registry failed)" in text


def test_a_failed_month_run_moves_its_file_to_rejected(tmp_path):
    from churnguard.core.runner import run_next_month

    paths = Paths(work=tmp_path)
    result = run_next_month(
        RunOptions(mlflow=False),
        simulate=lambda *a, **k: [_landed(paths)],
        paths=paths,
        out=io.StringIO(),
        run_store=StoreStub(),
        event_sink=MemoryEventSink(),
        stage_loader=_loader(fail="stage6-batch_scoring"),
    )
    assert result.scoring.status == "failed" and not (paths.incoming_dir / "customers_2027-01-19.csv").exists()
    reason = (paths.rejected_dir / "customers_2027-01-19.csv.reason.txt").read_text()
    assert f"run {result.scoring.run_id} failed at stage6-batch_scoring" in reason


def test_project_json_links_the_runs(tmp_path):
    store, paths = StoreStub(), Paths(work=tmp_path)
    result = run_project(
        RunOptions(mlflow=False),
        simulate=lambda *a, **k: [_landed(paths)],
        paths=paths,
        out=io.StringIO(),
        run_store=store,
        event_sink=MemoryEventSink(),
        stage_loader=_loader(),
    )
    project = json.loads((result.training.run_dir / "project.json").read_text())
    assert project["status"] == "completed" and project["scoring"] == result.scoring.run_id
    failed = run_project(
        RunOptions(mlflow=False),
        simulate=lambda *a, **k: [],
        paths=paths,
        out=io.StringIO(),
        run_store=store,
        event_sink=MemoryEventSink(),
        stage_loader=_loader(fail="stage5-evaluation_registry"),
    )
    project = json.loads((failed.training.run_dir / "project.json").read_text())
    assert project["status"] == "failed" and project["blocked_by"] == "stage5-evaluation_registry"


def test_the_request_file_moves_across_mounts(tmp_path, monkeypatch):
    """In the watcher container landing/ and runs/ are separate bind mounts: a rename between them fails with
    EXDEV, so the request file is copied, then removed."""
    import errno
    import os

    real_rename = os.rename

    def rename_across_devices(src, dst, *args, **kwargs):
        if str(src).endswith("claimed.json"):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_rename(src, dst, *args, **kwargs)

    def replace_across_devices(src, dst, *args, **kwargs):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    paths = Paths(work=tmp_path)
    claimed = tmp_path / "claimed.json"
    claimed.write_text('{"kind": "training"}')
    monkeypatch.setattr(os, "rename", rename_across_devices)
    monkeypatch.setattr(os, "replace", replace_across_devices)
    result = run_training(
        RunOptions(request_file=str(claimed), mlflow=False),
        paths=paths,
        out=io.StringIO(),
        run_store=StoreStub(),
        event_sink=MemoryEventSink(),
        stage_loader=_loader(),
    )
    assert result.status == "completed"
    assert (result.run_dir / "request.json").read_text() == '{"kind": "training"}' and not claimed.exists()
