import time

import pytest

from churnguard.stages.stage4_training.tracking import MlflowTracker


def test_an_unreachable_server_is_reported_fast():
    tracker = MlflowTracker("http://127.0.0.1:9", "churnguard-test", timeout_s=1.0)
    t0 = time.monotonic()
    assert tracker.healthy() is False
    assert time.monotonic() - t0 < 3


@pytest.mark.mlflow
def test_log_training_creates_a_run(tmp_path):
    from mlflow.tracking import MlflowClient

    artifact = tmp_path / "thresholds.json"
    artifact.write_text('{"decision_threshold": 0.26}')
    tracker = MlflowTracker("http://127.0.0.1:5000", "churnguard-test", timeout_s=5.0)
    assert tracker.healthy()
    run_id = tracker.log_training(
        run_name="test",
        params={"max_depth": 7},
        metrics={"val_auc": 0.93},
        tags={"run_kind": "training"},
        artifacts=[artifact],
    )
    tracker.log_to_existing(run_id, {"test_auc": 0.91})
    run = MlflowClient("http://127.0.0.1:5000").get_run(run_id)
    assert run.data.params["max_depth"] == "7" and run.data.metrics["test_auc"] == 0.91
