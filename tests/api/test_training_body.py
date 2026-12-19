import pytest

from churnguard.api import files
from churnguard.api.bodies import training

pytestmark = [pytest.mark.db, pytest.mark.data]


def test_training_body_reads_the_production_models_run(console_reader):
    body = training.training_body(console_reader)
    run_dir = console_reader.scalar(
        "SELECT b.run_dir FROM model_versions m JOIN batch_runs b ON b.batch_run_id = m.trained_by_run_id "
        "WHERE m.stage = 'production'"
    )
    assert body["source"] == "production" and body["run_id"] == files.run_id_of(run_dir)
    folder = console_reader.paths.base / run_dir
    m = files.manifests(folder)
    assert body["cleaning"]["metrics"] == m["stage1-data_cleaning"]["metrics"]
    assert body["cleaning"]["steps"] == files.read_csv(folder / "stage1-data_cleaning" / "cleaning_steps.csv")
    assert len(body["model"]["curve"]) == len(files.read_csv(folder / "stage4-training" / "threshold_curve.csv"))
    assert body["model"]["thresholds"]["decision_threshold"] == pytest.approx(
        m["stage4-training"]["metrics"]["threshold"], abs=1e-4
    )
    assert body["registry"]["golden"]["status"] in ("match", "mismatch")
    assert body["missing"] == []
    stage = console_reader.scalar("SELECT stage::text FROM model_versions WHERE version = %s", (body["model_version"],))
    assert body["registry"]["stage_now"] == stage == "production"


def test_feature_groups_add_up_to_the_model_inputs(console_reader):
    groups = training.training_body(console_reader)["features"]["groups"]
    assert groups["raw"] + groups["engineered"] + groups["one_hot"] == groups["inputs"]
    assert groups["engineered"] == len(training.training_body(console_reader)["features"]["dictionary"])


def test_metric_sets_come_from_the_run_files(console_reader):
    body = training.training_body(console_reader)
    sets = body["registry"]["sets"]
    assert list(sets) == ["val", "val_scoreable", "test", "test_scoreable"]
    assert all({"n_samples", "recall", "precision", "true_positives"} <= set(s) for s in sets.values())


def test_eda_segments_are_the_training_split(console_reader):
    body = training.eda_body(console_reader)
    n = console_reader.scalar(
        "SELECT count(*) FROM training_rows WHERE split = 'train' AND tenure_months IS NOT NULL "
        "AND dataset_sha256 = %s",
        (body["dataset_sha256"],),
    )
    assert sum(s["n"] for s in body["tenure_segments"]) == n
    unknown = console_reader.one(
        "SELECT count(*) AS n, count(*) FILTER (WHERE churned) AS churned FROM training_rows "
        "WHERE split = 'train' AND tenure_months IS NULL AND dataset_sha256 = %s",
        (body["dataset_sha256"],),
    )
    assert body["tenure_unknown"] == unknown
    total = console_reader.scalar(
        "SELECT count(*) FROM training_rows WHERE split = 'train' AND dataset_sha256 = %s", (body["dataset_sha256"],)
    )
    assert n + body["tenure_unknown"]["n"] == total
    assert body["cramers_v_rule"] == 0.15 and body["tenure_bucket"] == 6
    assert body["tenure0"]["rate"] == pytest.approx(body["tenure0"]["churned"] / body["tenure0"]["n"])


def test_golden_reproduced_is_the_newest_completed_run_that_compared_the_production_version(
    console_reader, project_ids
):
    """The production model's own training run may predate the pinned golden file (no_golden); a later completed
    training run of the same version that did compare is the reproducibility evidence."""
    body = training.training_body(console_reader)["registry"]["golden_reproduced"]
    version = console_reader.scalar("SELECT version FROM model_versions WHERE stage = 'production'")
    s5 = "stage5-evaluation_registry"
    want = None
    for row in console_reader.rows(
        "SELECT run_dir FROM batch_runs WHERE run_type = 'training' AND status = 'completed' "
        "AND run_dir IS NOT NULL ORDER BY completed_at DESC, batch_run_id"
    ):
        folder = console_reader.paths.base / row["run_dir"]
        manifest = files.manifests(folder).get(s5)
        if manifest is None or manifest.get("model_version") != version:
            continue
        path = files.verified(folder, s5, "golden_check.json", manifest)
        check = None if path is None else files.read_json(path)
        if check is None or check["status"] == "no_golden":
            continue
        passes = [r["pass"] for r in check.get("rows", [])]
        want = {
            "run_id": files.run_id_of(row["run_dir"]),
            "status": check["status"],
            "compared": check["compared"],
            "passed": sum(passes),
            "failed": len(passes) - sum(passes),
        }
        break
    assert body is not None and body == want
    assert body["passed"] + body["failed"] == body["compared"]
    assert body["run_id"] != project_ids.failed_training  # a failed run is no evidence
