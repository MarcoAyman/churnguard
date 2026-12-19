"""Training story (stages 0 to 5 of the production model's training run, verified files only; a file that is
missing or changed since the run is listed in `missing`, never skipped silently) and the EDA body (training-split
rows of the production dataset from training_rows)."""

from __future__ import annotations

from pathlib import Path

from churnguard.api import files
from churnguard.api.reader import Reader, jsonable
from churnguard.core.config import load_model_config
from churnguard.core.manifest import read_manifest

SHAP_TOP = 10
TENURE_BUCKET = 6
NUMERIC_KEYS = (
    "feature",
    "n",
    "mean_churn",
    "mean_stay",
    "skewness",
    "p_value",
    "cohens_d",
    "d_band",
    "transform_suggestion",
    "signal",
)
CATEGORICAL_KEYS = ("feature", "n", "n_levels", "p_value", "cramers_v", "v_band")
CURVE_KEYS = ("threshold", "precision", "recall", "flagged")


def _pick(row: dict, keys: tuple[str, ...]) -> dict:
    return {k: row.get(k) for k in keys}


class _Run:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.manifests = files.manifests(folder)
        self.missing: list[str] = []

    def path(self, stage: str, name: str) -> Path | None:
        state = files.file_state(self.folder, stage, name, self.manifests.get(stage))
        if state != "ok":
            self.missing.append(files.state_note(stage, name, state))
            return None
        return self.folder / stage / name

    def csv(self, stage: str, name: str) -> list[dict]:
        path = self.path(stage, name)
        return files.read_csv(path) if path else []

    def json(self, stage: str, name: str):
        path = self.path(stage, name)
        return jsonable(files.read_json(path)) if path else None

    def manifest(self, stage: str) -> dict:
        return self.manifests.get(stage, {})


def _training_run(reader: Reader) -> tuple[str, str] | None:
    """(run_dir, source): the production model's training run when its folder holds stage 5, else the newest
    completed training run that does."""
    row = reader.one(
        "SELECT b.run_dir FROM model_versions m JOIN batch_runs b ON b.batch_run_id = m.trained_by_run_id "
        "WHERE m.stage = 'production'"
    )
    if row and (reader.paths.base / row["run_dir"] / "stage5-evaluation_registry" / "manifest.json").is_file():
        return row["run_dir"], "production"
    for row in reader.rows(
        "SELECT run_dir FROM batch_runs WHERE run_type = 'training' AND status = 'completed' "
        "AND run_dir IS NOT NULL ORDER BY completed_at DESC, batch_run_id"
    ):
        if (reader.paths.base / row["run_dir"] / "stage5-evaluation_registry" / "manifest.json").is_file():
            return row["run_dir"], "latest"
    return None


def golden_reproduced(reader: Reader) -> dict | None:
    """The newest completed training run (any request kind) whose stage 5 registered or re-trained the production
    model's version and compared it with a pinned golden file (status not no_golden), from its verified
    golden_check.json. The production model's own training run may predate the golden file."""
    version = reader.scalar("SELECT version FROM model_versions WHERE stage = 'production'")
    if version is None:
        return None
    stage = "stage5-evaluation_registry"
    for row in reader.rows(
        "SELECT run_dir FROM batch_runs WHERE run_type = 'training' AND status = 'completed' "
        "AND run_dir IS NOT NULL ORDER BY completed_at DESC, batch_run_id"
    ):
        folder = reader.paths.base / row["run_dir"]
        found = folder / stage / "manifest.json"
        manifest = read_manifest(found) if found.is_file() else None
        if manifest is None or manifest.get("model_version") != version:
            continue
        path = files.verified(folder, stage, "golden_check.json", manifest)
        check = None if path is None else files.read_json(path)
        if check is None or check.get("status") == "no_golden":
            continue
        passes = [bool(r.get("pass")) for r in check.get("rows", [])]
        return {
            "run_id": files.run_id_of(row["run_dir"]),
            "status": check.get("status"),
            "compared": check.get("compared"),
            "passed": sum(passes),
            "failed": len(passes) - sum(passes),
        }
    return None


def training_body(reader: Reader) -> dict | None:
    found = _training_run(reader)
    if found is None:
        return None
    run_dir, source = found
    run = _Run(reader.paths.base / run_dir)
    s1, s2, s3 = "stage1-data_cleaning", "stage2-eda", "stage3-feature_engineering"
    s4, s5 = "stage4-training", "stage5-evaluation_registry"
    dictionary = run.csv(s3, "feature_dictionary.csv")
    bundle = run.json(s3, "feature_bundle.json") or {}
    names = bundle.get("feature_names", [])
    engineered = {r["feature"] for r in dictionary}
    raw = set(bundle.get("input_columns", []))
    groups = {
        "inputs": len(names),
        "raw": sum(1 for n in names if n in raw and n not in engineered),
        "engineered": sum(1 for n in names if n in engineered),
        "one_hot": sum(1 for n in names if n not in raw and n not in engineered),
        "target_encoded": len(bundle.get("spec", {}).get("target_encoded", [])),
    }
    shap = run.json(s4, "shap_summary.json")
    train_val = run.json(s4, "train_val_metrics.json") or {}
    test = run.json(s5, "test_metrics.json") or {}
    golden = run.json(s5, "golden_check.json") or {}
    version = run.manifest(s5).get("model_version")
    # the manifest records the stage at registration; promotion happens later, so the registry says where it is now
    stage_sql = "SELECT stage::text FROM model_versions WHERE version = %s"
    stage_now = reader.scalar(stage_sql, (version,)) if version else None
    body = {
        "run_id": files.run_id_of(run_dir),
        "source": source,
        "model_version": version,
        "cleaning": {
            "level": run.manifest(s1).get("level"),
            "warnings": run.manifest(s1).get("warnings", []),
            "metrics": run.manifest(s1).get("metrics", {}),
            "report": run.json(s1, "cleaning_report.json"),
            "steps": run.csv(s1, "cleaning_steps.csv"),
            "splits": run.csv(s1, "split_summary.csv"),
        },
        "eda": {
            "metrics": run.manifest(s2).get("metrics", {}),
            "class_balance": run.json(s2, "class_balance.json"),
            "numeric": [_pick(r, NUMERIC_KEYS) for r in run.csv(s2, "numeric_tests.csv")],
            "categorical": [_pick(r, CATEGORICAL_KEYS) for r in run.csv(s2, "categorical_tests.csv")],
            "drop_candidates": run.csv(s2, "drop_candidates.csv"),
            "vif": run.csv(s2, "vif.csv"),
        },
        "features": {
            "metrics": run.manifest(s3).get("metrics", {}),
            "groups": groups,
            "decisions": run.csv(s3, "decisions.csv"),
            "dictionary": dictionary,
            "tests": run.csv(s3, "engineered_feature_tests.csv"),
        },
        "model": {
            "metrics": run.manifest(s4).get("metrics", {}),
            "duration_ms": run.manifest(s4).get("duration_ms"),
            "params": run.json(s4, "params.json"),
            "thresholds": run.json(s4, "thresholds.json"),
            "curve": [_pick(r, CURVE_KEYS) for r in run.csv(s4, "threshold_curve.csv")],
            "train_val": {k: train_val.get(k) for k in ("train_auc", "auc_gap")},
            "shap": None
            if shap is None
            else {
                "method": shap.get("method"),
                "sample": shap.get("sample"),
                "seed": shap.get("seed"),
                "top": sorted(shap["top"], key=lambda r: (-r["mean_abs_shap"], r["feature"]))[:SHAP_TOP],
            },
            "mlflow": run.json(s4, "mlflow_run.json"),
        },
        "registry": {
            "stage_now": stage_now,
            "level": run.manifest(s5).get("level"),
            "warnings": run.manifest(s5).get("warnings", []),
            "metrics": run.manifest(s5).get("metrics", {}),
            "gates": run.json(s5, "gate_results.json"),
            "sets": {
                "val": train_val.get("val"),
                "val_scoreable": train_val.get("val_scoreable"),
                "test": test.get("test"),
                "test_scoreable": test.get("test_scoreable"),
            },
            "costs": run.csv(s5, "cost_report.csv"),
            "golden": {k: golden.get(k) for k in ("status", "golden", "compared")},
            "golden_reproduced": golden_reproduced(reader),
        },
    }
    body["missing"] = run.missing
    return jsonable(body)


def eda_body(reader: Reader) -> dict | None:
    sha = reader.scalar("SELECT data_source_sha256 FROM model_versions WHERE stage = 'production'")
    if not sha:
        sha = reader.scalar("SELECT dataset_sha256 FROM feature_stats ORDER BY computed_at DESC LIMIT 1")
    if not sha:
        return None
    b = TENURE_BUCKET
    segments = reader.rows(
        "SELECT (floor(tenure_months / %s) * %s)::int AS tenure_from, count(*) AS n, "
        "count(*) FILTER (WHERE churned) AS churned FROM training_rows WHERE dataset_sha256 = %s "
        "AND split = 'train' AND tenure_months IS NOT NULL GROUP BY 1 ORDER BY 1",
        (b, b, sha),
    )
    for s in segments:
        s["tenure_to"] = s["tenure_from"] + b - 1
        s["churn_rate"] = s["churned"] / s["n"]
    zero = reader.one(
        "SELECT count(*) AS n, count(*) FILTER (WHERE churned) AS churned FROM training_rows "
        "WHERE dataset_sha256 = %s AND split = 'train' AND tenure_months = 0",
        (sha,),
    )
    unknown = reader.one(
        "SELECT count(*) AS n, count(*) FILTER (WHERE churned) AS churned FROM training_rows "
        "WHERE dataset_sha256 = %s AND split = 'train' AND tenure_months IS NULL",
        (sha,),
    )
    total = reader.one(
        "SELECT count(*) AS n, count(*) FILTER (WHERE churned) AS churned FROM training_rows "
        "WHERE dataset_sha256 = %s AND split = 'train'",
        (sha,),
    )
    rule = load_model_config(reader.paths.model_config).section("stage3-feature_engineering")
    return {
        "dataset_sha256": sha,
        "split": "train",
        "cramers_v_rule": rule["target_encode_min_cramers_v"],
        "tenure_bucket": b,
        "tenure_segments": segments,
        "tenure_unknown": unknown,  # train rows with no tenure: not in any segment
        "tenure0": {**zero, "rate": zero["churned"] / zero["n"] if zero["n"] else None},
        "churn_rate": total["churned"] / total["n"] if total["n"] else None,
    }
