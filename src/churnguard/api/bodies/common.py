"""Lookups several bodies share."""

from __future__ import annotations

from dataclasses import dataclass

from churnguard.api import files
from churnguard.api.reader import Reader
from churnguard.core.config import load_pipeline_config

RUN_COLUMNS = (
    "batch_run_id::text AS batch_run_id, run_dir, run_type::text AS run_type, status::text AS status, "
    "started_at, completed_at, failed_stage, failed_step, error_message, as_of_date, code_version, "
    "rows_received, rows_quarantined, customers_scored, onboarding_count, cooldown_skipped, outcomes_loaded, "
    "high_count, medium_count, low_count, alerts_raised, duration_seconds, model_version_id"
)
PRODUCTION_SQL = (
    "SELECT model_version_id, version, stage::text AS stage, trained_at, registered_at, promoted_at, "
    "decision_threshold, threshold_method, medium_floor, metrics, gate_results, gates_passed, cost_fn_eur, "
    "cost_fp_eur, train_rows, val_rows, test_rows, mlflow_run_id, artifact_dir, model_sha256, params, "
    "data_source_sha256, trained_by_run_id::text AS trained_by_run_id FROM model_versions WHERE stage = 'production'"
)


def run_row(reader: Reader, run_id: str) -> dict | None:
    return reader.one(f"SELECT {RUN_COLUMNS} FROM batch_runs WHERE run_dir = %s", (f"runs/{run_id}/",))


def latest_completed(reader: Reader, run_type: str) -> dict | None:
    return reader.one(
        f"SELECT {RUN_COLUMNS} FROM batch_runs WHERE run_type = %s::run_type AND status = 'completed' "
        "AND run_dir IS NOT NULL ORDER BY completed_at DESC, batch_run_id LIMIT 1",
        (run_type,),
    )


def production(reader: Reader) -> dict | None:
    return reader.one(PRODUCTION_SQL)


@dataclass(frozen=True)
class Project:
    """A completed Run project: its training run row, the linked scoring and labels rows, and project.json."""

    training: dict
    scoring: dict | None
    labels: dict | None
    project: dict

    @property
    def rows(self) -> list[dict]:
        return [r for r in (self.training, self.scoring, self.labels) if r is not None]

    @property
    def ids(self) -> list[str]:
        return [files.run_id_of(r["run_dir"]) for r in self.rows]


def latest_project(reader: Reader) -> Project | None:
    """The newest completed training run whose project.json says the Run project completed."""
    rows = reader.rows(
        f"SELECT {RUN_COLUMNS} FROM batch_runs WHERE run_type = 'training' AND status = 'completed' "
        "AND run_dir IS NOT NULL ORDER BY started_at DESC, batch_run_id"
    )
    for row in rows:
        project = files.json_or_none(reader.paths.base / row["run_dir"] / "project.json")
        if project is None or project.get("status") != "completed":
            continue
        linked = {k: run_row(reader, project[k]) if project.get(k) else None for k in ("scoring", "labels")}
        return Project(row, linked["scoring"], linked["labels"], project)
    return None


def pipeline_section(reader: Reader, name: str) -> dict:
    return load_pipeline_config(reader.paths.pipeline_config).section(name)
