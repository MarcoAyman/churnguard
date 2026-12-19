"""Overview: the README numbers (core.results.collect, the same builder as `make readme`), the newest completed
scoring run as sales received it, and one card per stage from the newest completed Run project's manifests."""

from __future__ import annotations

from churnguard.api import files
from churnguard.api.bodies import common
from churnguard.api.reader import Reader, jsonable
from churnguard.core import results as core_results
from churnguard.core.render import STATE_LABEL


def _tested_columns(folder, manifest) -> int | None:
    counts = []
    for name in ("numeric_tests.csv", "categorical_tests.csv"):
        path = files.verified(folder, "stage2-eda", name, manifest)
        if path is None:
            return None
        counts.append(len(files.read_csv(path)))
    return sum(counts)


def latest_scoring(reader: Reader) -> dict | None:
    row = common.latest_completed(reader, "scoring")
    if row is None:
        return None
    folder = reader.paths.base / row["run_dir"]
    found = files.manifests(folder)
    s6 = found.get("stage6-batch_scoring", {}).get("metrics", {})
    s7 = found.get("stage7-monitoring", {})
    s8 = found.get("stage8-reporting", {}).get("metrics", {})
    alerts_path = files.verified(folder, "stage7-monitoring", "alerts.json", s7)
    return {
        "run_id": files.run_id_of(row["run_dir"]),
        "as_of_date": row["as_of_date"],
        "scored": s6.get("scored"),
        "tiers": {"HIGH": s6.get("high"), "MEDIUM": s6.get("medium"), "LOW": s6.get("low")},
        # stage 8's count: the onboarding list it handed to sales, the number Who to call shows
        "onboarding": s8.get("onboarding"),
        "call_list": s8.get("call_list"),
        "expected_loss_eur": s8.get("expected_loss_eur"),
        "loss_per_customer_eur": common.pipeline_section(reader, "stage8-reporting")["expected_loss_eur"],
        "rows_received": s6.get("rows_received"),
        "rows_quarantined": s6.get("rows_quarantined"),
        "level": s7.get("level"),
        "alerts": [] if alerts_path is None else jsonable(files.read_json(alerts_path)),
    }


def production_model(reader: Reader) -> dict | None:
    """The production model and the run that trained it (the stage cards show the newest Run project, which may be
    another training run)."""
    production = common.production(reader)
    if production is None:
        return None
    batch = production["trained_by_run_id"]
    run_dir = reader.scalar("SELECT run_dir FROM batch_runs WHERE batch_run_id = %s", (batch,)) if batch else None
    return {
        "version": production["version"],
        "trained_by_run_id": None if run_dir is None else files.run_id_of(run_dir),
        "trained_by_batch_run_id": batch,
    }


def _stage_card(manifest: dict) -> dict:
    return {
        "name": manifest["stage"],
        "number": manifest["stage_number"],
        "level": manifest["level"],
        "state": "FAILED" if manifest["status"] == "failed" else STATE_LABEL[manifest["level"]],
        "model_version": manifest.get("model_version"),
        "metrics": jsonable(manifest.get("metrics", {})),
        "warnings": list(manifest.get("warnings", [])),
    }


def overview_body(reader: Reader) -> dict:
    try:
        numbers = jsonable(core_results.collect(reader.conn, reader.paths))
    except RuntimeError:  # no production model: nothing to report yet
        numbers = None
    project = common.latest_project(reader)
    stages = []
    if project is not None:
        for row in (project.training, project.scoring):
            if row is None:
                continue
            folder = reader.paths.base / row["run_dir"]
            for name, manifest in files.manifests(folder).items():
                card = _stage_card(manifest)
                if name == "stage2-eda":
                    card["tested_columns"] = _tested_columns(folder, manifest)
                stages.append(card)
    return {
        "model": production_model(reader),
        "results": numbers,
        "latest_scoring": latest_scoring(reader),
        "project_run_id": None if project is None else project.ids[0],
        "stages": stages,
    }
