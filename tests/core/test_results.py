import json
import re

import pytest

from churnguard.core.paths import REPO_ROOT
from churnguard.core.results import BEGIN, END, STEADY_NOTE, collect, render, replace_block

LATEST = REPO_ROOT / "docs" / "results" / "latest.json"


def test_replace_block_is_idempotent():
    text = f"intro\n{BEGIN}\nold\n{END}\noutro\n"
    once = replace_block(text, "new")
    assert once == f"intro\n{BEGIN}\nnew\n{END}\noutro\n" and replace_block(once, "new") == once


def test_replace_block_refuses_a_readme_without_markers():
    with pytest.raises(ValueError, match="markers"):
        replace_block("no markers here\n", "new")


def test_readme_block_equals_the_committed_results():
    results = json.loads(LATEST.read_text())
    readme = (REPO_ROOT / "README.md").read_text()
    block = readme.split(BEGIN, 1)[1].split(END, 1)[0].strip("\n")
    assert block == render(results), "run make readme after a new run"


def test_render_lists_the_scoring_runs_with_the_steady_note():
    results = json.loads(LATEST.read_text())
    results["scoring_runs"] = [
        {
            "as_of_date": "2027-01-19",
            "customers_scored": 800,
            "share_high": 0.11,
            "max_psi": 0.04,
            "max_psi_feature": "tenure_months",
            "alerts_raised": 0,
        }
    ]
    text = render(results)
    assert "| Scoring runs (v_churn_trend) | Scored | Share HIGH | Max PSI (feature) | Alerts |" in text
    assert "| 2027-01-19 | 800 | 0.1100 | 0.0400 (tenure_months) | 0 |" in text
    assert STEADY_NOTE in text and not re.search(r"\b\d+\b", STEADY_NOTE)  # A4 is a rule name, not a number
    assert "closed cohort" in STEADY_NOTE


def test_render_names_the_model_that_scored_the_last_cohort():
    results = json.loads(LATEST.read_text())
    assert results["last_cohort"]["model_version"]
    results["last_cohort"] = {**results["last_cohort"], "model_version": "v9.9.9"}
    assert "| Scored by | v9.9.9 |" in render(results)


def test_render_states_the_split_once():
    assert render(json.loads(LATEST.read_text())).count("train / val / test") == 1


def test_readme_states_the_duplicates_and_the_v1_golden_honestly():
    """The honesty note names the raw rows and the unique customers; both must equal the generated numbers."""
    dataset = json.loads(LATEST.read_text())["dataset"]
    readme = (REPO_ROOT / "README.md").read_text()
    notes = readme.split("## Honesty notes", 1)[1]
    assert f"{dataset['raw_rows']:,}" in notes and f"{dataset['customers']:,}" in notes
    assert "duplicated copies" in notes and "reproducibility only" in notes


@pytest.mark.db
@pytest.mark.data
def test_collect_reads_runs_not_literals(project_runs, settings, test_db):
    from churnguard.core.db import connect

    with connect(settings, "read", test_db) as conn:
        results = collect(conn, project_runs.paths)
        scored = conn.execute(
            "SELECT customers_scored FROM batch_runs WHERE run_type = 'scoring' AND status = 'completed' "
            "ORDER BY completed_at DESC LIMIT 1"
        ).fetchone()[0]
        recall = conn.execute(
            "SELECT metrics->'test_scoreable'->>'recall' FROM model_versions WHERE stage = 'production'"
        ).fetchone()[0]
        cohort_status = (
            None
            if results["last_cohort"] is None
            else conn.execute(
                "SELECT status::text FROM batch_runs WHERE run_dir = %s", (results["last_cohort"]["run_dir"],)
            ).fetchone()[0]
        )
        cohort_models = (
            None
            if results["last_cohort"] is None
            else [
                r[0]
                for r in conn.execute(
                    "SELECT m.version FROM v_cohort_performance v JOIN model_versions m "
                    "ON m.model_version_id = v.model_version_id WHERE v.run_dir = %s",
                    (results["last_cohort"]["run_dir"],),
                )
            ]
        )
        trend = [r[0] for r in conn.execute("SELECT as_of_date::text FROM v_churn_trend ORDER BY completed_at")]
        customers = conn.execute(
            "SELECT count(*) FROM training_rows WHERE dataset_sha256 = "
            "(SELECT data_source_sha256 FROM model_versions WHERE stage = 'production')"
        ).fetchone()[0]
    assert results["last_scoring"]["customers_scored"] == scored
    assert [r["as_of_date"] for r in results["scoring_runs"]] == trend
    assert results["model"]["test_scoreable"]["recall"] == float(recall)
    assert results["dataset"]["customers"] == customers
    assert results["dataset"]["raw_rows"] > results["dataset"]["customers"]
    assert cohort_status in (None, "completed")
    if results["last_cohort"] is not None:
        assert results["last_cohort"]["model_version"] in cohort_models
    assert render(results).count("|") > 0


def test_render_shows_full_validation_the_test_bounds_and_the_tenure0_churners():
    results = json.loads(LATEST.read_text())
    results["model"]["val"] = {"auc_roc": 0.91, "recall": 0.81, "precision": 0.6}
    results["model"]["test_bounds"] = {
        "recall": {"value": 0.69, "bound": 0.8, "met": False},
        "precision": {"value": 0.61, "bound": 0.6, "met": True},
    }
    results["dataset"].update(tenure0_churners=137, churners=238)
    text = render(results)
    assert "| val AUC / recall / precision | 0.9100 / 0.8100 / 0.6000 |" in text
    assert "| Test vs the bounds met on val | recall 0.6900 vs 0.80: missed; precision 0.6100 vs 0.60: met |" in text
    assert "| Tenure-0 churners (onboarding, never scored) | 137 of 238 |" in text
