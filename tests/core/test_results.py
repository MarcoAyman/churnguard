import json

import pytest

from churnguard.core.paths import REPO_ROOT
from churnguard.core.results import BEGIN, END, collect, render, replace_block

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
        customers = conn.execute(
            "SELECT count(*) FROM training_rows WHERE dataset_sha256 = "
            "(SELECT data_source_sha256 FROM model_versions WHERE stage = 'production')"
        ).fetchone()[0]
    assert results["last_scoring"]["customers_scored"] == scored
    assert results["model"]["test_scoreable"]["recall"] == float(recall)
    assert results["dataset"]["customers"] == customers
    assert results["dataset"]["raw_rows"] > results["dataset"]["customers"]
    assert cohort_status in (None, "completed")
    assert render(results).count("|") > 0
