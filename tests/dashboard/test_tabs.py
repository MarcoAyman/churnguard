import pytest
from streamlit.testing.v1 import AppTest

from churnguard.core.db import connect
from churnguard.core.paths import REPO_ROOT

pytestmark = [pytest.mark.db, pytest.mark.data]
PAGE = str(REPO_ROOT / "dashboard" / "views" / "overview.py")  # AppTest resolves relative paths per caller


@pytest.fixture
def at(page_env):
    return AppTest.from_file(PAGE, default_timeout=60).run()


def test_page_renders_four_tabs_without_errors(at):
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Sales and marketing", "ML engineer", "EDA and features", "Database"]


def test_every_table_prints_missing_values_as_an_em_dash(at):
    from dashboard import layout

    assert at.dataframe
    assert [t.proto.placeholder for t in at.dataframe] == [layout.MISSING] * len(at.dataframe)


def test_sales_numbers_equal_the_views(at, settings, test_db):
    kpi = {m.label: m.value for m in at.metric}
    with connect(settings, "read", test_db) as conn:
        tiers = dict(
            conn.execute(
                "SELECT risk_tier::text, count(*) FROM v_customer_latest_risk WHERE risk_tier IS NOT NULL GROUP BY 1"
            ).fetchall()
        )
        scored = conn.execute("SELECT count(*) FROM v_customer_latest_risk WHERE prediction_id IS NOT NULL").fetchone()[
            0
        ]
        top = conn.execute("SELECT customer_id FROM v_top_at_risk ORDER BY rank").fetchall()
    assert scored > 0
    assert kpi["Customers scored"] == f"{scored:,}"
    for tier in ("HIGH", "MEDIUM", "LOW", "ONBOARDING"):
        assert kpi[tier] == f"{tiers.get(tier, 0):,}"
    table = next(d.value for d in at.dataframe if "rule_id" in d.value.columns)
    assert table["customer_id"].tolist() == [r[0] for r in top]


def test_ml_tab_shows_the_production_model_from_the_registry(at, settings, test_db):
    with connect(settings, "read", test_db) as conn:
        version, threshold = conn.execute(
            "SELECT version, decision_threshold FROM model_versions WHERE stage = 'production'"
        ).fetchone()
    kpi = {m.label: m.value for m in at.metric}
    assert kpi["Production model"] == version and kpi["Threshold"] == f"{threshold:.4f}"


def test_ml_tab_drift_status_bands_steady_note_and_completed_cohorts(at, settings, test_db):
    from churnguard.core.config import load_pipeline_config

    psi = load_pipeline_config().section("stage7-monitoring")["psi"]
    captions = [c.value for c in at.caption]
    assert any(f"{psi['warning']:g}" in c and f"{psi['critical']:g}" in c and "pipeline.yaml" in c for c in captions)
    note = next(c for c in captions if "closed cohort" in c)
    assert not any(ch.isdigit() for ch in note)
    drift = next(d.value for d in at.dataframe if "status" in d.value.columns and "subject" in d.value.index.names)
    assert len(drift) > 0
    with connect(settings, "read", test_db) as conn:
        completed = {
            r[0]
            for r in conn.execute(
                "SELECT v.run_dir FROM v_cohort_performance v JOIN batch_runs b "
                "ON b.batch_run_id = v.cohort_batch_run_id WHERE b.status = 'completed'"
            )
        }
    perf = [d.value for d in at.dataframe if "n_labelled" in d.value.columns]
    assert (set(perf[0]["run_dir"]) if perf else set()) == completed
    assert any("gate" in e.label.lower() for e in at.expander)


def test_eda_tab_reads_feature_stats(at, settings, test_db):
    with connect(settings, "read", test_db) as conn:
        n = conn.execute(
            "SELECT count(*) FROM feature_stats WHERE dataset_sha256 = "
            "(SELECT dataset_sha256 FROM feature_stats ORDER BY computed_at DESC LIMIT 1)"
        ).fetchone()[0]
    table = next(d.value for d in at.dataframe if "effect_size" in d.value.columns)
    assert len(table) == n > 0


def test_database_tab_lists_ten_tables_and_six_views(at):
    picker = at.selectbox(key="db_object")
    assert len(picker.options) == 16 and "predictions" in picker.options and "v_top_at_risk" in picker.options
    picker.set_value("batch_runs").run()
    assert not at.exception


def test_status_strip_counts_from_batch_runs(at, settings, test_db):
    with connect(settings, "read", test_db) as conn:
        completed = conn.execute("SELECT count(*) FROM batch_runs WHERE status = 'completed'").fetchone()[0]
    assert any(f"{completed:,} completed runs" in c.value for c in at.caption)


def test_database_tab_run_filter_counts_that_run_only(at, settings, test_db):
    with connect(settings, "read", test_db) as conn:
        run, n = conn.execute(
            "SELECT batch_run_id::text, count(*) FROM predictions GROUP BY 1 ORDER BY 2 DESC LIMIT 1"
        ).fetchone()
    at.selectbox(key="db_object").set_value("predictions").run()
    at.selectbox(key="db_run").set_value(run).run()
    assert not at.exception
    assert any(c.value.startswith(f"{n:,} rows;") for c in at.caption)
