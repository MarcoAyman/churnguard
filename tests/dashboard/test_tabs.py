import pytest
from streamlit.testing.v1 import AppTest

from churnguard.core.db import connect
from churnguard.core.paths import REPO_ROOT

pytestmark = [pytest.mark.db, pytest.mark.data]
PAGE = str(REPO_ROOT / "dashboard" / "pages" / "overview.py")  # AppTest resolves relative paths per caller


@pytest.fixture
def at(page_env):
    return AppTest.from_file(PAGE, default_timeout=60).run()


def test_page_renders_four_tabs_without_errors(at):
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Sales and marketing", "ML engineer", "EDA and features", "Database"]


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
