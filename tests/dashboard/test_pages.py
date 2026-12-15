from churnguard.core.paths import REPO_ROOT

PAGES = REPO_ROOT / "dashboard" / "pages"


def test_no_page_shadows_the_dashboard_package():
    """Streamlit puts a page's folder first on sys.path when the page runs as the main script (AppTest), so a
    page named dashboard.py would be imported instead of the dashboard package."""
    assert sorted(p.stem for p in PAGES.glob("*.py") if p.stem == "dashboard") == []
