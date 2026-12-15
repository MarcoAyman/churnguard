import ast

from churnguard.core.paths import REPO_ROOT

DASHBOARD = REPO_ROOT / "dashboard"
ENTRY = DASHBOARD / "app.py"
VIEWS = DASHBOARD / "views"


def _navigation_paths() -> list[str]:
    """The first argument of every st.Page(...) in the entry script."""
    calls = [n for n in ast.walk(ast.parse(ENTRY.read_text(encoding="utf-8"))) if isinstance(n, ast.Call)]
    pages = [c for c in calls if isinstance(c.func, ast.Attribute) and c.func.attr == "Page"]
    return [c.args[0].value for c in pages]


def test_no_pages_folder_sits_next_to_the_entry_script():
    """Streamlit treats a pages/ folder next to the entry script as legacy multipage pages, even when app.py uses
    st.navigation: a direct URL such as /pipeline_run then shows a legacy sidebar and runs the page file without
    app.py, so the dashboard package is not importable (ModuleNotFoundError)."""
    assert not (ENTRY.parent / "pages").exists()


def test_navigation_points_at_the_view_files():
    paths = _navigation_paths()
    assert paths, "app.py declares no st.Page"
    assert all((ENTRY.parent / p).resolve().parent == VIEWS for p in paths), paths
    assert all((ENTRY.parent / p).is_file() for p in paths), paths


def test_no_view_shadows_the_dashboard_package():
    """Streamlit puts a page's folder first on sys.path when the page runs as the main script (AppTest), so a
    view named dashboard.py would be imported instead of the dashboard package."""
    assert sorted(p.stem for p in VIEWS.glob("*.py") if p.stem == "dashboard") == []
