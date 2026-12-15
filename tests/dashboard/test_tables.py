import ast

import pandas as pd
from streamlit.testing.v1 import AppTest

from churnguard.core.paths import REPO_ROOT
from dashboard import layout

DASHBOARD = REPO_ROOT / "dashboard"
TABLES = DASHBOARD / "components" / "tables.py"


def test_every_table_goes_through_tables_show():
    """st.dataframe prints a null cell as "None" unless it gets placeholder=MISSING, which tables.show passes."""
    calls = [
        f"{path.relative_to(REPO_ROOT)}:{node.lineno}"
        for path in DASHBOARD.rglob("*.py")
        if path != TABLES
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("dataframe", "data_editor")
    ]
    assert calls == []


def _script():
    import pandas as pd

    from dashboard.components import tables

    frame = pd.DataFrame({"run_type": ["scoring", "labels"], "rows_received": [954, None], "note": ["ok", None]})
    tables.show(frame, hide_index=True)
    tables.show(frame, styled=False)


def test_show_prints_missing_values_as_an_em_dash_and_keeps_numbers_numeric():
    at = AppTest.from_function(_script).run()
    assert not at.exception
    assert len(at.dataframe) == 2
    for table in at.dataframe:
        assert table.proto.placeholder == layout.MISSING
        assert pd.api.types.is_numeric_dtype(table.value["rows_received"])  # stays right-aligned
