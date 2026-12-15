import uuid

import pandas as pd

from dashboard.tabs.database import displayable


def test_uuid_columns_are_shown_as_text_not_left_to_arrow():
    """Arrow cannot type uuid.UUID objects, so Streamlit would log a conversion error for every uuid column."""
    run = uuid.uuid4()
    rows = pd.DataFrame({"batch_run_id": [run, None], "rows_received": [3, 4]})
    columns = pd.DataFrame({"column_name": ["batch_run_id", "rows_received"], "data_type": ["uuid", "integer"]})
    shown = displayable(rows, columns)
    assert shown["batch_run_id"].tolist() == [str(run), None]
    assert shown["rows_received"].tolist() == [3, 4]
