"""Last training panel: the production model's row in model_versions plus its registry files."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from dashboard import layout, logic, queries
from dashboard.components import tables

MODEL_SQL = (
    "SELECT version, stage::text, trained_at, decision_threshold, threshold_method, medium_floor, metrics, "
    "gate_results, gates_passed, cost_fn_eur, cost_fp_eur, train_rows, val_rows, test_rows, mlflow_run_id, "
    "artifact_dir, model_sha256 FROM model_versions WHERE stage = 'production'"
)


def shap_chart(top: pd.DataFrame) -> alt.Chart:
    """Horizontal bars of mean |SHAP|, strongest on top, every feature labelled: labelOverlap off (Vega-Lite would
    hide every other label it thinks collides) and SHAP_ROW_HEIGHT pixels per bar so the labels have room."""
    return (
        alt.Chart(top)
        .mark_bar()
        .encode(
            x=alt.X("mean_abs_shap:Q", title="mean |SHAP|"),
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=0, labelOverlap=False)),
        )
        .properties(height=len(top) * layout.SHAP_ROW_HEIGHT)
    )


def render(db) -> None:
    model = db.one(MODEL_SQL)
    if model is None:
        st.info("No production model. Promote one: make promote VERSION=<version>.")
        return
    scoreable = model["metrics"].get("test_scoreable", {})
    version_col, threshold_col, recall_col, precision_col = st.columns(layout.MODEL_CARDS)
    version_col.metric("Production model", model["version"])
    threshold_col.metric("Threshold", f"{model['decision_threshold']:.4f}")
    recall_col.metric("Test scoreable recall", f"{scoreable['recall']:.3f}" if "recall" in scoreable else "n/a")
    precision_col.metric(
        "Test scoreable precision", f"{scoreable['precision']:.3f}" if "precision" in scoreable else "n/a"
    )
    st.caption(
        f"{model['threshold_method']}; medium floor {model['medium_floor']:.4f}; rows "
        f"{int(model['train_rows']):,} / {int(model['val_rows']):,} / {int(model['test_rows']):,}; cost "
        f"{float(model['cost_fn_eur']):g} / {float(model['cost_fp_eur']):g} EUR; "
        f"trained {logic.fmt_ts(model['trained_at'])}"
    )
    blocks = {k: v for k, v in model["metrics"].items() if isinstance(v, dict)}
    metrics_table = pd.DataFrame(blocks).T.drop(columns=["set"], errors="ignore").apply(pd.to_numeric, errors="coerce")
    tables.show(metrics_table, width="stretch")
    with st.expander("Promotion gate results (model_versions.gate_results)"):
        st.json(model["gate_results"])
    shap = queries.paths().base / model["artifact_dir"] / "shap_summary.json"
    if shap.exists():
        top = logic.shap_top(queries.read_json(shap)["top"], layout.SHAP_TOP)
        st.altair_chart(shap_chart(top), width="stretch")
        st.caption(f"Top features by mean |SHAP| ({model['artifact_dir']}shap_summary.json).")
    else:
        st.caption(f"No shap_summary.json under {model['artifact_dir']}.")
    if model["mlflow_run_id"]:
        st.markdown(f"MLflow run `{model['mlflow_run_id']}`")
