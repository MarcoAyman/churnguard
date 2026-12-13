"""run_report.md: the blocks of the stages before stage 8 rendered from their manifests (core/render.py), the
alerts, and the labels note. The same text the terminal prints, so the report never disagrees with the run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from churnguard.core.render import summary_lines

FENCE = "`" * 3  # a markdown code fence around each stage block


def _cell(value: object) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value).replace("|", "/")


def markdown_table(frame: pd.DataFrame) -> str:
    """A plain markdown table (no tabulate dependency)."""
    lines = [
        "| " + " | ".join(str(c) for c in frame.columns) + " |",
        "| " + " | ".join("---" for _ in frame.columns) + " |",
    ]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def render_run_report(
    run_id: str,
    manifests: Mapping[str, Mapping],
    *,
    alerts: Sequence[Mapping],
    waiting_note: str | None,
    cohorts: pd.DataFrame | None,
) -> str:
    lines = [f"# Run {run_id}", ""]
    for name, manifest in manifests.items():
        lines += [f"## {name}", "", FENCE, *summary_lines(dict(manifest)), FENCE, ""]
    lines.append("Alerts: none" if not alerts else "Alerts:")
    lines += [f"- {a['message']}" for a in alerts]
    lines.append("")
    if cohorts is not None and len(cohorts):
        lines += ["## Cohort performance", "", markdown_table(cohorts), ""]
    if waiting_note:
        lines += [waiting_note, ""]
    return "\n".join(lines)
