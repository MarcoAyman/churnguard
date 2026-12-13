"""Alert rules A3 to A7 (RESTRUCTURE_PLAN.md 6.6; A1 and A2 come from the runner and stage 6; A8 and dedupe are
cut). An alert is written as a `step` event (step 'alert', level warn or critical) and into alerts.json."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import pandas as pd

LEVEL = {"warning": "warn", "critical": "critical"}


@dataclass(frozen=True)
class Alert:
    rule: str
    level: str  # warn | critical (event_level)
    subject: str
    value: float | None
    threshold: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _alert(rule: str, status: str, subject: str, value: float | None, threshold: str, text: str) -> Alert:
    level = LEVEL[status]
    return Alert(rule, level, subject, None if value is None else float(value), threshold, f"{rule} {level}: {text}")


def drift_alerts(data: pd.DataFrame, schema: Sequence[Mapping], prediction: Mapping, cfg: Mapping) -> list[Alert]:
    out: list[Alert] = []
    for row in schema:
        if row["metric"] == "quarantine_rate" and row["status"] in LEVEL:
            out.append(
                _alert(
                    "A3",
                    row["status"],
                    "file",
                    row["value"],
                    str(cfg["quarantine_rate"]),
                    f"quarantine rate {row['value']:.1%}",
                )
            )
    critical = cfg["psi"]["critical"]
    for row in data.itertuples(index=False):
        if row.status == "critical":
            out.append(
                _alert(
                    "A4",
                    "critical",
                    row.feature,
                    row.psi,
                    f"> {critical:g}",
                    f"{row.feature} PSI {row.psi:.3f} > {critical:g}",
                )
            )
    warned = data[data["status"] == "warning"]
    minimum = cfg["a4_min_warning_features"]
    if len(warned) >= minimum:
        out.append(
            _alert(
                "A4",
                "warning",
                f"{len(warned)} features",
                float(len(warned)),
                f">= {minimum} features in warning",
                f"{len(warned)} features in the PSI warning band: {', '.join(warned['feature'])}",
            )
        )
    for row in schema:
        if row["metric"] == "unseen_share" and row["status"] in LEVEL:
            out.append(
                _alert(
                    "A5",
                    row["status"],
                    row["subject"],
                    row["value"],
                    str(cfg["unseen_share"]),
                    f"unseen categories in {row['subject']}: {row['value']:.1%} of rows",
                )
            )
    score = prediction["score_psi"]
    if score["status"] == "critical":
        out.append(
            _alert(
                "A6",
                "critical",
                "score",
                score["psi"],
                f"> {critical:g}",
                f"score PSI {score['psi']:.3f} > {critical:g}",
            )
        )
    flagged = prediction["flagged_share"]
    if flagged["status"] in LEVEL:
        out.append(
            _alert(
                "A6",
                flagged["status"],
                "flagged_share",
                flagged["value"],
                str(cfg["flagged_share_ratio"]),
                f"flagged share {flagged['value']:.1%} is {flagged['ratio']:.2f}x its reference",
            )
        )
    return out


def performance_alerts(rows: Sequence[Mapping]) -> list[Alert]:
    out = []
    for row in rows:
        if row["metric"] in ("recall", "precision") and row["status"] in LEVEL:
            out.append(
                _alert(
                    "A7",
                    row["status"],
                    row["cohort"],
                    row["value"],
                    f"test_scoreable {row['reference_value']}",
                    f"cohort {row['cohort']} {row['metric']} {row['value']:.3f} vs test_scoreable "
                    f"{row['reference_value']:.3f}: retrain suggested",
                )
            )
    return out
