"""One recorded decision per raw input and per engineered feature, with the stage 2 evidence behind it."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.stages.stage3_feature_engineering.dictionary import ENGINEERED_SOURCES
from churnguard.stages.stage3_feature_engineering.engineer import ENGINEERED_FEATURES

COLUMNS = ["feature", "kind", "decision", "rule", "evidence", "reason", "drop_candidate"]
DROP_KEPT = "drop candidate kept: trees ignore weak features and v1 kept it"


def decide(categorical: pd.DataFrame, numeric: pd.DataFrame, drops: pd.DataFrame, section: Mapping) -> pd.DataFrame:
    """One row per INPUT_COLUMNS feature, then per ENGINEERED_FEATURES feature.

    Columns (design 5.3): feature, kind, decision, rule, evidence, reason, drop_candidate (stage 2 flagged it).
    decision: target_encode (section['target_encoded'] keys), one_hot, passthrough, scale (numeric),
    keep_engineered; rule: the rule behind it ("Cramer's V >= 0.15" with the configured bound, ...).
    A target-encoded feature with V below target_encode_min_cramers_v gets a reason starting
    'WARN: V 0.100 below 0.15; kept for v1 parity'; a drop candidate gets DROP_KEPT. evidence: 'V 0.284, p 2.5e-27'
    or 'd -1.01, p 1e-05' or the engineered feature's source columns."""
    cat = categorical.set_index("feature")
    num = numeric.set_index("feature")
    drop_set = set(drops["feature"])
    min_v = float(section["target_encode_min_cramers_v"])
    rows = []
    for f in INPUT_COLUMNS:
        if f in num.index:
            kind = "numeric"
            evidence = f"d {num.loc[f, 'cohens_d']:.2f}, p {num.loc[f, 'p_value']:.2g}"
        else:
            kind = "categorical"
            evidence = f"V {cat.loc[f, 'cramers_v']:.3f}, p {cat.loc[f, 'p_value']:.2g}" if f in cat.index else ""
        if f in section["target_encoded"]:
            decision, rule = "target_encode", f"Cramer's V >= {min_v:g}"
            reason = f"target encoded as {section['target_encoded'][f]} (train churn rate per level)"
            v = float(cat.loc[f, "cramers_v"]) if f in cat.index else 0.0
            if v < min_v:
                reason = f"WARN: V {v:.3f} below {min_v:g}; kept for v1 parity"
        elif f in section["one_hot"]:
            decision, reason = "one_hot", "one-hot encoded (nominal, few levels)"
            rule = f"Cramer's V < {min_v:g}"
        elif f in section["passthrough"]:
            decision, reason = "passthrough", "ordered tier kept as a number (scaled with the numeric block)"
            rule = "ordinal tier (config passthrough)"
        elif f in section["numeric"]:
            decision, reason = "scale", "standard scaled with the train mean and std"
            rule = "numeric input (config numeric)"
        else:
            raise ValueError(f"{f} has no encoding in the stage 3 config")
        if f in drop_set:
            reason = f"{reason}; {DROP_KEPT}"
        rows.append(
            {
                "feature": f,
                "kind": kind,
                "decision": decision,
                "rule": rule,
                "evidence": evidence,
                "reason": reason,
                "drop_candidate": f in drop_set,
            }
        )
    for f in ENGINEERED_FEATURES:
        rows.append(
            {
                "feature": f,
                "kind": "engineered",
                "decision": "keep_engineered",
                "rule": "engineered feature (v1 parity)",
                "evidence": "from " + ", ".join(ENGINEERED_SOURCES[f]),
                "reason": "v1 engineered feature, kept for parity",
                "drop_candidate": False,
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)
