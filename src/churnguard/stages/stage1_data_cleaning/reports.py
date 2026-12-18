"""Stage 1 report tables."""

from __future__ import annotations

import pandas as pd

from churnguard.core.contract.customers import scoreable_mask

STEP_COLUMNS = ["step", "column", "rule", "rows_affected", "detail"]
SPLIT_COLUMNS = ["split", "rows", "churned", "churn_rate", "tenure0_rows", "scoreable_rows", "scoreable_churned"]
LEAK_NOTE = (
    "the file stores most customers 2 or 4 times; a random row split puts copies of one customer in train and test"
)


def cleaning_steps_frame(
    *,
    id_removed: int,
    id_col: str,
    alias_records: list[dict],
    clip_records: list[dict],
    rejected: int,
    families_removed: int,
    dedupe: str,
) -> pd.DataFrame:
    """19 rows for the Kaggle file: dedupe_id 1, aliases 1 per alias (4), clip 1 per column (12), reject 1,
    dedupe_families 1. action: 'drop repeated id', 'map CC -> Credit Card', 'clip [1, 3]', 'drop invalid rows',
    'keep first row per family' or 'keep all rows (golden)'."""
    rows = [("dedupe_id", id_col, "drop repeated id", id_removed, "keep the first row of each id")]
    for r in alias_records:
        rows.append(("aliases", r["column"], f"map {r['from']} -> {r['to']}", r["rows"], "same level, other name"))
    for r in clip_records:
        rows.append(("clip", r["column"], f"clip [{r['lo']}, {r['hi']}]", r["rows"], "NaN stays NaN"))
    rows.append(("reject", "", "drop invalid rows", rejected, "null id, null label or label not in [0, 1]"))
    if dedupe == "keep_all":
        rows.append(("dedupe_families", "", "keep all rows (golden)", families_removed, "dedupe: keep_all"))
    else:
        rows.append(
            (
                "dedupe_families",
                "",
                "keep first row per family",
                families_removed,
                "config/model.yaml: stage1-data_cleaning families",
            )
        )
    return pd.DataFrame(rows, columns=STEP_COLUMNS)


def split_summary_frame(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per split in train, val, test order (SPLIT_COLUMNS); scoreable uses
    core.contract.customers.scoreable_mask; tenure0_rows counts tenure_months == 0."""
    rows = []
    for name in ("train", "val", "test"):
        part = parts[name]
        scoreable = scoreable_mask(part)
        rows.append(
            (
                name,
                int(len(part)),
                int(part["churn"].sum()),
                float(part["churn"].mean()),
                int((part["tenure_months"] == 0).sum()),
                int(scoreable.sum()),
                int(part.loc[scoreable, "churn"].sum()),
            )
        )
    return pd.DataFrame(rows, columns=SPLIT_COLUMNS)


def cross_split_pairs(pairs: pd.DataFrame, frame: pd.DataFrame) -> dict:
    """Near pairs whose two rows sit in different splits: {'total', 'train-val', 'train-test', 'val-test',
    'exact'} (exact = how many of the cross-split pairs are exact copies)."""
    split = dict(zip(frame["customer_id"], frame["split"], strict=True))
    order = {"train": 0, "val": 1, "test": 2}
    out = {"total": 0, "train-val": 0, "train-test": 0, "val-test": 0, "exact": 0}
    for r in pairs.itertuples(index=False):
        a, b = sorted((split[r.customer_id_a], split[r.customer_id_b]), key=order.__getitem__)
        if a != b:
            out["total"] += 1
            out[f"{a}-{b}"] += 1
            out["exact"] += int(r.exact)
    return out


def cleaning_report(
    *,
    inspect: dict,
    alias_records: list[dict],
    clip_records: list[dict],
    rejected: int,
    families: dict,
    dedupe: str,
    exact_pairs_all: int,
    exact_pairs_kept: int,
    split_counts: dict[str, int],
    rows_out: int,
) -> dict:
    """JSON report: {'inspect', 'aliases', 'clip', 'rejected', 'families': {'count', 'sizes', 'links_copy',
    'links_near', 'links_any'}, 'dedupe', 'leak': {'copies_removed', 'exact_copies_removed', 'exact_pairs_all',
    'exact_pairs_kept', 'note'}, 'split', 'rows_out'}."""
    return {
        "inspect": inspect,
        "aliases": alias_records,
        "clip": clip_records,
        "rejected": int(rejected),
        "families": {
            "count": int(families["count"]),
            "sizes": {str(k): int(v) for k, v in families["sizes"].items()},
            "links_copy": int(families["links_copy"]),
            "links_near": int(families["links_near"]),
            "links_any": int(families["links_any"]),
        },
        "dedupe": dedupe,
        "leak": {
            "copies_removed": 0,
            "exact_copies_removed": 0,
            "exact_pairs_all": int(exact_pairs_all),
            "exact_pairs_kept": int(exact_pairs_kept),
            "note": LEAK_NOTE,
        },
        "split": {name: int(split_counts.get(name, 0)) for name in ("train", "val", "test")},
        "rows_out": int(rows_out),
    }
