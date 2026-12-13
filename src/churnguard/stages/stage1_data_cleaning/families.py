"""Duplicate families (STAGE_PIPELINE_PLAN.md 9.2): the file stores most customers 2 or 4 times.

Rule, on the canonical frame sorted by customer_id (position i):
  1. copy link: row i and row i + copy_offset (2,815) are the same customer.
  2. near link: rows i and i + near_offset (1,470) in the same half, all 9 categoricals equal, at least
     min_shared_numeric (6) numerics non-null in both and at least min_equal_share (80%) of those equal.
Union-find joins the links. One row per family is kept: the first (lowest customer_id).
Port of number_audit_scripts/lib/common.py:120-152.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FamilyResult:
    family_id: np.ndarray  # per row: customer_id of the family's first row
    kept_mask: np.ndarray  # True on the first row of each family
    links_copy: int
    links_near: int
    sizes: dict[int, int]  # family size -> number of families
    removed: pd.DataFrame  # duplicate_families.csv


def find_families(frame: pd.DataFrame, cfg: Mapping) -> FamilyResult:
    if not frame["customer_id"].is_monotonic_increasing:
        raise ValueError("find_families needs the frame sorted by customer_id")
    frame = frame.reset_index(drop=True)
    n, k, j_off = len(frame), int(cfg["copy_offset"]), int(cfg["near_offset"])
    codes = pd.factorize(frame[list(cfg["categorical"])].astype(str).agg("|".join, axis=1))[0]
    num = frame[list(cfg["numeric"])].to_numpy(dtype=float)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    links_copy = 0
    for i in range(min(k, n - k)):
        parent[find(i + k)] = find(i)
        links_copy += 1
    links_near = 0
    for i in range(n - j_off):
        j = i + j_off
        if (i < k) != (j < k) or codes[i] != codes[j]:
            continue
        a, b = num[i], num[j]
        both = ~np.isnan(a) & ~np.isnan(b)
        if both.sum() >= cfg["min_shared_numeric"] and (a[both] == b[both]).mean() >= cfg["min_equal_share"]:
            parent[find(j)] = find(i)
            links_near += 1
    roots = np.array([find(i) for i in range(n)])
    first_pos = pd.Series(np.arange(n)).groupby(roots).transform("min").to_numpy()
    ids = frame["customer_id"].to_numpy()
    family_id = ids[first_pos]
    kept_mask = first_pos == np.arange(n)
    size_of = Counter(family_id.tolist())
    sizes = dict(sorted(Counter(size_of.values()).items()))
    values = frame.drop(columns=["customer_id"])
    removed_pos = np.flatnonzero(~kept_mask)
    removed = pd.DataFrame(
        {
            "family_id": family_id[removed_pos],
            "customer_id": ids[removed_pos],
            "kept_customer_id": family_id[removed_pos],
            "link": [f"+{k}" if p >= k else str(j_off) for p in removed_pos],
            "family_size": [size_of[f] for f in family_id[removed_pos]],
            "exact": [bool(values.iloc[[p, first_pos[p]]].duplicated().iloc[1]) for p in removed_pos],
        }
    )
    return FamilyResult(family_id, kept_mask, links_copy, links_near, sizes, removed)


def near_pairs(frame: pd.DataFrame, cfg: Mapping) -> pd.DataFrame:
    """Every pair of rows, at any distance, that passes the near-link rule: all cfg categoricals equal, at least
    min_shared_numeric numerics non-null in both and at least min_equal_share of those equal. Used on the kept
    rows to report the leak that the fixed-offset family rule cannot see. Columns customer_id_a < customer_id_b
    (sorted), exact (equal on every column except customer_id, NaN equals NaN)."""
    frame = frame.reset_index(drop=True)
    codes = pd.factorize(frame[list(cfg["categorical"])].astype(str).agg("|".join, axis=1))[0]
    num = frame[list(cfg["numeric"])].to_numpy(dtype=float)
    ids = frame["customer_id"].to_numpy()
    values = frame.drop(columns=["customer_id"])
    rows = []
    for group in pd.Series(np.arange(len(frame))).groupby(codes).apply(list):
        if len(group) < 2:
            continue
        g = np.asarray(group)
        a, b = num[g][:, None, :], num[g][None, :, :]
        both = ~np.isnan(a) & ~np.isnan(b)
        shared = both.sum(axis=2)
        equal = ((a == b) & both).sum(axis=2)
        share = np.divide(equal, shared, out=np.zeros(shared.shape), where=shared > 0)  # same test as find_families
        ok = (shared >= cfg["min_shared_numeric"]) & (share >= cfg["min_equal_share"])
        for i, j in zip(*np.nonzero(np.triu(ok, k=1)), strict=True):
            p, q = int(g[i]), int(g[j])
            exact = bool(values.iloc[[p, q]].duplicated().iloc[1])
            rows.append((min(ids[p], ids[q]), max(ids[p], ids[q]), exact))
    pairs = pd.DataFrame(sorted(rows), columns=["customer_id_a", "customer_id_b", "exact"])
    return pairs.astype({"exact": bool})
