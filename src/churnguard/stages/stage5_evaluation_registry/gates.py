"""Promotion gates on VALIDATION metrics (port of AGENTIC/training/policy.py:103-147).

The train-val AUC gap moved out of the gates: it is a WARN, not a gate (decided 2026-12-13).
"""

from __future__ import annotations

from collections.abc import Mapping

GATE_KEYS = ("auc_roc", "recall", "precision")


def evaluate_gates(val: Mapping, *, train_auc: float, gates: Mapping, warn_checks: Mapping) -> dict:
    """{'passed': bool, 'gates': [{'name', 'value', 'limit', 'passed'}] for auc_roc, recall, precision (>=),
    'warnings': [{'name': 'train_val_auc_gap', 'value', 'limit', 'message'}] when gap >= limit}."""
    results = []
    for key in GATE_KEYS:
        limit = float(gates[f"{key}_gte"])
        value = float(val[key])
        results.append({"name": key, "value": value, "limit": limit, "passed": bool(value >= limit)})
    warnings = []
    gap = abs(float(train_auc) - float(val["auc_roc"]))
    limit = warn_checks["train_val_auc_gap_lt"]
    if gap >= limit:
        warnings.append(
            {
                "name": "train_val_auc_gap",
                "value": gap,
                "limit": limit,
                "message": f"train-val AUC gap {gap:.3f} >= {limit} (a WARN, not a gate)",
            }
        )
    return {"passed": all(g["passed"] for g in results), "gates": results, "warnings": warnings}
