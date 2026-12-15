"""Marco's rule: the dashboard shows only real outputs. Outside dashboard/layout.py no numeric literal other than
0 and 1, no digits inside string literals (SQL limits and formats go through layout.py or query parameters), and
no name or string that smells of invented data. Docstrings and f-string format specs are skipped."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ALLOWED_NUMBERS = {0, 1}
DIGITS = re.compile(r"\b\d+\b")
INVENTED = re.compile(r"(?i)(^|[^a-z])(mock|fake|faker|demo|dummy|lorem|random|placeholder)([^a-z]|$)")


def _docstrings(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                ids.add(id(first.value))
    return ids


def _format_specs(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FormattedValue) and node.format_spec is not None:
            ids.update(id(n) for n in ast.walk(node.format_spec))
    return ids


def violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = _docstrings(tree) | _format_specs(tree)
    out = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Constant) and id(node) not in skip:
            value = node.value
            if isinstance(value, bool) or value is None:
                continue
            if isinstance(value, int | float) and value not in ALLOWED_NUMBERS:
                out.append(f"{path}:{line}: numeric literal {value!r}")
            if isinstance(value, str) and (DIGITS.search(value) or INVENTED.search(value)):
                out.append(f"{path}:{line}: string literal {value!r}")
        names = []
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.alias):
            names.append(node.name)
        elif isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.append(node.name)
        for name in names:
            if INVENTED.search(name.replace("_", " ")):
                out.append(f"{path}:{line}: name {name!r}")
    return out
