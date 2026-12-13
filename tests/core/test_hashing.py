import math

import numpy as np
import pandas as pd

from churnguard.core.hashing import (
    canonical_json,
    code_sha256,
    feature_set_sha256,
    format_cell,
    rows_sha256,
    sha256_bytes,
    sha256_file,
    sha256_json,
    sha256_text,
)

ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_sha256_helpers_agree(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert sha256_bytes(b"abc") == sha256_text("abc") == sha256_file(f) == ABC


def test_canonical_json_is_key_order_independent():
    assert canonical_json({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'
    assert sha256_json({"b": 1, "a": 2}) == sha256_json({"a": 2, "b": 1})


def test_feature_set_sha256_is_newline_joined_names():
    assert feature_set_sha256(["a", "b"]) == sha256_text("a\nb")


def test_format_cell_rules():
    assert format_cell(None) == ""
    assert format_cell(float("nan")) == ""
    assert format_cell(pd.NA) == ""
    assert format_cell(True) == "1" and format_cell(np.bool_(False)) == "0"
    assert format_cell(np.int64(7)) == "7"
    assert format_cell(235.91) == "235.91"
    assert format_cell(np.float64(0.1) * 3) == repr(0.1 * 3)
    assert format_cell("Mobile Phone") == "Mobile Phone"


def test_rows_sha256_depends_on_values_and_order_not_on_extra_columns():
    a = pd.DataFrame({"id": [1, 2], "x": [1.5, math.nan], "extra": ["p", "q"]})
    b = pd.DataFrame({"id": [1, 2], "x": [1.5, None]})
    assert rows_sha256(a, ["id", "x"]) == rows_sha256(b, ["id", "x"])
    assert rows_sha256(a, ["id", "x"]) != rows_sha256(a.iloc[::-1], ["id", "x"])
    assert rows_sha256(a, ["id", "x"]) != rows_sha256(a, ["x", "id"])


def test_code_sha256_changes_when_a_source_file_changes(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "__pycache__").mkdir(parents=True)
    (pkg / "a.py").write_text("x = 1\n")
    (pkg / "__pycache__" / "a.cpython-311.pyc").write_bytes(b"junk")
    first = code_sha256(pkg)
    (pkg / "__pycache__" / "a.cpython-311.pyc").write_bytes(b"other junk")
    assert code_sha256(pkg) == first
    (pkg / "a.py").write_text("x = 2\n")
    assert code_sha256(pkg) != first
