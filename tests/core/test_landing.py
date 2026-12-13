from datetime import date

import pytest

from churnguard.core.landing import (
    LandingError,
    kind_of,
    landed_files,
    move_processed,
    move_rejected,
    next_landed_file,
    parse_name,
)


def _touch(folder, name, text="x"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text)
    return folder / name


def test_parse_name_and_kind():
    assert parse_name("customers_2027-01-19.csv") == ("customers", date(2027, 1, 19))
    assert kind_of("outcomes_2027-02-18.csv") == "labels"
    assert kind_of("customers_2027-02-18.csv") == "scoring"
    for bad in ("customers_2027-1-19.csv", "orders_2027-01-19.csv", "customers_2027-01-19.xlsx"):
        with pytest.raises(LandingError):
            parse_name(bad)


def test_order_is_as_of_then_outcomes_first(tmp_path):
    for name in (
        "customers_2027-02-18.csv",
        "outcomes_2027-02-18.csv",
        "customers_2027-01-19.csv",
        "customers_2027-03-20.csv.tmp",
        ".hidden.csv",
        "notes.txt",
    ):
        _touch(tmp_path, name)
    names = [p.name for p in landed_files(tmp_path)]
    assert names == ["customers_2027-01-19.csv", "outcomes_2027-02-18.csv", "customers_2027-02-18.csv", "notes.txt"]
    assert next_landed_file(tmp_path).name == "customers_2027-01-19.csv"
    assert next_landed_file(tmp_path / "missing") is None


def test_moves_keep_the_name_and_write_the_reason(tmp_path):
    src = _touch(tmp_path / "incoming", "customers_2027-01-19.csv")
    done = move_processed(src, tmp_path / "processed" / "run1")
    assert done == tmp_path / "processed" / "run1" / "customers_2027-01-19.csv" and not src.exists()
    again = _touch(tmp_path / "incoming", "customers_2027-01-19.csv")
    first = move_rejected(again, tmp_path / "rejected", "missing column OrderCount")
    third = _touch(tmp_path / "incoming", "customers_2027-01-19.csv")
    second = move_rejected(third, tmp_path / "rejected", "duplicate")
    assert first.name == "customers_2027-01-19.csv" and second.name == "customers_2027-01-19-1.csv"
    assert (tmp_path / "rejected" / "customers_2027-01-19.csv.reason.txt").read_text() == "missing column OrderCount\n"
