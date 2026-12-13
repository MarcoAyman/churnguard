import pandas as pd
import pytest

from churnguard.core.config import load_model_config
from churnguard.stages.stage1_data_cleaning.families import find_families, near_pairs
from fakes import CUSTOMER_ROW

FAM = load_model_config().section("stage1-data_cleaning")["families"]
SMALL = {**FAM, "copy_offset": 4, "near_offset": 2}


def _frame():
    """8 rows: 0-3 first half, 4-7 the copies (+4). Row 2 is a near copy of row 0 (9 of 10 numerics equal)."""
    base = {**CUSTOMER_ROW, "churn": 0}
    rows = [
        dict(base),
        {**base, "gender": "Female"},
        {**base, "cashback_amount": 999.0},
        {**base, "marital_status": "Married"},
    ]
    copies = [dict(rows[0]), {**rows[1], "cashback_amount": 151.0}, dict(rows[2]), dict(rows[3])]
    frame = pd.DataFrame(rows + copies)
    frame.insert(0, "customer_id", range(1, 9))
    return frame


def test_small_frame_families():
    r = find_families(_frame(), SMALL)
    assert r.family_id.tolist() == [1, 2, 1, 4, 1, 2, 1, 4]
    assert r.kept_mask.tolist() == [True, True, False, True, False, False, False, False]
    assert (r.links_copy, r.links_near, r.sizes) == (4, 2, {2: 2, 4: 1})
    assert list(r.removed.columns) == ["family_id", "customer_id", "kept_customer_id", "link", "family_size", "exact"]
    assert r.removed.values.tolist() == [
        [1, 3, 1, "2", 4, False],
        [1, 5, 1, "+4", 4, True],
        [2, 6, 2, "+4", 2, False],
        [1, 7, 1, "+4", 4, False],
        [4, 8, 4, "+4", 2, True],
    ]


def test_too_few_shared_numerics_is_not_a_link():
    frame = _frame()
    for col in FAM["numeric"][:5]:
        frame.loc[[0, 2, 4, 6], col] = float("nan")
    r = find_families(frame, SMALL)
    assert r.links_near == 0 and r.family_id.tolist()[2] == 3


@pytest.mark.data
def test_the_real_file_gives_2077_families():
    from churnguard.core.paths import REPO_ROOT
    from churnguard.stages.stage1_data_cleaning.cleaning import clip_ranges, normalise_aliases, to_canonical

    cfg = load_model_config()
    sec = cfg.section("stage1-data_cleaning")
    raw = pd.read_excel(REPO_ROOT / "data/raw/E_Commerce_Dataset.xlsx", sheet_name="E Comm")
    frame = to_canonical(
        clip_ranges(normalise_aliases(raw, sec["aliases"], sec["allowed"])[0], sec["clip"])[0], cfg.mapping
    )
    r = find_families(frame, FAM)
    assert (int(r.kept_mask.sum()), r.links_copy, r.links_near, r.sizes) == (2077, 2815, 1447, {2: 1339, 4: 738})
    assert len(r.removed) == 3553 and int(r.removed["exact"].sum()) == 274
    assert r.removed["link"].value_counts().to_dict() == {"+2815": 2815, "1470": 738}
    kept = frame[r.kept_mask]
    assert int(kept["churn"].sum()) == 336 and int(kept["customer_id"].max()) == 52776


def test_near_pairs_at_any_distance_with_the_family_rule():
    pairs = near_pairs(_frame(), SMALL)  # all categoricals equal and at least 80 % of shared numerics equal
    assert list(pairs.columns) == ["customer_id_a", "customer_id_b", "exact"]
    assert pairs.values.tolist() == [
        [1, 3, False],
        [1, 5, True],
        [1, 7, False],
        [2, 6, False],
        [3, 5, False],
        [3, 7, True],
        [4, 8, True],
        [5, 7, False],
    ]
