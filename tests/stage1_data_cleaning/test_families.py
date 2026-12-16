import numpy as np
import pandas as pd
import pytest

from churnguard.core.config import load_model_config
from churnguard.stages.stage1_data_cleaning.families import find_families, near_pairs, numeric_twins
from fakes import CUSTOMER_ROW

FAM = load_model_config().section("stage1-data_cleaning")["families"]
SMALL = {**FAM, "copy_offset": 4, "near_offset": 2}
ANY_ONLY = {**FAM, "copy_offset": 10**9, "near_offset": 10**9}  # only the any-offset link can fire


def _frame():
    """8 rows: 0-3 first half, 4-7 the copies (+4). Row 2 is a near copy of row 0 (9 of 10 numerics equal)."""
    base = {**CUSTOMER_ROW, "churn": 0}
    rows = [
        dict(base),
        {**base, "gender": "Female"},
        {**base, "cashback_amount": 999.0},
        {**base, "preferred_order_cat": "Grocery"},
    ]
    copies = [dict(rows[0]), {**rows[1], "cashback_amount": 151.0}, dict(rows[2]), dict(rows[3])]
    frame = pd.DataFrame(rows + copies)
    frame.insert(0, "customer_id", range(1, 9))
    return frame


def test_small_frame_families():
    r = find_families(_frame(), SMALL)
    assert r.family_id.tolist() == [1, 2, 1, 4, 1, 2, 1, 4]
    assert r.kept_mask.tolist() == [True, True, False, True, False, False, False, False]
    assert (r.links_copy, r.links_near, r.links_any, r.sizes) == (
        4,
        1,
        0,
        {2: 2, 4: 1},
    )  # the second near link joins an already joined pair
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


def test_near_link_ignores_marital_status_and_satisfaction_score():
    base = {**CUSTOMER_ROW, "churn": 0}
    frame = pd.DataFrame([base, {**base, "marital_status": "Married", "satisfaction_score": 5, "tenure_months": 9.0}])
    frame.insert(0, "customer_id", [1, 2])
    r = find_families(frame, {**FAM, "copy_offset": 10**9, "near_offset": 1})
    assert r.links_near == 1 and r.family_id.tolist() == [1, 1]


def test_near_link_needs_70_percent_of_shared_numerics_equal():
    base = {**CUSTOMER_ROW, "churn": 0}
    seven = {**base, "tenure_months": 9.0, "order_count": 9.0, "coupon_used": 9.0}  # 7 of 10 equal
    six = {**seven, "number_of_address": 9.0}  # 6 of 10 equal
    for other, linked in ((seven, 1), (six, 0)):
        frame = pd.DataFrame([base, other])
        frame.insert(0, "customer_id", [1, 2])
        assert find_families(frame, {**FAM, "copy_offset": 10**9, "near_offset": 1}).links_near == linked


def test_any_offset_link_needs_equal_cashback():
    base = {**CUSTOMER_ROW, "churn": 0}
    rows = [
        base,
        {**base, "gender": "Female"},
        {**base, "tenure_months": 9.0},  # 9 of 10 numerics, cashback equal: same customer as row 0
        {**base, "order_count": 9.0, "cashback_amount": 151.0},  # 8 of 10, cashback differs: not linked
    ]
    frame = pd.DataFrame(rows)
    frame.insert(0, "customer_id", [1, 2, 3, 4])
    r = find_families(frame, ANY_ONLY)
    assert r.links_any == 1 and r.family_id.tolist() == [1, 2, 1, 4]
    assert r.removed[["customer_id", "link"]].values.tolist() == [[3, "any"]]


def test_any_offset_link_stays_in_one_half():
    base = {**CUSTOMER_ROW, "churn": 0}
    frame = pd.DataFrame([{**base, "gender": "Female"}, base, base])  # rows 1 and 2 equal but in different halves
    frame.insert(0, "customer_id", [1, 2, 3])
    r = find_families(frame, {**FAM, "copy_offset": 2, "near_offset": 10**9})
    assert r.links_any == 0 and r.family_id.tolist() == [1, 2, 1]


def _real_frame():
    from churnguard.core.paths import REPO_ROOT
    from churnguard.stages.stage1_data_cleaning.cleaning import clip_ranges, normalise_aliases, to_canonical

    cfg = load_model_config()
    sec = cfg.section("stage1-data_cleaning")
    raw = pd.read_excel(REPO_ROOT / "data/raw/E_Commerce_Dataset.xlsx", sheet_name="E Comm")
    return to_canonical(
        clip_ranges(normalise_aliases(raw, sec["aliases"], sec["allowed"])[0], sec["clip"])[0], cfg.mapping
    )


@pytest.fixture(scope="module")
def real():
    frame = _real_frame()
    r = find_families(frame, FAM)
    return frame, r, frame[r.kept_mask].reset_index(drop=True)


@pytest.mark.data
def test_the_real_file_gives_1471_families(real):
    frame, r, kept = real
    assert (len(kept), r.links_copy, r.links_near, r.links_any) == (1471, 2815, 1319, 25)
    assert min(r.sizes) >= 1 and r.sizes == {2: 127, 4: 1344}  # distribution reported in cleaning_report.json
    assert len(r.removed) == 4159 and int(r.removed["exact"].sum()) == 279
    assert r.removed["link"].value_counts().to_dict() == {"+2815": 2815, "1470": 1319, "any": 25}
    assert int(kept["churn"].sum()) == 238 and kept["customer_id"].is_unique


@pytest.mark.data
def test_no_kept_twin_at_the_near_offset(real):
    _, _, kept = real
    k = kept.set_index("customer_id")[list(FAM["numeric"])]
    a = k[k.index.isin(k.index + 1470)]
    b = k.loc[a.index - 1470]
    both = a.notna().to_numpy() & b.notna().to_numpy()
    equal = ((a.to_numpy() == b.to_numpy()) & both).sum(axis=1)
    share = np.divide(equal, both.sum(axis=1), out=np.zeros(len(a)), where=both.sum(axis=1) > 0)
    assert int((share >= 0.70).sum()) == 0


@pytest.mark.data
@pytest.mark.parametrize("offset", [1469, 1471])
def test_the_near_rule_at_a_control_offset_links_almost_nothing(real, offset):
    frame, _, _ = real
    assert find_families(frame, {**FAM, "near_offset": offset}).links_near <= 1


@pytest.mark.data
def test_kept_rows_leave_few_near_pairs_and_none_with_equal_cashback(real):
    _, _, kept = real
    pairs = near_pairs(kept, FAM)  # 7 categoricals, any offset
    assert len(pairs) <= 10 and not pairs["exact"].any()
    cash = kept.set_index("customer_id")["cashback_amount"]
    assert not (cash.loc[pairs["customer_id_a"]].to_numpy() == cash.loc[pairs["customer_id_b"]].to_numpy()).any()


@pytest.mark.data
@pytest.mark.parametrize("seed", range(5))
def test_any_offset_link_on_shuffled_numerics_is_chance_free(real, seed):
    _, _, kept = real
    shuffled = kept.copy()
    cols = list(FAM["numeric"])
    shuffled[cols] = kept[cols].to_numpy()[np.random.default_rng(seed).permutation(len(kept))]
    assert find_families(shuffled, ANY_ONLY).links_any <= 1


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


def test_numeric_twins_are_rows_equal_on_every_numeric():
    pairs = numeric_twins(_frame(), FAM["numeric"])  # rows 3 and 7 share cashback 999; 6 alone has 151
    assert list(pairs.columns) == ["customer_id_a", "customer_id_b", "differ"]
    g, o = "gender", "preferred_order_cat"
    assert pairs.values.tolist() == [
        [1, 2, [g]], [1, 4, [o]], [1, 5, []], [1, 8, [o]], [2, 4, [g, o]], [2, 5, [g]], [2, 8, [g, o]],
        [3, 7, []], [4, 5, [o]], [4, 8, []], [5, 8, [o]],
    ]  # fmt: skip
