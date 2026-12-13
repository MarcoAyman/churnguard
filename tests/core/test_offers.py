import pytest
import yaml

from churnguard.core.config import ConfigError
from churnguard.core.offers import OfferBook

BOOK = OfferBook.load()


def _r(*features):
    return [{"feature": f, "label": f, "value": 1, "shap": 0.1} for f in features]


@pytest.mark.parametrize(
    "tier,reasons,rule",
    [
        ("HIGH", _r("tenure_months", "complain"), "R01"),
        ("MEDIUM", _r("complaint_satisfaction_interaction"), "R01"),
        ("ONBOARDING", [], "R02"),
        ("HIGH", _r("day_since_last_order", "complain"), "R01"),
        ("HIGH", _r("day_since_last_order"), "R03"),
        ("MEDIUM", _r("warehouse_to_home"), "R04"),
        ("HIGH", _r("discount_dependency_ratio"), "R05"),
        ("HIGH", _r("cashback_per_order"), "R06"),
        ("HIGH", _r("tenure_months"), "R98"),
        ("MEDIUM", _r("tenure_months"), "R99"),
    ],
)
def test_first_match_wins(tier, reasons, rule):
    assert BOOK.match(tier, reasons).rule_id == rule


def test_low_has_no_offer():
    assert BOOK.match("LOW", _r("complain")) is None


@pytest.mark.parametrize("field", ["gender", "marital_status"])
def test_a_rule_on_a_protected_field_is_refused(tmp_path, field):
    data = yaml.safe_load(BOOK.path.read_text())
    data["rules"][0]["when"]["first_reason"] = [field]
    path = tmp_path / "offers.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match=field):
        OfferBook.load(path)


def test_an_unknown_condition_is_refused(tmp_path):
    data = yaml.safe_load(BOOK.path.read_text())
    data["rules"][0]["when"]["gender_is"] = ["Male"]
    path = tmp_path / "offers.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match="unknown keys"):
        OfferBook.load(path)
