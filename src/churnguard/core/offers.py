"""The offer rule engine over config/offers.yaml (RESTRUCTURE_PLAN.md 7.7). Used by stage 8 and the dashboard."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from churnguard.core.config import ConfigError
from churnguard.core.paths import REPO_ROOT

PROTECTED = ("gender", "marital_status")
WHEN_KEYS = {"tiers", "any_reason", "first_reason"}


@dataclass(frozen=True)
class Offer:
    rule_id: str
    name: str
    action: str
    channel: str
    owner: str
    cost_eur: float


@dataclass(frozen=True)
class OfferBook:
    path: Path
    rules: tuple[dict, ...]

    @classmethod
    def load(cls, path: Path | None = None) -> OfferBook:
        path = REPO_ROOT / "config" / "offers.yaml" if path is None else Path(path)
        rules = yaml.safe_load(path.read_text(encoding="utf-8"))["rules"]
        for rule in rules:
            when = rule["when"]
            unknown = set(when) - WHEN_KEYS
            if unknown:
                raise ConfigError(f"{path}: rule {rule['id']} has unknown keys {sorted(unknown)}")
            for key in ("any_reason", "first_reason"):
                bad = [f for f in when.get(key, []) if f in PROTECTED]
                if bad:
                    raise ConfigError(f"{path}: rule {rule['id']} reads protected field {bad[0]}")
        return cls(path, tuple(rules))

    def match(self, tier: str, reasons: Sequence[Mapping]) -> Offer | None:
        features = [r["feature"] for r in reasons]
        for rule in self.rules:
            when = rule["when"]
            if tier not in when["tiers"]:
                continue
            if "any_reason" in when and not set(when["any_reason"]) & set(features):
                continue
            if "first_reason" in when and (not features or features[0] not in when["first_reason"]):
                continue
            return Offer(
                rule["id"], rule["name"], rule["action"], rule["channel"], rule["owner"], float(rule["cost_eur"])
            )
        return None
