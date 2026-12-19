"""Who to call: the newest completed scoring run's stage 8 artefacts (call list, campaign sizes, onboarding list)
and its stage 6 tier counts, so the console shows exactly what that run handed to sales."""

from __future__ import annotations

from churnguard.api import files
from churnguard.api.bodies import common
from churnguard.api.reader import Reader
from churnguard.core.offers import OfferBook

S6, S8 = "stage6-batch_scoring", "stage8-reporting"


def _call(row: dict) -> dict:
    return {
        "rank": row["rank"],
        "customer_id": row["customer_id"],
        "probability": row["probability"],
        "tier": row["tier"],
        "reasons": [row[k] for k in ("reason_1", "reason_2", "reason_3") if row.get(k)],
        "rule_id": row["rule_id"],
        "action": row["action"],
        "channel": row["channel"],
        "owner": row["owner"],
        "expected_loss_eur": row["expected_loss_eur"],
        "cost_eur": row["cost_eur"],
    }


def risk_body(reader: Reader) -> dict | None:
    row = common.latest_completed(reader, "scoring")
    if row is None:
        return None
    folder = reader.paths.base / row["run_dir"]
    found = files.manifests(folder)
    s6, s8 = found.get(S6, {}), found.get(S8, {})

    def rows(stage, name, manifest):
        path = files.verified(folder, stage, name, manifest)
        return files.read_csv(path) if path else []

    def obj(stage, name, manifest):
        path = files.verified(folder, stage, name, manifest)
        return files.read_json(path) if path else {}

    m6, m8 = s6.get("metrics", {}), s8.get("metrics", {})
    used = obj(S6, "model_used.json", s6)
    onboarding = rows(S8, "onboarding_list.csv", s8)
    book = OfferBook.load(reader.paths.offers_config)
    if onboarding:
        rule = {k: onboarding[0][k] for k in ("rule_id", "action", "owner")}
    else:
        offer = book.match("ONBOARDING", [])
        rule = None if offer is None else {"rule_id": offer.rule_id, "action": offer.action, "owner": offer.owner}
    return {
        "run_id": files.run_id_of(row["run_dir"]),
        "as_of_date": row["as_of_date"],
        "model_version": used.get("version"),
        "threshold": used.get("threshold"),
        "medium_floor": used.get("medium_floor"),
        "scored": m6.get("scored"),
        "tiers": {
            "HIGH": m6.get("high"),
            "MEDIUM": m6.get("medium"),
            "LOW": m6.get("low"),
            # stage 8's count: the onboarding list it handed to sales (v_customer_latest_risk at that run)
            "ONBOARDING": m8.get("onboarding"),
        },
        "loss_per_customer_eur": common.pipeline_section(reader, S8)["expected_loss_eur"],
        "call_list": [_call(r) for r in rows(S8, "call_list.csv", s8)],
        "call_list_total": {"customers": m8.get("call_list"), "expected_loss_eur": m8.get("expected_loss_eur")},
        "campaigns": rows(S8, "campaign_sizes.csv", s8),
        "offer_cost_eur": m8.get("total_offer_cost_eur"),
        "offer_rules": len(book.rules),
        "onboarding": {"customers": onboarding, "rule": rule},
    }
