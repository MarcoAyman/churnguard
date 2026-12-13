"""stage2-eda: v1's measures on the train split only; files + feature_stats."""

from __future__ import annotations

import json

import pandas as pd

from churnguard.core.render import fmt_int
from churnguard.core.runner import StageContext, StageFailed
from churnguard.stages.stage2_eda.categorical import categorical_test
from churnguard.stages.stage2_eda.class_balance import class_balance
from churnguard.stages.stage2_eda.cohorts import cohort_table
from churnguard.stages.stage2_eda.correlation import correlation_vif
from churnguard.stages.stage2_eda.drops import drop_candidates
from churnguard.stages.stage2_eda.numeric import numeric_test
from churnguard.stages.stage2_eda.publish import upsert_feature_stats

D_LABELS = ["negligible", "small", "medium", "large"]


def _csv(ctx: StageContext, name: str, frame: pd.DataFrame, primary: bool = False) -> None:
    frame.to_csv(ctx.out(name), index=False)
    ctx.add_output_file(name, role="report", rows=len(frame), columns=frame.shape[1], primary=primary)


def run(ctx: StageContext) -> None:
    sec = ctx.section
    with ctx.step("sanity") as s:
        train = ctx.training_rows(("train",))["train"]
        if train["customer_id"].duplicated().any():
            raise StageFailed("duplicate customer_id in the train split")
        s.detail = f"{fmt_int(len(train))} rows, {fmt_int(int(train.isna().sum().sum()))} null cells, 0 duplicate ids"
    y = train["churn"]
    with ctx.step("class_balance") as s:
        cb = class_balance(y, sec["imbalance_bands"])
        ctx.out("class_balance.json").write_text(json.dumps(cb, indent=2) + "\n", encoding="utf-8")
        ctx.add_output_file("class_balance.json", role="report")
        s.detail = f"churn {cb['churn_rate']:.1%}, ratio {cb['imbalance_ratio']:.2f}:1 ({cb['severity']})"
    with ctx.step("numeric_tests") as s:
        num = pd.DataFrame(
            [
                {
                    "feature": c,
                    **numeric_test(
                        train[c],
                        y,
                        alpha=sec["alpha"],
                        d_bands=sec["d_bands"],
                        skew_heavy=sec["skew_heavy"],
                        skew_moderate=sec["skew_moderate"],
                        outlier_pct=sec["outlier_pct_for_moderate_skew"],
                    ),
                }
                for c in sec["numeric"]
            ]
        )
        _csv(ctx, "numeric_tests.csv", num, primary=True)
        top = num.loc[num["cohens_d"].abs().idxmax()]
        s.detail = f"{len(num)} features, strongest {top['feature']} d {top['cohens_d']:+.2f}"
    with ctx.step("categorical_tests") as s:
        results = {
            c: categorical_test(
                train[c],
                y,
                alpha=sec["alpha"],
                v_bands=sec["v_bands"],
                hotspot_lift=sec["level_hotspot_lift"],
                min_expected=sec["min_expected"],
            )
            for c in sec["categorical"]
        }
        cat = pd.DataFrame(
            [{"feature": c, **{k: v for k, v in r.items() if k != "levels"}} for c, r in results.items()]
        )
        rates = pd.DataFrame([{"feature": c, **lv} for c, r in results.items() for lv in r["levels"]])
        _csv(ctx, "categorical_tests.csv", cat)
        _csv(ctx, "category_churn_rates.csv", rates)
        top = cat.loc[cat["cramers_v"].idxmax()]
        s.detail = f"{len(cat)} features, strongest {top['feature']} V {top['cramers_v']:.3f}"
    with ctx.step("correlation_vif") as s:
        corr = correlation_vif(train, sec["numeric"], moderate=sec["corr_moderate"], strong=sec["corr_strong"])
        corr["matrix"].rename_axis("feature").reset_index().to_csv(ctx.out("correlation_matrix.csv"), index=False)
        ctx.add_output_file(
            "correlation_matrix.csv", role="report", rows=len(sec["numeric"]), columns=len(sec["numeric"]) + 1
        )
        vif = pd.DataFrame({"feature": list(corr["vif"]), "vif": list(corr["vif"].values())})
        vif["flag"] = vif["vif"] > sec["vif_limit"]
        _csv(ctx, "vif.csv", vif)
        best = corr["pairs"][0] if corr["pairs"] else None
        s.detail = (
            f"listwise sample {fmt_int(corr['sample_size'])}, max VIF {corr['max_vif'][0]} {corr['max_vif'][1]:.2f}"
        )
        if max(corr["vif"].values()) > sec["vif_limit"]:
            s.warn(s.detail + f" above {sec['vif_limit']}")
    with ctx.step("cohorts") as s:
        cohorts = cohort_table(train, sec["cohorts"], hotspot_lift=sec["cohort_hotspot_lift"])
        _csv(ctx, "cohorts.csv", cohorts)
        s.detail = f"{len(cohorts)} cohort levels, {int(cohorts['hotspot'].sum())} hotspots"
    with ctx.step("drop_candidates") as s:
        columns = list(sec["numeric"]) + list(sec["categorical"])
        variances = {c: float(train[c].astype("category").cat.codes.var()) for c in sec["categorical"]}
        variances.update({c: float(train[c].var()) for c in sec["numeric"]})
        drops = drop_candidates(
            num,
            cat,
            alpha=sec["alpha"],
            d_small=sec["d_bands"][0],
            v_weak=sec["v_bands"][0],
            pairs=corr["pairs"],
            corr_strong=sec["corr_strong"],
            vif=corr["vif"],
            vif_limit=sec["vif_limit"],
            variances={c: variances[c] for c in columns},
        )
        _csv(ctx, "drop_candidates.csv", drops)
        s.detail = f"{len(drops)} candidates (kept for the model; stage 3 records the decision)"
    with ctx.step("publish") as s:
        with ctx.connect() as conn:
            written = upsert_feature_stats(conn, ctx.dataset_sha256, num, cat)
            conn.commit()
        ctx.add_output_db("feature_stats", role="copy", rows_written=written)
        s.detail = f"feature_stats +{written}"
    ctx.metrics(
        rows=len(train),
        churn_rate=cb["churn_rate"],
        imbalance_ratio=cb["imbalance_ratio"],
        correlation_sample_size=corr["sample_size"],
        strongest_pair_r=best["pearson_r"] if best else 0.0,
        max_vif=corr["max_vif"][1],
        drop_candidates=len(drops),
        complain_cramers_v=float(cat.set_index("feature").loc["complain", "cramers_v"]),
    )
    ctx.set_next(
        "stage3-feature_engineering",
        ["training_rows (all splits)", "stage2-eda/categorical_tests.csv", "stage2-eda/drop_candidates.csv"],
    )
