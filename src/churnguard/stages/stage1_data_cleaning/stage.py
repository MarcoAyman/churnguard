"""stage1-data_cleaning: raw.parquet -> one row per customer family -> training_rows (+ report files)."""

from __future__ import annotations

import json

import pandas as pd

from churnguard.core.contract.customers import INPUT_COLUMNS, violations
from churnguard.core.render import fmt_int
from churnguard.core.runner import StageContext, StageFailed
from churnguard.core.training_rows import FRAME_COLUMNS, assign_split, content_sha256, insert_or_verify
from churnguard.stages.stage1_data_cleaning import cleaning, reports
from churnguard.stages.stage1_data_cleaning.families import find_families, near_pairs


def run(ctx: StageContext) -> None:
    sec, mapping = ctx.section, ctx.config.mapping
    id_col, label = mapping["id"], mapping["label"]
    raw_cols = ctx.config.section("stage0-ingest")["columns"]
    with ctx.step("schema") as s:
        raw = pd.read_parquet(ctx.input_file("stage0-ingest", "raw.parquet"))
        cleaning.check_schema(raw, raw_cols)
        s.detail = f"{len(raw_cols)} columns present"
    with ctx.step("inspect") as s:
        inspect = cleaning.inspect_raw(raw, id_col, list(sec["allowed"]))
        s.detail = f"{fmt_int(inspect['rows'])} rows, {inspect['duplicate_ids']} duplicate ids"
    with ctx.step("dedupe_id") as s:
        df, id_removed = cleaning.dedupe_id(raw, id_col)
        s.detail = f"{id_removed} removed"
    with ctx.step("aliases") as s:
        df, alias_records = cleaning.normalise_aliases(df, sec["aliases"], sec["allowed"])
        mapped = sum(r["rows"] for r in alias_records)
        s.detail = (
            f"{fmt_int(mapped)} values mapped ("
            + ", ".join(f"{r['from']} {fmt_int(r['rows'])}" for r in alias_records)
            + ")"
        )
    with ctx.step("clip") as s:
        df, clip_records = cleaning.clip_ranges(df, sec["clip"])
        s.detail = f"{sum(r['rows'] for r in clip_records)} values clipped in {len(clip_records)} columns"
    with ctx.step("reject") as s:
        df, rejected = cleaning.reject_rows(df, id_col, label, sec["label_values"])
        if len(rejected) > sec["max_rejected_share"] * len(raw):
            raise StageFailed(f"{len(rejected)} rows rejected, more than {sec['max_rejected_share']:.0%}")
        s.detail = f"{len(rejected)} rows rejected (max {sec['max_rejected_share']:.0%})"
    with ctx.step("canonical") as s:
        frame = cleaning.to_canonical(df, mapping)
        exact_all = cleaning.exact_pairs(frame)
        s.detail = f"{frame.shape[1]} columns, numeric scales applied, {exact_all} exact pairs"
    with ctx.step("validate") as s:
        bad = violations(frame[list(INPUT_COLUMNS)])
        if not bad.empty:
            raise StageFailed(f"{len(bad)} contract violations, first: {bad.head(5).to_dict('records')}")
        s.detail = "contract rules pass"
    with ctx.step("families") as s:
        fam = find_families(frame, sec["families"])
        sizes = ", ".join(f"{fmt_int(v)} of {k}" for k, v in fam.sizes.items())
        s.detail = (
            f"{fmt_int(int(fam.kept_mask.sum()))} families ({sizes}); {fmt_int(fam.links_copy)} copy links, "
            f"{fmt_int(fam.links_near)} near links, {fmt_int(fam.links_any)} any-offset links"
        )
        fam.removed.to_csv(ctx.out("duplicate_families.csv"), index=False)
        ctx.add_output_file(
            "duplicate_families.csv", role="report", rows=len(fam.removed), columns=fam.removed.shape[1]
        )
    mode = sec["dedupe"]
    with ctx.step("dedupe_families") as s:
        removed, exact_removed = len(fam.removed), int(fam.removed["exact"].sum())
        if mode == "one_per_family":
            frame = frame[fam.kept_mask].reset_index(drop=True)
            exact_kept = cleaning.exact_pairs(frame)
            s.detail = f"{fmt_int(removed)} copies removed, {fmt_int(len(frame))} kept; {exact_kept} exact pairs remain"
            ctx.warn(
                f"duplicate-customer leak: {fmt_int(removed)} copies removed, {fmt_int(len(frame))} customers "
                f"kept; {exact_kept} exact pairs remain"
            )
        elif mode == "keep_all":
            exact_kept = exact_all
            s.warn(f"keep_all: {fmt_int(len(frame))} rows kept, {fmt_int(removed)} copies stay (golden mode only)")
            ctx.warn(
                f"duplicate-customer leak: {fmt_int(removed)} copies kept on purpose (dedupe: keep_all, "
                "v1.0.0 golden mode)"
            )
        else:
            raise StageFailed(f"unknown dedupe mode {mode!r}")
        pairs = near_pairs(frame, sec["families"])  # before the split column exists: exact = all 19 non-ID columns
        pinned = sec["pinned"][mode]
        if len(frame) != pinned["rows"]:
            raise StageFailed(f"{len(frame)} rows after dedupe, pinned {pinned['rows']} for this dataset")
        ctx.decision(
            "duplicate families",
            mode,
            "config/model.yaml: stage1-data_cleaning families",
            f"{removed} copies in {int(fam.kept_mask.sum())} families",
        )
    with ctx.step("split") as s:
        frame = assign_split(frame, sec["split"])
        counts = frame["split"].value_counts().to_dict()
        sizes = [counts.get(n, 0) for n in ("train", "val", "test")]
        if sizes != pinned["split"]:
            raise StageFailed(f"split sizes {sizes} differ from pinned {pinned['split']}")
        ctx.check("split_sizes", "pass", sizes, pinned["split"])
        parts = {n: frame[frame["split"] == n] for n in ("train", "val", "test")}
        cross = reports.cross_split_pairs(pairs, frame)
        summary = reports.split_summary_frame(parts)
        summary.to_csv(ctx.out("split_summary.csv"), index=False)
        ctx.add_output_file("split_summary.csv", role="report", rows=3, columns=summary.shape[1])
        s.detail = " / ".join(fmt_int(x) for x in sizes) + f" (seed {sec['split']['seed']}, stratified on churn)"
    with ctx.step("load") as s:
        with ctx.connect() as conn:
            written, verified = insert_or_verify(conn, frame, ctx.dataset_sha256)
            conn.commit()
        s.detail = (
            f"training_rows +{fmt_int(written)}" if written else f"training_rows verified ({fmt_int(verified)} rows)"
        )
        ctx.add_output_db(
            "training_rows",
            role="truth",
            rows_written=written,
            verified_rows=verified,
            content_sha256=content_sha256(frame),
            columns=len(FRAME_COLUMNS),
        )
        frame.to_parquet(ctx.out("clean.parquet"), index=False)
        ctx.add_output_file("clean.parquet", role="export", rows=len(frame), columns=frame.shape[1], primary=True)
        steps = reports.cleaning_steps_frame(
            id_removed=id_removed,
            id_col=id_col,
            alias_records=alias_records,
            clip_records=clip_records,
            rejected=len(rejected),
            families_removed=removed if mode == "one_per_family" else 0,
            dedupe=mode,
        )
        steps.to_csv(ctx.out("cleaning_steps.csv"), index=False)
        ctx.add_output_file("cleaning_steps.csv", role="report", rows=len(steps), columns=steps.shape[1])
        report = reports.cleaning_report(
            inspect=inspect,
            alias_records=alias_records,
            clip_records=clip_records,
            rejected=len(rejected),
            families={
                "count": int(fam.kept_mask.sum()),
                "sizes": fam.sizes,
                "links_copy": fam.links_copy,
                "links_near": fam.links_near,
                "links_any": fam.links_any,
            },
            dedupe=mode,
            exact_pairs_all=exact_all,
            exact_pairs_kept=exact_kept,
            split_counts=counts,
            rows_out=len(frame),
        )
        report["leak"].update(
            copies_removed=removed,
            exact_copies_removed=exact_removed,
            near_pairs_kept=len(pairs),
            cross_split_pairs=cross,
        )
        ctx.out("cleaning_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        ctx.add_output_file("cleaning_report.json", role="report")
    ctx.metrics(
        rows_in=len(raw),
        aliases_mapped=mapped,
        rejected=len(rejected),
        families=int(fam.kept_mask.sum()),
        copies_removed=removed,
        exact_copies_removed=exact_removed,
        exact_pairs_all=exact_all,
        exact_pairs_kept=exact_kept,
        near_pairs_kept=len(pairs),
        cross_split_pairs=cross["total"],
        rows_out=len(frame),
        train_rows=sizes[0],
        val_rows=sizes[1],
        test_rows=sizes[2],
        churn_rate=float(frame["churn"].mean()),
    )
    ctx.set_next("stage2-eda", [f"training_rows (split = train, {fmt_int(sizes[0])} rows)"])
