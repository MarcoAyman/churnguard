"""stage0-ingest: find the Kaggle file, check its sha256, read the sheet, profile it, write raw.parquet."""

from __future__ import annotations

import json

import pandas as pd

from churnguard.core.hashing import sha256_file
from churnguard.core.render import fmt_int
from churnguard.core.runner import StageContext, StageFailed
from churnguard.stages.stage0_ingest.profile import build_profile


def run(ctx: StageContext) -> None:
    sec = ctx.section
    path = ctx.paths.repo / sec["file"]
    with ctx.step("check_file") as s:
        if not path.is_file():
            raise StageFailed(
                f"{sec['file']} is missing. Download it: kaggle datasets download -d "
                f"{sec['kaggle_ref']} --unzip -p data/raw"
            )
        size = path.stat().st_size
        s.detail = f"{sec['file']}  {fmt_int(size)} bytes"
    with ctx.step("sha256") as s:
        digest = sha256_file(path)
        if digest != sec["sha256"]:
            raise StageFailed(f"sha256 {digest[:8]} differs from the pinned {sec['sha256'][:8]}: a different file")
        s.detail = f"sha256 {digest[:8]} = pinned"
    with ctx.step("read_sheet") as s:
        sheets = pd.ExcelFile(path).sheet_names
        raw = pd.read_excel(path, sheet_name=sec["sheet"])
        if list(raw.columns) != list(sec["columns"]):
            raise StageFailed(f"sheet {sec['sheet']!r} columns differ from config: {list(raw.columns)}")
        raw = raw.sort_values(ctx.config.mapping["id"], kind="stable").reset_index(drop=True)
        s.detail = f"{sec['sheet']}  {fmt_int(len(raw))} x {raw.shape[1]}"
    ctx.record_input(
        {
            "kind": "file",
            "path": sec["file"],
            "sha256": digest,
            "bytes": size,
            "sheets": sheets,
            "licence": sec["licence"],
        }
    )
    with ctx.step("profile") as s:
        profile = build_profile(raw, label=ctx.config.mapping["label"], text_columns=sec["text_columns"])
        s.detail = (
            f"{fmt_int(profile['null_cells'])} null cells in {profile['null_columns']} columns, "
            f"{fmt_int(profile['churned'])} churned"
        )
    with ctx.step("write") as s:
        raw.to_parquet(ctx.out("raw.parquet"), index=False)
        ctx.out("raw_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        ctx.add_output_file("raw.parquet", role="artifact", rows=len(raw), columns=raw.shape[1], primary=True)
        ctx.add_output_file("raw_profile.json", role="report")
        s.detail = "raw.parquet, raw_profile.json"
    ctx.metrics(
        rows=profile["rows"],
        columns=profile["columns"],
        bytes=size,
        churned=profile["churned"],
        null_cells=profile["null_cells"],
        null_columns=profile["null_columns"],
    )
    ctx.set_next("stage1-data_cleaning", ["stage0-ingest/raw.parquet"])
