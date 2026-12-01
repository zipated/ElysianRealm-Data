#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成说明"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PREVIEW_LIMIT = 20


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="图库更新说明")
    parser.add_argument("--report", required=True)
    parser.add_argument("--article-url", default="")
    parser.add_argument("--version", default="")
    parser.add_argument("--run-url", default="")
    return parser.parse_args(argv)


def format_size(entry: dict) -> str:
    width = entry.get("width")
    height = entry.get("height")
    if not width or not height:
        return "未知"

    current = f"{width}×{height}"
    previous_width = entry.get("previous_width")
    previous_height = entry.get("previous_height")
    if not previous_width or not previous_height:
        return current
    if (previous_width, previous_height) == (width, height):
        return current
    return f"{previous_width}×{previous_height} → {current}"


def format_pixels(entry: dict) -> str:
    width = entry.get("width")
    height = entry.get("height")
    if not width or not height:
        return "未知"
    return f"{width}×{height}"


def format_bytes(entry: dict) -> str:
    byte_count = entry.get("bytes")
    if not byte_count:
        return "未知"
    return f"{byte_count / 1024:.0f} KB"


def format_score(entry: dict) -> str:
    score = entry.get("score")
    if score is None:
        return "-"
    return f"{score:.2f}"


def append_skip_section(lines: list[str], title: str, items: list[dict], detail: str) -> None:
    if not items:
        return
    lines.append(f"### {title}（{len(items)} 张）")
    lines.append("")
    if detail:
        lines.append(detail)
        lines.append("")
    for item in items[:PREVIEW_LIMIT]:
        label = item.get("id") or item.get("file") or "?"
        # 已知角色被跳过时，同时标出是文章里的哪张图，方便回查原图
        source = item.get("file")
        suffix = f"（`{source}`）" if item.get("id") and source else ""
        lines.append(f"- `{label}`{suffix} — {format_pixels(item)}，{format_bytes(item)}")
    if len(items) > PREVIEW_LIMIT:
        lines.append(f"- …另有 {len(items) - PREVIEW_LIMIT} 张，见运行 artifact")
    lines.append("")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))

    version = args.version or report.get("version") or "(未填写)"
    filters = report.get("filters") or {}
    allow_landscape = bool(filters.get("allow_landscape"))

    lines: list[str] = []
    lines.append(f"## 图库更新 `{version}`")
    lines.append("")

    if args.article_url or report.get("article_url"):
        lines.append(f"- 文章：{args.article_url or report['article_url']}")
    if args.run_url:
        lines.append(f"- 工作流：[运行记录]({args.run_url})")
    lines.append(
        "- 结果：识别 {recognized} 个角色，写回 {updated} 张图，内容未变 {unchanged} 个，"
        "未识别 {unrecognized} 张（已存入 data/ {saved} 张）".format(
            recognized=report.get("recognized_total", 0),
            updated=report.get("updated_total", 0),
            unchanged=len(report.get("unchanged", [])),
            unrecognized=len(report.get("unrecognized", [])),
            saved=report.get("unrecognized_saved_total", 0),
        )
    )
    lines.append("")

    updated = report.get("updated", [])
    if updated:
        lines.append("### 更新清单")
        lines.append("")
        lines.append("| 角色 ID | 分辨率 | 状态 | 备注 |")
        lines.append("| --- | --- | --- | --- |")
        for entry in updated:
            status = "新增" if entry.get("status") == "created" else "替换"
            warnings = "；".join(entry.get("warnings") or []) or "-"
            lines.append(f"| `{entry['id']}` | {format_size(entry)} | {status} | {warnings} |")
        lines.append("")

    saved = report.get("unrecognized_saved", [])
    if saved:
        lines.append(f"### 新存入 data/ 的未识别图片（{len(saved)} 张）")
        lines.append("")
        lines.append(
            "这些图片没有匹配到现有条目。"
        )
        lines.append("")
        lines.append("| 文件 | 相似度 | 尺寸 | 大小 |")
        lines.append("| --- | --- | --- | --- |")
        for entry in saved:
            lines.append(
                f"| `{entry.get('file', '')}` | {format_score(entry)} | {format_pixels(entry)} | {format_bytes(entry)} |"
            )
        lines.append("")
        lines.append(
            "> 确认归属后请按 `.agents/skills/elysian-realm-naming-guidelines` 的规则改名"
        )
        lines.append("")

    # 过小/过窄/无法解码 只计数不进说明，明细保留在report.json与运行artifact里
    append_skip_section(
        lines,
        "因横版/方形跳过",
        report.get("skipped_landscape", []),
        "攻略图一律是竖版，以下图片高度不大于宽度，判定为头图或配图，未写入 `data/`。"
        if not allow_landscape
        else "",
    )
    duplicates = report.get("duplicate_variants", [])
    if duplicates:
        lines.append("### 重复匹配")
        lines.append("")
        lines.append("同一角色在文章中命中多张图，已优先保留分辨率较大的一张：")
        lines.append("")
        for item in duplicates:
            chosen = item.get("chosen", "")
            ignored = "、".join(f"`{name}`" for name in item.get("ignored", [])) or "-"
            lines.append(f"- `{item['id']}`：采用 `{chosen}`，忽略 {ignored}")
        lines.append("")

    warnings = report.get("warnings", [])
    if warnings:
        lines.append("### 注意")
        lines.append("")
        for warning in warnings:
            lines.append(f"- {warning}")
        lines.append("")

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
