#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按公众号文章更新 data/ 图库（非交互驱动 image_classifier_wechat.py）。

流程：
1. 抓取文章图片到 <work-dir>/targets
2. 以 data/ 中已登记的图片作为样本分类到 <work-dir>/results
3. 过滤过小（默认 <100KB）、过窄、横版的图片
4. 识别出的结果写回 data/<id>.jpg（内容没变则跳过）
5. 未识别图片以 未识别_<相似度>_<内容哈希>.<ext> 存入 data/，等人工复核命名
6. 输出 JSON 报告，供工作流生成 PR 说明

退出码：
0  正常完成（可能没有任何图片变化）
2  文章抓取失败，或文章中没有可用图片
4  data/ 或 meta/ 目录异常
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import image_classifier_wechat as classifier_module  # noqa: E402

UNRECOGNIZED_PREFIX = "未识别_"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".gif", ".webp")
# 与 image_classifier_wechat 的样本后缀保持一致（它只读 png/jpg/jpeg）
SAMPLE_EXTS = (".png", ".jpg", ".jpeg")
JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
GIF_MAGICS = (b"GIF87a", b"GIF89a")
RIFF_MAGIC = b"RIFF"
WEBP_MAGIC = b"WEBP"
DEFAULT_MIN_BYTES = 100 * 1024
VARIANT_PATTERN = re.compile(r"^(?P<base>.+)_(?P<index>\d+)$")
# 分类脚本给未识别图片生成的名字：未识别_{分数}_{随机串}.jpg
UNRECOGNIZED_STEM_PATTERN = re.compile(
    rf"^{re.escape(UNRECOGNIZED_PREFIX)}(?P<score>\d\.\d{{2}})_(?P<token>[0-9a-zA-Z]+)$"
)

SKIP_BUCKETS = {
    "too_small_bytes": "skipped_tiny",
    "too_narrow": "skipped_small",
    "landscape": "skipped_landscape",
    "undecodable": "skipped_undecodable",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按公众号文章更新 data/ 图库")
    parser.add_argument("--article-url", required=True, help="公众号文章链接")
    parser.add_argument("--version", default="", help="版本号，如 9.1v1（写入报告）")
    parser.add_argument("--data-dir", default="data", help="图库目录（已登记条目同时作为分类样本）")
    parser.add_argument("--meta-dir", default="meta", help="角色元数据目录")
    parser.add_argument("--work-dir", default=".gallery-work", help="临时工作目录")
    parser.add_argument("--report", default="", help="报告输出路径，默认 <work-dir>/report.json")
    parser.add_argument("--min-width", type=int, default=0, help="忽略宽度小于该值的图片（0 表示不限制）")
    parser.add_argument(
        "--min-bytes",
        type=int,
        default=DEFAULT_MIN_BYTES,
        help=f"忽略小于该字节数的图片（默认 {DEFAULT_MIN_BYTES}，即 100KB；0 表示不限制）",
    )
    parser.add_argument(
        "--allow-landscape",
        action="store_true",
        help="不过滤横版/方形图片（默认只保留竖版，即高 > 宽）",
    )
    return parser.parse_args(argv)


def load_known_ids(meta_dir: Path) -> set[str]:
    if not meta_dir.is_dir():
        raise FileNotFoundError(f"meta 目录不存在: {meta_dir}")
    return {path.stem for path in meta_dir.glob("*.json")}


def find_existing_image(data_dir: Path, image_id: str) -> Path | None:
    for ext in IMAGE_EXTS:
        candidate = data_dir / f"{image_id}{ext}"
        if candidate.is_file():
            return candidate

    lowered = image_id.lower()
    for entry in data_dir.iterdir():
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTS and entry.stem.lower() == lowered:
            return entry
    return None


def read_image_size(path: Path | None) -> tuple[int, int] | None:
    # 用 read_bytes + imdecode 而不是 cv2.imread：后者在 Windows 上读不了非 ASCII 路径，
    # 而 未识别_*.jpg 恰好是中文名，本地跑会全部被误判成「无法解码」
    if path is None:
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    height, width = image.shape[:2]
    return width, height


def build_sample_dir(data_dir: Path, work_dir: Path) -> tuple[Path, int]:
    """把 data/ 中已登记的图片链接到独立样本目录。

    未识别_* 是待人工复核的隔离图，不属于已登记条目；若留在样本目录里，
    后续运行会拿它们去比对，产生连锁误匹配，因此这里排除掉。
    优先硬链接，失败再复制，避免每次运行都搬一遍 100+ 张大图。
    """
    sample_dir = work_dir / "samples"
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for entry in sorted(data_dir.iterdir()):
        if not entry.is_file() or entry.suffix.lower() not in SAMPLE_EXTS:
            continue
        if entry.stem.startswith(UNRECOGNIZED_PREFIX):
            continue

        target = sample_dir / entry.name
        try:
            os.link(entry, target)
        except OSError:
            shutil.copy2(entry, target)
        count += 1

    return sample_dir, count


def detect_extension(raw: bytes) -> str:
    """按文件头判断后缀，避免 webp/png 顶着 .jpg 后缀进入 data/。"""
    if raw[:3] == JPEG_MAGIC:
        return ".jpg"
    if raw[:8] == PNG_MAGIC:
        return ".png"
    if raw[:6] in GIF_MAGICS:
        return ".gif"
    if raw[:4] == RIFF_MAGIC and raw[8:12] == WEBP_MAGIC:
        return ".webp"
    return ".jpg"


def check_target(
    path: Path,
    size: tuple[int, int] | None,
    min_bytes: int,
    min_width: int,
    allow_landscape: bool,
) -> tuple[str | None, dict]:
    """判断图片是否应被过滤，返回 (原因, 详情)。

    顺序：体积 → 能否解码 → 宽度 → 版式。体积检查最便宜，也最符合「先滤小图」的直觉。
    """
    byte_count = path.stat().st_size
    detail: dict = {"bytes": byte_count}
    if size is not None:
        detail["width"], detail["height"] = size

    if min_bytes and byte_count < min_bytes:
        return "too_small_bytes", detail

    if size is None:
        return "undecodable", detail

    if min_width and size[0] < min_width:
        return "too_narrow", detail

    # 攻略图一律是竖版（现状为 1080×2636）；横版和方形都是缩略图、头图或装饰图
    if not allow_landscape and size[0] >= size[1]:
        return "landscape", detail

    return None, detail


def record_skip(report: dict, reason: str, detail: dict, entry_id: str | None, file_name: str) -> None:
    bucket = SKIP_BUCKETS[reason]
    item = {"reason": reason, "file": file_name, **detail}
    if entry_id:
        item["id"] = entry_id
    report[bucket].append(item)


def encode_image(raw: bytes, extension: str) -> tuple[bytes | None, tuple[int, int] | None]:
    """按目标扩展名编码图片：JPEG 原样保留，其它格式统一转码，避免 content 与后缀不符。"""
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None, None
    size = (image.shape[1], image.shape[0])

    normalized = ".jpg" if extension == ".jpeg" else extension
    if normalized == ".jpg" and raw[:3] == JPEG_MAGIC:
        return raw, size

    params = [int(cv2.IMWRITE_JPEG_QUALITY), 95] if normalized == ".jpg" else []
    ok, buffer = cv2.imencode(normalized, image, params)
    if not ok:
        return None, None
    return buffer.tobytes(), size


def collect_matches(results_dir: Path, known_ids: set[str]) -> tuple[dict[str, list[Path]], list[str]]:
    """把分类结果按角色 id 归并。

    同名结果（<id>.jpg）是最佳匹配；同一角色被多张图命中时，
    分类脚本会写成 <id>_1.jpg、<id>_2.jpg，这里全部记为候选。
    """
    candidates: dict[str, list[Path]] = {}
    unrecognized: list[str] = []

    for entry in sorted(results_dir.iterdir()):
        if not entry.is_file() or entry.suffix.lower() not in IMAGE_EXTS:
            continue
        if entry.name.startswith(UNRECOGNIZED_PREFIX):
            unrecognized.append(entry.name)
            continue

        stem = entry.stem
        if stem in known_ids:
            candidates.setdefault(stem, []).append(entry)
            continue

        match = VARIANT_PATTERN.match(stem)
        if match and match.group("base") in known_ids:
            candidates.setdefault(match.group("base"), []).append(entry)
            continue

        unrecognized.append(entry.name)

    return candidates, unrecognized


def install_image(source: Path, data_dir: Path, image_id: str) -> dict:
    existing = find_existing_image(data_dir, image_id)
    previous_size = read_image_size(existing)
    destination = existing or (data_dir / f"{image_id}.jpg")
    new_bytes, new_size = encode_image(source.read_bytes(), destination.suffix.lower())

    entry: dict = {
        "id": image_id,
        "source": source.name,
        "width": new_size[0] if new_size else None,
        "height": new_size[1] if new_size else None,
        "previous_width": previous_size[0] if previous_size else None,
        "previous_height": previous_size[1] if previous_size else None,
        "warnings": [],
    }

    if new_bytes is None or new_size is None:
        entry["status"] = "failed"
        entry["warnings"].append("无法解码图片")
        return entry

    if destination.is_file() and destination.read_bytes() == new_bytes:
        entry["status"] = "unchanged"
        return entry

    destination.write_bytes(new_bytes)
    entry["status"] = "created" if existing is None else "updated"
    if previous_size and new_size[0] < previous_size[0] * 0.75:
        entry["warnings"].append(
            f"分辨率下降：{previous_size[0]}×{previous_size[1]} → {new_size[0]}×{new_size[1]}，请确认是否为缩略图"
        )
    return entry


def install_unrecognized(
    source: Path,
    data_dir: Path,
    size: tuple[int, int] | None,
) -> dict:
    """把未识别图片存进 data/，等人工确认归属后改名。

    文件名用 未识别_<相似度>_<内容哈希8位><真实后缀>：哈希让重复运行幂等，
    真实后缀由文件头决定，避免 webp/png 顶着 .jpg。
    这类文件不参与 dist 索引（build-index 只认 meta 里的 id），也不参与后续比对。
    """
    raw = source.read_bytes()
    extension = detect_extension(raw)
    stem_match = UNRECOGNIZED_STEM_PATTERN.match(source.stem)
    score = stem_match.group("score") if stem_match else "na"
    digest = hashlib.sha1(raw).hexdigest()[:8]
    destination = data_dir / f"{UNRECOGNIZED_PREFIX}{score}_{digest}{extension}"

    entry: dict = {
        "file": destination.name,
        "source": source.name,
        "bytes": len(raw),
        "score": float(score) if stem_match else None,
        "width": size[0] if size else None,
        "height": size[1] if size else None,
    }

    if destination.is_file() and destination.read_bytes() == raw:
        entry["status"] = "unchanged"
        return entry

    entry["status"] = "updated" if destination.is_file() else "created"
    destination.write_bytes(raw)
    return entry


def new_report(args: argparse.Namespace, downloaded: int) -> dict:
    """报告骨架：工作流与本地冒烟测试共用，避免两边字段漂移。"""
    return {
        "version": args.version,
        "article_url": args.article_url,
        "downloaded": downloaded,
        "filters": {
            "min_bytes": args.min_bytes,
            "min_width": args.min_width,
            "allow_landscape": args.allow_landscape,
        },
        "recognized": [],
        "updated": [],
        "unchanged": [],
        "skipped_tiny": [],
        "skipped_small": [],
        "skipped_landscape": [],
        "skipped_undecodable": [],
        "duplicate_variants": [],
        "unrecognized": [],
        "unrecognized_saved": [],
        "unrecognized_saved_total": 0,
        "warnings": [],
    }


def apply_classification(
    results_dir: Path,
    data_dir: Path,
    known_ids: set[str],
    args: argparse.Namespace,
    report: dict,
) -> None:
    """把分类结果写回 data/，并填充报告中的统计字段。

    与抓取/下载解耦，方便本地直接拿现成的 results 目录验证。
    """
    candidates, unrecognized = collect_matches(results_dir, known_ids)
    report["unrecognized"] = unrecognized

    # 同一角色被多张图命中时，先滤掉不合格的（过小/过窄/横版），
    # 再在剩下的里优先选分辨率最大的，其次选文件名序号最小的；全被滤掉就记一次跳过。
    chosen: dict[str, Path] = {}
    duplicate_variants = []
    for image_id, options in sorted(candidates.items()):
        usable: list[tuple[Path, tuple[int, int] | None]] = []
        rejected: list[tuple[str, dict, str]] = []
        for option in options:
            size = read_image_size(option)
            reason, detail = check_target(option, size, args.min_bytes, args.min_width, args.allow_landscape)
            if reason is None:
                usable.append((option, size))
            else:
                rejected.append((reason, detail, option.name))

        if not usable:
            reason, detail, name = rejected[0]
            record_skip(report, reason, detail, image_id, name)
            continue

        usable.sort(
            key=lambda item: (
                -((item[1][0] * item[1][1]) if item[1] else 0),
                0 if item[0].stem == image_id else 1,
                item[0].name,
            )
        )
        chosen[image_id] = usable[0][0]
        if len(usable) > 1:
            duplicate_variants.append(
                {
                    "id": image_id,
                    "chosen": usable[0][0].name,
                    "ignored": [path.name for path, _ in usable[1:]],
                }
            )
        if usable[0][0].stem != image_id:
            report["warnings"].append(f"{image_id}: 未匹配到 <id>.jpg，采用候选 {usable[0][0].name}")
    report["duplicate_variants"] = duplicate_variants

    for image_id in sorted(chosen):
        entry = install_image(chosen[image_id], data_dir, image_id)
        status = entry.pop("status")
        if status == "unchanged":
            report["unchanged"].append(image_id)
            continue
        if status == "failed":
            report["warnings"].append(f"{image_id}: 无法解码 {chosen[image_id].name}")
            continue
        report["recognized"].append({"id": image_id, "status": status})
        report["updated"].append(entry)

    # 未识别图片同样先过滤，合格的才进 data/（不带过滤会塞进一堆头图、二维码、表情包）
    for name in sorted(unrecognized):
        source = results_dir / name
        size = read_image_size(source)
        reason, detail = check_target(source, size, args.min_bytes, args.min_width, args.allow_landscape)
        if reason is not None:
            record_skip(report, reason, detail, None, name)
            continue
        report["unrecognized_saved"].append(install_unrecognized(source, data_dir, size))

    report["unrecognized_saved_total"] = len([entry for entry in report["unrecognized_saved"] if entry.get("status") != "unchanged"])


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args(argv)

    data_dir = Path(args.data_dir)
    meta_dir = Path(args.meta_dir)
    work_dir = Path(args.work_dir)
    report_path = Path(args.report) if args.report else work_dir / "report.json"

    try:
        known_ids = load_known_ids(meta_dir)
    except FileNotFoundError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 4
    if not data_dir.is_dir():
        print(f"ERROR: data 目录不存在: {data_dir}", file=sys.stderr)
        return 4

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    targets_dir = work_dir / "targets"
    results_dir = work_dir / "results"

    logger = logging.getLogger("gallery")
    downloaded = classifier_module.download_wechat_images(args.article_url, str(targets_dir), logger)
    if not downloaded or not any(targets_dir.glob("*")):
        print("ERROR: 未能从文章下载任何图片，请检查链接是否可公开访问", file=sys.stderr)
        return 2

    sample_dir, sample_total = build_sample_dir(data_dir, work_dir)
    logger.info(f"样本目录就绪：{sample_total} 张已登记图片（已排除 {UNRECOGNIZED_PREFIX}* 隔离图）")

    classifier = classifier_module.CorrectImageClassifier(
        sample_dir=str(sample_dir),
        target_dir=str(targets_dir),
        output_dir=str(results_dir),
    )
    classifier.classify_images()

    report = new_report(args, downloaded)

    apply_classification(results_dir, data_dir, known_ids, args, report)

    report["recognized_total"] = (
        len(report["recognized"])
        + len(report["unchanged"])
        + len(report["skipped_tiny"])
        + len(report["skipped_small"])
        + len(report["skipped_landscape"])
        + len(report["skipped_undecodable"])
    )
    report["updated_total"] = len(report["updated"])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=" * 60)
    print(f"版本: {args.version or '(未填写)'}")
    print(f"下载图片: {downloaded} 张")
    print(f"识别角色: {report['recognized_total']} 个")
    print(f"写回更新: {report['updated_total']} 个")
    print(f"内容未变: {len(report['unchanged'])} 个")
    print(f"未识别已存入 data/: {report['unrecognized_saved_total']} 张（另有 {len(report['unrecognized'])} 张未识别）")
    print(
        "过滤跳过: 过小 {tiny} / 过窄 {narrow} / 横版 {landscape} / 无法解码 {broken}".format(
            tiny=len(report["skipped_tiny"]),
            narrow=len(report["skipped_small"]),
            landscape=len(report["skipped_landscape"]),
            broken=len(report["skipped_undecodable"]),
        )
    )
    if report["duplicate_variants"]:
        print(f"重复匹配: {len(report['duplicate_variants'])} 个角色（已选分辨率较大者）")
    for warning in report["warnings"]:
        print(f"WARN: {warning}")
    print(f"报告: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
