#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线冒烟测试：不联网，验证过滤、写回、未识别入库与 PR 说明渲染。

用法：python scripts/gallery/smoke_test.py

覆盖：
1. 过小（<100KB）/过窄（<800px）/横版/方形 都会被过滤，且体积检查优先
2. 同一角色多张合格候选时，分辨率最大的胜出，其余进重复匹配
3. 未识别图片以 未识别_<分数>_<内容哈希>.<ext> 存入 data/，重复运行幂等
4. 未识别_* 不进样本目录，避免污染后续比对
5. render_pr_body.py 能正常渲染报告

改依赖版本后跑一遍它，比等 CI 更省事。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import render_pr_body  # noqa: E402
import run_gallery_update as gallery  # noqa: E402

UNRECOGNIZED_FILE = re.compile(r"^未识别_(?P<score>\d\.\d{2}|na)_[0-9a-f]{8}\.(jpg|png|webp|gif)$")


def make_image(path: Path, width: int, height: int) -> None:
    """造一张噪声图：给足熵，让 JPEG 体积贴近真实攻略图。"""
    # 用「目录名/文件名」参与播种：同尺寸但不同文件必须内容不同，
    # 否则 data/Songque.jpg 与 results/Songque.jpg 会字节相同，「内容未变」判定会掩盖问题
    seed = zlib.crc32(f"{path.parent.name}/{path.name}:{width}x{height}".encode("utf-8"))
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite 在 Windows 上写不了中文文件名，统一走 imencode + write_bytes
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok, f"无法编码 {path}"
    path.write_bytes(buffer.tobytes())


def build_fixture(root: Path) -> tuple[Path, Path, Path]:
    data_dir = root / "data"
    meta_dir = root / "meta"
    results_dir = root / "results"
    for directory in (data_dir, meta_dir, results_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # 已登记条目：data/ 有图，meta/ 有对应 json
    for known_id in ("Songque", "Human", "Vicissitude"):
        make_image(data_dir / f"{known_id}.jpg", 1080, 1600)
        (meta_dir / f"{known_id}.json").write_text(
            json.dumps({"id": known_id, "keywords": [f"{known_id}乐土"]}, ensure_ascii=False),
            encoding="utf-8",
        )

    # 上一轮遗留的隔离图：不应被当作样本
    make_image(data_dir / "未识别_0.50_deadbeef.jpg", 1080, 1600)

    # 模拟分类脚本输出
    make_image(results_dir / "Songque.jpg", 1080, 1600)        # 合格且最大 → 采用
    make_image(results_dir / "Songque_1.jpg", 1600, 1000)      # 横版 → 丢弃
    make_image(results_dir / "Songque_2.jpg", 900, 1400)       # 合格但更小 → 重复匹配
    make_image(results_dir / "Human_1.jpg", 200, 260)          # 过小 → 丢弃
    make_image(results_dir / "Vicissitude.jpg", 700, 1600)     # 过窄 → 丢弃
    make_image(results_dir / "未识别_0.72_abcdef12.jpg", 1080, 1600)   # 合格 → 存入 data/
    make_image(results_dir / "未识别_0.55_1a2b3c4d.jpg", 1600, 1000)   # 横版 → 丢弃
    make_image(results_dir / "未识别_0.60_square123.jpg", 1000, 1000)  # 方形 → 丢弃
    make_image(results_dir / "Stray.jpg", 1080, 1600)                   # 非已知 id → 存入 data/

    return data_dir, meta_dir, results_dir


def make_args() -> argparse.Namespace:
    return argparse.Namespace(
        article_url="https://mp.weixin.qq.com/s/smoke",
        version="0.0t1",
        min_width=800,
        min_bytes=gallery.DEFAULT_MIN_BYTES,
        allow_landscape=False,
    )


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="gallery-smoke-"))
    try:
        data_dir, meta_dir, results_dir = build_fixture(root)
        args = make_args()
        known_ids = gallery.load_known_ids(meta_dir)

        sample_dir, sample_total = gallery.build_sample_dir(data_dir, root / "work")
        assert sample_total == 3, f"样本应排除隔离图，实际 {sample_total} 张"
        leftovers = [path.name for path in sample_dir.iterdir() if path.stem.startswith(gallery.UNRECOGNIZED_PREFIX)]
        assert not leftovers, f"隔离图混进样本目录: {leftovers}"

        report = gallery.new_report(args, downloaded=9)
        gallery.apply_classification(results_dir, data_dir, known_ids, args, report)

        updated_ids = sorted(entry["id"] for entry in report["updated"])
        assert updated_ids == ["Songque"], f"写回条目不符: {updated_ids}"

        assert [item["id"] for item in report["skipped_tiny"]] == ["Human"], report["skipped_tiny"]
        assert [item["id"] for item in report["skipped_small"]] == ["Vicissitude"], report["skipped_small"]
        assert len(report["skipped_landscape"]) == 2, report["skipped_landscape"]
        assert all(item["width"] >= item["height"] for item in report["skipped_landscape"])

        assert report["duplicate_variants"] == [
            {"id": "Songque", "chosen": "Songque.jpg", "ignored": ["Songque_2.jpg"]}
        ], report["duplicate_variants"]

        saved_files = sorted(entry["file"] for entry in report["unrecognized_saved"])
        assert len(saved_files) == 2, saved_files
        for name in saved_files:
            assert UNRECOGNIZED_FILE.match(name), f"未识别文件名不合规: {name}"
            assert (data_dir / name).is_file(), f"未写入 data/: {name}"
        assert report["unrecognized_saved_total"] == 2, report["unrecognized_saved_total"]

        # 幂等：同样的 results 再跑一次，不应产生新文件
        second = gallery.new_report(args, downloaded=9)
        gallery.apply_classification(results_dir, data_dir, known_ids, args, second)
        assert second["unrecognized_saved_total"] == 0, second["unrecognized_saved"]
        assert all(entry["status"] == "unchanged" for entry in second["unrecognized_saved"]), second["unrecognized_saved"]
        assert second["updated"] == [], second["updated"]

        report["recognized_total"] = len(report["updated"]) + len(report["unchanged"]) + sum(
            len(report[key])
            for key in ("skipped_tiny", "skipped_small", "skipped_landscape", "skipped_undecodable")
        )
        report["updated_total"] = len(report["updated"])

        report_path = root / "report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        rendered = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "render_pr_body.py"), "--report", str(report_path), "--version", "0.0t1"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            # 子进程默认按控制台代码页输出，中文在 Windows 上会变成 GBK，这里固定成 UTF-8
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert rendered.returncode == 0, rendered.stderr
        body = rendered.stdout or ""
        assert body.strip(), f"PR 说明为空：{rendered.stderr}"
        for expected in ("## 图库更新", "### 更新清单", "新存入 data/ 的未识别图片", "因横版/方形跳过"):
            assert expected in body, f"PR 说明缺少段落: {expected}"
        for removed in ("因体积过小跳过", "因宽度过窄跳过", "无法解码"):
            assert removed not in body, f"PR 说明不应再出现段落: {removed}"
        assert len(report["skipped_tiny"]) and len(report["skipped_small"]), "夹具应覆盖被过滤掉的情况"
        assert render_pr_body.PREVIEW_LIMIT > 0

        print("冒烟测试通过：")
        print(f"  写回 {len(report['updated'])} 个 / 跳过 {len(report['skipped_tiny'])} 过小、"
              f"{len(report['skipped_small'])} 过窄、{len(report['skipped_landscape'])} 横版")
        print(f"  未识别入库 {report['unrecognized_saved_total']} 张：{', '.join(saved_files)}")
        print(f"  PR 说明 {len(body.splitlines())} 行")
        return 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
