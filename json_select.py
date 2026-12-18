#!/usr/bin/env python3
"""json_select — 从 grounding 回写后的 json 中筛出失败 items，并复制原图。

配置通过 YAML 传入：

    python json_select.py --config json_select.yaml

yaml 默认路径: json_select.yaml (与脚本同级)。

输入结构（如 Output/captions_sam3.json，顶层为数组）：
[
  {
    "image_id": "1.jpg",
    "image_path": "/abs/img/1.jpg",
    "captions": {
      "occupants": [ {"caption": "...", "confidence": ...} ],
      "items":     [ {"caption": "...", "confidence": 0.0,
                       "grounding_error": "..."} ]
    }
  },
  ...
]

行为：筛选所有 confidence <= threshold 的 item，将其原图（去重）复制到
output_dir，并把失败明细写入 output_dir/summary_name。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO_ROOT / "json_select.yaml"

# 常见“原图路径”字段候选（顶层无 image_path 时用于递归探测）
IMAGE_KEYS = [
    "image_path", "input_image_path", "original_image_path", "image",
    "image_file", "img_path", "input_image", "raw_image_path",
]


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="json_select — 筛选失败 items 并复制原图；配置通过 yaml 传入。",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG),
        help="YAML 配置文件路径，默认 json_select.yaml。",
    )
    return parser.parse_args()


def load_yaml_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Config:
    """扁平化 yaml 配置访问。"""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        select_cfg = cfg.get("select", {})
        self.input_json = select_cfg["input_json"]
        self.output_dir = select_cfg["output_dir"]
        self.threshold = float(select_cfg.get("threshold", 0.0))
        self.image_key = select_cfg.get("image_key") or None

        output_cfg = cfg.get("output", {})
        self.summary_name = output_cfg.get("summary_name", "failed_summary.json")


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
def find_image_path(data: Any) -> Optional[str]:
    """递归探测第一个合法的图片路径字符串。"""
    if not isinstance(data, dict):
        return None
    for key in IMAGE_KEYS:
        val = data.get(key)
        if isinstance(val, str) and val:
            return val
    for val in data.values():
        if isinstance(val, dict):
            found = find_image_path(val)
            if found:
                return found
    return None


def collect_records(data: Any) -> List[Tuple[Optional[str], Any, Dict]]:
    """
    返回 [(image_path_or_None, image_id_or_None, item_dict), ...]
    兼容：顶层为 list 的多 sample；顶层单 dict；纯 items 数组。
    """
    samples: List[Dict] = []
    if isinstance(data, dict):
        samples = [data]
    elif isinstance(data, list):
        if data and isinstance(data[0], dict) and any(
            k in data[0] for k in ("captions", "image_path", "image", "items")
        ):
            samples = data
        else:
            return [
                (None, None, item)
                for item in data
                if isinstance(item, dict)
            ]
    else:
        return []

    records: List[Tuple[Optional[str], Any, Dict]] = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        image_path = sample.get("image_path") or find_image_path(sample)
        image_id = sample.get("image_id")

        entities: List[Any] = []
        captions = sample.get("captions")
        if isinstance(captions, dict):
            for key in ("occupants", "items"):
                val = captions.get(key)
                if isinstance(val, list):
                    entities.extend(val)
        # 兜底：顶层直接平铺的 items/occupants
        for key in ("occupants", "items"):
            val = sample.get(key)
            if isinstance(val, list):
                entities.extend(val)

        for entity in entities:
            if isinstance(entity, dict):
                records.append((image_path, image_id, entity))
    return records


def to_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    cfg = Config(load_yaml_config(args.config))

    with open(cfg.input_json, encoding="utf-8") as f:
        data = json.load(f)

    records = collect_records(data)
    failed = []
    for image_path, image_id, entity in records:
        conf = to_float(entity.get("confidence"))
        if conf is None or conf > cfg.threshold:
            continue
        if cfg.image_key and isinstance(data, dict):
            image_path = data.get(cfg.image_key) or image_path
        failed.append({
            "image_path": image_path,
            "image_id": image_id,
            "confidence": conf,
            "caption": entity.get("caption"),
            "position": entity.get("position"),
            "grounding_error": entity.get("grounding_error"),
        })

    if not failed:
        print(
            f"未发现 confidence <= {cfg.threshold} 的 item"
            f"（共检查 {len(records)} 个 item）：{cfg.input_json}"
        )
        return

    os.makedirs(cfg.output_dir, exist_ok=True)

    # 复制原图（同源去重）
    copied_src = set()
    for rec in failed:
        src = rec["image_path"]
        if not src or not os.path.isfile(src):
            print(f"[warn] 图片不存在，跳过: {src}")
            continue
        if src in copied_src:
            continue
        dst = os.path.join(cfg.output_dir, os.path.basename(src))
        if os.path.exists(dst):
            copied_src.add(src)
            print(f"[skip] 目标已存在: {dst}")
            continue
        shutil.copy2(src, dst)
        copied_src.add(src)
        print(f"[copy] {src} -> {dst}")

    # 汇总失败明细
    summary = {
        "source_json": os.path.abspath(cfg.input_json),
        "threshold": cfg.threshold,
        "failed_count": len(failed),
        "distinct_image_count": len(
            {r["image_path"] for r in failed if r["image_path"]}
        ),
        "copied_images": sorted(copied_src),
        "failed_items": failed,
    }
    summary_path = os.path.join(cfg.output_dir, cfg.summary_name)
    os.makedirs(os.path.dirname(summary_path) or ".", exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"\n失败 item 共 {len(failed)} 个（分布在 {summary['distinct_image_count']} 张图），"
        f"已写清单: {summary_path}"
    )
    for rec in failed:
        err = rec["grounding_error"]
        print(
            f"  - conf={rec['confidence']:.3f} | {rec['image_id']} | "
            f"{rec['caption']}" + (f" | {err}" if err else "")
        )


if __name__ == "__main__":
    main()
