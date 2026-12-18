#!/usr/bin/env python3
"""sam3 — 批量对 captions.json 中的 occupants/items 执行 grounding，并回写 confidence。

通过 YAML 配置文件传参：

    python sam3.py --config sam3.yaml

yaml 默认路径: sam3.yaml (与脚本同级)。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# sys.path 调整（关键：解决 sam3.py 与 sam3/ 目录同名冲突）
# ---------------------------------------------------------------------------
# 项目真实结构：
#   Project_HUAWEI/sam3.py          ← 本脚本（顶层入口）
#   Project_HUAWEI/sam3/            ← sam3 项目目录（非 package）
#   Project_HUAWEI/sam3/sam3/       ← 真正的 sam3 Python package（含 __init__.py）
#
# 如果直接把 Project_HUAWEI/ 放 sys.path[0]，import sam3 会优先命中 sam3.py 自身，
# 导致 from sam3 import ... 失败。解决办法：
# 先把外层 sam3/（项目目录）插到 sys.path 最前面，
# 这样 import sam3 会先找到 sam3/sam3/ 这个 regular package。
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
SAM3_PROJECT_DIR = REPO_ROOT / "sam3"
if str(SAM3_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(SAM3_PROJECT_DIR))

import yaml  # noqa: E402


DEFAULT_CONFIG = REPO_ROOT / "sam3.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="sam3 — 批量 grounding；配置通过 yaml 传入。",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG),
        help="YAML 配置文件路径，默认 sam3.yaml。",
    )
    return parser.parse_args()


def load_yaml_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _maybe_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    return int(value)


def sanitize_filename(text: str, max_length: int = 80) -> str:
    cleaned = re.sub(r"[^\w.-]+", "_", text, flags=re.UNICODE).strip("_")
    return cleaned[:max_length] or "empty"


# ext4 单文件名上限为 255 字节；中文在 UTF-8 下每字占 3 字节，
# 按“字符数”截断仍可能超限。这里统一按 UTF-8 字节数限制并保证
# 不在多字节字符中间切断（否则 json.load/open 会报 UnicodeDecodeError）。
def _truncate_bytes(text: str, max_bytes: int) -> str:
    if len(text.encode("utf-8")) <= max_bytes:
        return text
    # 二分查找 text[:mid] 的 UTF-8 字节数，得到字节数 <= max_bytes 的最大前缀，
    # 避免逐字符回退造成不必要开销。
    low, high = 0, len(text)
    # 二分查找：text[:mid] 字节数 <= max_bytes 的最大 mid
    while low < high:
        mid = (low + high + 1) // 2
        if len(text[:mid].encode("utf-8")) <= max_bytes:
            low = mid
        else:
            high = mid - 1
    return text[:low]


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(data: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


class Config:
    """扁平化 yaml 配置访问。"""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        # --- data ---
        data_cfg = cfg.get("data", {})
        self.input_json = data_cfg["input_json"]
        self.output_json = data_cfg["output_json"]
        self.raw_output_dir = data_cfg["raw_output_dir"]
        self.agent_runtime_dir = data_cfg["agent_runtime_dir"]

        # --- runtime ---
        runtime_cfg = cfg.get("runtime", {})
        self.debug = bool(runtime_cfg.get("debug", False))
        self.save_rendered = bool(runtime_cfg.get("save_rendered", False))
        self.no_resume = bool(runtime_cfg.get("no_resume", False))
        self.limit: Optional[int] = _maybe_int(runtime_cfg.get("limit"))
        self.max_entities_per_sample: Optional[int] = _maybe_int(
            runtime_cfg.get("max_entities_per_sample")
        )
        self.max_generations = int(runtime_cfg.get("max_generations", 20))

        # --- cuda ---
        cuda_cfg = cfg.get("cuda", {})
        self.cuda_visible_devices = str(
            cuda_cfg.get("visible_devices")
            or os.environ.get("CUDA_VISIBLE_DEVICES", "1")
        )

        # --- sam3 ---
        sam3_cfg = cfg.get("sam3", {})
        self.checkpoint_path = sam3_cfg["checkpoint_path"]
        self.load_from_hf = bool(sam3_cfg.get("load_from_hf", False))
        self.confidence_threshold = float(sam3_cfg["confidence_threshold"])

        # --- llm ---
        llm_cfg = cfg.get("llm", {})
        self.llm_model = llm_cfg["model"]
        self.llm_api_key = llm_cfg["api_key"]
        self.llm_provider = str(llm_cfg.get("provider", "vllm"))
        self.llm_name = str(llm_cfg.get("name", "qwen3_vl_8b_instruct"))
        self.llm_server_url = llm_cfg["server_url"]


def build_runtime(cfg: Config):
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.cuda_visible_devices

    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    from sam3 import build_sam3_image_model
    from sam3.agent.agent_core import agent_inference
    from sam3.agent.client_llm import (
        send_generate_request as send_generate_request_orig,
    )
    from sam3.agent.client_sam3 import call_sam_service as call_sam_service_orig
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model(
        checkpoint_path=cfg.checkpoint_path,
        load_from_HF=cfg.load_from_hf,
    )
    processor = Sam3Processor(
        model,
        confidence_threshold=cfg.confidence_threshold,
    )

    send_generate_request = partial(
        send_generate_request_orig,
        server_url=cfg.llm_server_url,
        model=cfg.llm_model,
        api_key=cfg.llm_api_key,
    )
    call_sam_service = partial(
        call_sam_service_orig,
        sam3_processor=processor,
    )

    return torch, agent_inference, send_generate_request, call_sam_service


def get_entity_prompt(entity: Dict[str, Any]) -> str:
    position = (entity.get("position") or "").strip()
    caption = (entity.get("caption") or "").strip()

    if position and caption:
        return f"{position} {caption}"
    if position:
        return position
    return caption


def extract_confidence(final_output_dict: Dict[str, Any]) -> float:
    raw_scores = final_output_dict.get("pred_scores", [])
    if not raw_scores:
        return 0.0
    scores = [float(score) for score in raw_scores]
    return max(scores)


# 单文件名（不含目录）的最大允许字节数。ext4 上限 255 字节，这里留出
# 目录路径余量并保守取值，避免 Errno 36 (File name too long)。
_MAX_FILENAME_BYTES = 200


def build_raw_result_path(
    raw_output_dir: str,
    image_id: str,
    entity_type: str,
    entity_index: int,
    prompt: str,
) -> str:
    # image_id 不含中文（纯 ASCII 文件名），安全按字符数截断即可。
    image_key = sanitize_filename(os.path.splitext(image_id)[0], max_length=100)
    entity_tag = f"{entity_type}_{entity_index}"
    suffix = ".json"

    prefix = f"{image_key}__{entity_tag}__"
    # 剩余预算全部分配给 prompt，确保整段文件名总字节数不超上限。
    prompt_budget = _MAX_FILENAME_BYTES - len(prefix.encode("utf-8")) - len(suffix)
    if prompt_budget < 8:  # 前缀已过长，强制压缩 image_key
        image_key = sanitize_filename(
            os.path.splitext(image_id)[0], max_length=40
        )
        prefix = f"{image_key}__{entity_tag}__"
        prompt_budget = (
            _MAX_FILENAME_BYTES - len(prefix.encode("utf-8")) - len(suffix)
        )
    prompt_key = sanitize_filename(prompt)
    prompt_key = _truncate_bytes(prompt_key, max(8, prompt_budget))

    filename = f"{prefix}{prompt_key}{suffix}"
    return os.path.join(raw_output_dir, filename)


def run_grounding_for_entity(
    sample: Dict[str, Any],
    entity: Dict[str, Any],
    entity_type: str,
    entity_index: int,
    cfg: Config,
    torch,
    agent_inference,
    send_generate_request,
    call_sam_service,
) -> Dict[str, Any]:
    image_path = sample["image_path"]
    image_id = sample.get("image_id", os.path.basename(image_path))
    prompt = get_entity_prompt(entity)
    raw_result_path = build_raw_result_path(
        cfg.raw_output_dir,
        image_id=image_id,
        entity_type=entity_type,
        entity_index=entity_index,
        prompt=prompt or f"{entity_type}_{entity_index}",
    )

    if not prompt:
        return {
            "confidence": 0.0,
            "raw_result_path": raw_result_path,
            "skipped": True,
            "reason": "empty_prompt",
            "pred_scores": [],
        }

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    if not cfg.no_resume and os.path.exists(raw_result_path):
        raw_result = load_json(raw_result_path)
        confidence = extract_confidence(raw_result)
        return {
            "confidence": confidence,
            "raw_result_path": raw_result_path,
            "cached": True,
            "pred_scores": raw_result.get("pred_scores", []),
        }

    autocast_context = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if torch.cuda.is_available()
        else nullcontext()
    )

    with torch.inference_mode(), autocast_context:
        agent_history, final_output_dict, rendered_final_output = agent_inference(
            image_path,
            prompt,
            debug=cfg.debug,
            send_generate_request=send_generate_request,
            call_sam_service=call_sam_service,
            output_dir=cfg.agent_runtime_dir,
            max_generations=cfg.max_generations,
        )

    raw_result = {
        "image_id": image_id,
        "image_path": image_path,
        "entity_type": entity_type,
        "entity_index": entity_index,
        "occupant_id": entity.get("occupant_id"),
        "position": entity.get("position"),
        "caption": entity.get("caption"),
        "text_prompt": prompt,
        "pred_boxes": final_output_dict.get("pred_boxes", []),
        "pred_masks": final_output_dict.get("pred_masks", []),
        "pred_scores": final_output_dict.get("pred_scores", []),
        "agent_history": agent_history,
    }
    raw_result["confidence"] = extract_confidence(raw_result)
    dump_json(raw_result, raw_result_path)

    if cfg.save_rendered and rendered_final_output is not None:
        render_path = raw_result_path.replace(".json", ".png")
        rendered_final_output.save(render_path)

    return {
        "confidence": raw_result["confidence"],
        "raw_result_path": raw_result_path,
        "cached": False,
        "pred_scores": raw_result.get("pred_scores", []),
    }


def process_entities(
    sample: Dict[str, Any],
    entity_type: str,
    cfg: Config,
    torch,
    agent_inference,
    send_generate_request,
    call_sam_service,
) -> None:
    entities = sample.get("captions", {}).get(entity_type, [])
    if cfg.max_entities_per_sample is not None:
        entities = entities[: cfg.max_entities_per_sample]

    for entity_index, entity in enumerate(entities):
        try:
            result = run_grounding_for_entity(
                sample=sample,
                entity=entity,
                entity_type=entity_type,
                entity_index=entity_index,
                cfg=cfg,
                torch=torch,
                agent_inference=agent_inference,
                send_generate_request=send_generate_request,
                call_sam_service=call_sam_service,
            )
            entity["pred_scores"] = result["pred_scores"]
            entity["confidence"] = result["confidence"]
            entity.pop("grounding_error", None)

            status = "cache" if result.get("cached") else "done"
            print(
                f"[{status}] {sample.get('image_id')} {entity_type}[{entity_index}] "
                f"confidence={result['confidence']:.4f}"
            )
        except Exception as exc:
            entity["pred_scores"] = []
            entity["confidence"] = 0.0
            entity["grounding_error"] = str(exc)
            print(
                f"[error] {sample.get('image_id')} {entity_type}[{entity_index}] "
                f"{exc}"
            )


def main() -> None:
    args = parse_args()
    cfg = Config(load_yaml_config(args.config))

    captions_data = load_json(cfg.input_json)

    if not isinstance(captions_data, list):
        raise ValueError("输入 JSON 必须是 list 格式。")

    os.makedirs(cfg.raw_output_dir, exist_ok=True)
    os.makedirs(cfg.agent_runtime_dir, exist_ok=True)

    torch, agent_inference, send_generate_request, call_sam_service = build_runtime(
        cfg
    )

    samples = captions_data[: cfg.limit] if cfg.limit is not None else captions_data
    total_samples = len(samples)

    for sample_index, sample in enumerate(samples, start=1):
        print(
            f"\n===== Processing sample {sample_index}/{total_samples}: "
            f"{sample.get('image_id', 'unknown')} ====="
        )
        process_entities(
            sample=sample,
            entity_type="occupants",
            cfg=cfg,
            torch=torch,
            agent_inference=agent_inference,
            send_generate_request=send_generate_request,
            call_sam_service=call_sam_service,
        )
        process_entities(
            sample=sample,
            entity_type="items",
            cfg=cfg,
            torch=torch,
            agent_inference=agent_inference,
            send_generate_request=send_generate_request,
            call_sam_service=call_sam_service,
        )
        dump_json(captions_data, cfg.output_json)
        print(f"已写入: {cfg.output_json}")

    print(f"\n全部完成，输出文件: {cfg.output_json}")


if __name__ == "__main__":
    main()
