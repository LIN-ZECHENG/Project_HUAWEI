#!/usr/bin/env python3
"""llm_critic — 独立的 LLM 存在性判定器（critic）。

读取 captions.json，对其中每个 occupant/item 实体，以与 sam3 完全相同的方式
把实体的 position + caption 拼成文本 prompt，再连同原始图片一起交给多模态 LLM
（MLLM），询问「该物体在图中是否真实存在」，并把 MLLM 给出的存在性置信度
解析为 0~1 的连续数值（保留两位小数）后回写。

MLLM 推理后端（runtime.backend）：
  * local（默认）：与 caption.py 相同，直接用 transformers 本地加载
    Qwen3-VL-8B-Instruct 推理，无需启动 vLLM 服务。
  * vllm：连接已启动的 vLLM OpenAI 兼容服务（sam3 那套方式）。

与 sam3 的区别：
  * 只调用 MLLM 做存在性判定，不运行 SAM3。
  * 输出的 confidence 是 0~1 的连续值（两位小数）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO_ROOT / "llm_critic.yaml"


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="llm_critic — 批量存在性判定；配置通过 yaml 传入。",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG),
        help="YAML 配置文件路径，默认 llm_critic.yaml。",
    )
    return parser.parse_args()


def load_yaml_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _maybe_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    return int(value)


def _maybe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    return float(value)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(data: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
class Config:
    """扁平化 yaml 配置访问。"""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        # --- data ---
        data_cfg = cfg.get("data", {})
        self.input_json = data_cfg["input_json"]
        self.output_json = data_cfg["output_json"]

        # --- prompt（从 txt 导入判定问题模板）---
        self.prompt_file = str(cfg.get("prompt", {}).get("file") or "")

        # --- runtime ---
        runtime_cfg = cfg.get("runtime", {})
        self.debug = bool(runtime_cfg.get("debug", False))
        self.limit: Optional[int] = _maybe_int(runtime_cfg.get("limit"))
        self.max_entities_per_sample: Optional[int] = _maybe_int(
            runtime_cfg.get("max_entities_per_sample")
        )
        self.max_tokens: int = int(runtime_cfg.get("max_tokens", 128))
        self.temperature: float = float(runtime_cfg.get("temperature", 0.0))

        # --- llm ---
        llm_cfg = cfg.get("llm", {})
        self.llm_backend = str(runtime_cfg.get("backend", "local")).lower()
        if self.llm_backend not in ("local", "vllm"):
            raise ValueError(
                f"runtime.backend 必须是 local 或 vllm，当前为: {self.llm_backend}"
            )
        # local 后端（transformers 本地 MLLM）
        self.llm_model_path = llm_cfg.get("model_path") or cfg.get(
            "model", {}
        ).get("path")
        self.llm_device = str(llm_cfg.get("device", "auto"))
        # vllm 后端（OpenAI 兼容服务）
        self.llm_model = llm_cfg.get("model", "Qwen3-VL-8B-Instruct")
        self.llm_api_key = llm_cfg.get("api_key", "DUMMY_API_KEY")
        self.llm_server_url = llm_cfg.get("server_url", "http://127.0.0.1:8001/v1")

        # 后端是否为本地本地 transformers MLLM
        if self.llm_backend == "local" and not self.llm_model_path:
            raise ValueError("local 后端需要提供 llm.model_path（本地模型目录）")


# ---------------------------------------------------------------------------
# 与 sam3 一致：把实体 position + caption 处理成 text prompt
# ---------------------------------------------------------------------------
def get_entity_prompt(entity: Dict[str, Any]) -> str:
    """与 sam3.py 中的 get_entity_prompt 完全一致。"""
    position = (entity.get("position") or "").strip()
    caption = (entity.get("caption") or "").strip()

    if position and caption:
        return f"{position} {caption}"
    if position:
        return position
    return caption


# ---------------------------------------------------------------------------
# MLLM 推理引擎（local：transformers 本地加载；vllm：OpenAI 兼容服务）
# ---------------------------------------------------------------------------
def build_engine(cfg: Config):
    """依据 runtime.backend 构建推理引擎。

    返回的 engine 提供一个统一方法：
        engine.generate(image_path: str, prompt_text: str, max_tokens: int) -> Optional[str]
    """
    if cfg.llm_backend == "local":
        return _LocalMllmEngine(cfg)
    return _VllmEngine(cfg)


class _LocalMllmEngine:
    """与 caption.py 相同：直接用 transformers 本地加载 Qwen3-VL 推理。"""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._generator = None  # 懒加载

    def _load(self):
        if self._generator is None:
            # 复用 src.caption_generator.CaptionGenerator
            root = str(REPO_ROOT)
            if root not in sys.path:
                sys.path.insert(0, root)
            from src.caption_generator import CaptionGenerator  # noqa: E402

            self._generator = CaptionGenerator(self.cfg.llm_model_path)

    def generate(self, image_path: str, prompt_text: str, max_tokens: int):
        self._load()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        return self._generator.generate(messages, max_new_tokens=max_tokens)


class _VllmEngine:
    """复用 sam3 的客户端连接 vLLM OpenAI 兼容服务。"""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._send = None

    def _load(self):
        if self._send is None:
            sam3_pkg_dir = REPO_ROOT / "sam3"
            if str(sam3_pkg_dir) not in sys.path:
                sys.path.insert(0, str(sam3_pkg_dir))
            from sam3.agent.client_llm import send_generate_request  # noqa: E402

            self._send = send_generate_request

    def generate(self, image_path: str, prompt_text: str, max_tokens: int):
        self._load()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        return self._send(
            messages,
            server_url=self.cfg.llm_server_url,
            model=self.cfg.llm_model,
            api_key=self.cfg.llm_api_key,
            max_tokens=max_tokens,
        )


# ---------------------------------------------------------------------------
# Prompt 构造与解析
# ---------------------------------------------------------------------------
DEFAULT_CRITIC_TEMPLATE = (
    "请仔细观察这张图片。下面描述了一个物体及其所在位置/姿态，"
    "请判断：该物体在图片中是否真实存在？\n"
    "\n"
    "[待判定的物体描述]\n{entity}\n"
    "\n"
    "注意：请只基于图片中实际可见的内容判断，不要凭空猜测；"
    "若描述中同时含有多个断言（例如某个乘员正在做某动作），"
    "请以「主体物体/人物是否真实出现在图中」为准。\n"
    "\n"
    "请直接输出一个 0 到 1 之间的连续数值作为置信度，"
    "表示你认为「该物体真实存在」的可能性，并保留两位小数（例如 0.93、0.50、1.00）。\n"
    "\n"
    "只输出数值本身，不要输出其它任何内容。"
)


def load_critic_template(cfg: Config) -> str:
    """从 txt 文件读取判定 prompt 模板；未配置时退回内置默认。

    模板支持占位符：
      {entity}  实体的 position + caption 描述（与 sam3 拼接方式一致）
    """
    if cfg.prompt_file and os.path.exists(cfg.prompt_file):
        with open(cfg.prompt_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    return DEFAULT_CRITIC_TEMPLATE


def render_critic_prompt(template: str, entity_text: str) -> str:
    """把模板中的占位符替换为实体描述，得到最终发送给 MLLM 的文本。"""
    text = template.replace("{entity}", entity_text)
    return text.strip()


def round2(value: float) -> float:
    """保留两位小数（正常舍入），并夹在 [0,1]。"""
    value = max(0.0, min(1.0, value))
    return round(value, 2)


def parse_confidence(raw_text: Optional[str]) -> Optional[float]:
    """从 MLLM 原始回复中解析出连续置信度（0~1，两位小数）。

    支持模型直接输出 0~1（如 0.93）或百分比 0~100（如 93%）。解析失败返回 None。
    """
    if not raw_text:
        return None

    text = raw_text.strip()

    # 处理百分比形式（如 93%、0.93）
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    if m:
        val = float(m.group(1)) / 100.0
        return round2(val)

    # 取文本中第一个数值
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    if m:
        val = float(m.group(1))
        if val <= 1.0:
            return round2(val)  # 0~1 置信度
        return round2(val / 100.0)  # 0~100 视为百分比

    return None


# ---------------------------------------------------------------------------
# 单实体判定
# ---------------------------------------------------------------------------
def run_critic_for_entity(
    sample: Dict[str, Any],
    entity: Dict[str, Any],
    entity_index: int,
    cfg: Config,
    template: str,
    engine,
) -> Dict[str, Any]:
    image_path = sample["image_path"]
    entity_text = get_entity_prompt(entity)

    if not entity_text:
        return {
            "confidence": None,
            "skipped": True,
            "reason": "empty_prompt",
        }

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    prompt = render_critic_prompt(template, entity_text)

    if cfg.debug:
        print(f"\n>>> [critic] prompt:\n{prompt}")

    critic_text = engine.generate(
        image_path=image_path,
        prompt_text=prompt,
        max_tokens=cfg.max_tokens,
    )
    confidence = parse_confidence(critic_text)

    return {
        "confidence": confidence,
        "critic_text": critic_text,
    }


def process_entities(
    sample: Dict[str, Any],
    entity_type: str,
    cfg: Config,
    template: str,
    engine,
) -> None:
    entities = sample.get("captions", {}).get(entity_type, [])
    if cfg.max_entities_per_sample is not None:
        entities = entities[: cfg.max_entities_per_sample]

    for entity_index, entity in enumerate(entities):
        try:
            result = run_critic_for_entity(
                sample=sample,
                entity=entity,
                entity_index=entity_index,
                cfg=cfg,
                template=template,
                engine=engine,
            )
            entity["confidence"] = result["confidence"]
            entity.pop("error", None)

            conf_str = (
                f"{result['confidence']:.2f}"
                if result["confidence"] is not None
                else "None"
            )
            print(
                f"[done] {sample.get('image_id')} {entity_type}[{entity_index}] "
                f"confidence={conf_str}"
            )
        except Exception as exc:
            entity["confidence"] = None
            entity["error"] = str(exc)
            print(
                f"[error] {sample.get('image_id')} {entity_type}[{entity_index}] "
                f"{exc}"
            )


def main() -> None:
    args = parse_args()
    cfg = Config(load_yaml_config(args.config))

    # prompt 文件相对路径按配置文件所在目录解析
    if cfg.prompt_file and not os.path.isabs(cfg.prompt_file):
        cfg.prompt_file = os.path.join(os.path.dirname(args.config), cfg.prompt_file)
    template = load_critic_template(cfg)
    if cfg.debug:
        print(f"\n>>> [critic] prompt 模板:\n{template}")

    captions_data = load_json(cfg.input_json)
    if not isinstance(captions_data, list):
        raise ValueError("输入 JSON 必须是 list 格式。")

    print(f"使用 MLLM 后端: {cfg.llm_backend}")
    engine = build_engine(cfg)

    samples = captions_data[: cfg.limit] if cfg.limit is not None else captions_data
    total_samples = len(samples)

    for sample_index, sample in enumerate(samples, start=1):
        print(
            f"\n===== Critic sample {sample_index}/{total_samples}: "
            f"{sample.get('image_id', 'unknown')} ====="
        )
        process_entities(
            sample=sample,
            entity_type="occupants",
            cfg=cfg,
            template=template,
            engine=engine,
        )
        process_entities(
            sample=sample,
            entity_type="items",
            cfg=cfg,
            template=template,
            engine=engine,
        )
        dump_json(captions_data, cfg.output_json)
        print(f"已写入: {cfg.output_json}")

    print(f"\n全部完成，输出文件: {cfg.output_json}")


if __name__ == "__main__":
    main()
