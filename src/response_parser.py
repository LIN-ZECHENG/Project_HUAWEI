import json
import re
from pathlib import Path


def parse_caption_response(image_path, response_text):
    if response_text is None:
        response_text = ""

    response_text = response_text.strip()

    # 去掉 Markdown ```json ``` 包裹
    response_text = re.sub(
        r"^```(?:json)?\s*",
        "",
        response_text,
        flags=re.IGNORECASE,
    )

    response_text = re.sub(
        r"\s*```$",
        "",
        response_text,
    )

    # 提取第一个 JSON 对象
    match = re.search(
        r"\{.*\}",
        response_text,
        flags=re.DOTALL,
    )

    if match:
        response_text = match.group(0)

    try:
        parsed_response = json.loads(response_text)

        if not isinstance(parsed_response, dict):
            parsed_response = {}

    except Exception:
        parsed_response = {}

    # 兼容两种格式：
    # 1. {"captions": {"occupants": [...], "items": [...]}}
    # 2. {"occupants": [...], "items": [...]}
    captions = parsed_response.get("captions", parsed_response)

    if not isinstance(captions, dict):
        captions = {}

    occupants = captions.get("occupants", [])
    items = captions.get("items", [])

    if not isinstance(occupants, list):
        occupants = []

    if not isinstance(items, list):
        items = []

    return {
        "image_id": Path(image_path).name,
        "image_path": image_path,
        "captions": {
            "occupants": occupants,
            "items": items,
        },
    }
