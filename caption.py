import argparse
import shutil
from pathlib import Path

import yaml

from src.caption_generator import CaptionGenerator
from src.image_loader import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    prepare_caption_inputs,
)
from src.json_writer import save_json
from src.prompt_builder import build_caption_prompt, load_prompt_text
from src.response_parser import parse_caption_response

PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_path(path_value, base_dir):

    path = Path(path_value).expanduser()

    if not path.is_absolute():

        path = base_dir / path

    return path.resolve()


def _is_relative_to(path, parent):

    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def clear_output_directory(output_dir):
    """Remove previous generated output while keeping the output directory."""

    if not output_dir.exists():
        output_dir.mkdir(parents=True)
        return

    if not output_dir.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: {output_dir}")

    for entry in output_dir.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def load_config(config_path):

    with open(config_path, "r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file) or {}

    config_dir = config_path.parent

    input_config = raw_config.get("input", {})
    model_config = raw_config.get("model", {})
    prompt_config = raw_config.get("prompt", {})
    generation_config = raw_config.get("generation", {})
    output_config = raw_config.get("output", {})

    return {
        "config_path": config_path,
        "input": {
            "image_dir": resolve_path(
                input_config.get("image_dir", "data/input"),
                config_dir
            ),
            "recursive": input_config.get("recursive", True),
            "video_frame_interval_seconds": input_config.get(
                "video_frame_interval_seconds",
                30
            )
        },
        "model": {
            "path": resolve_path(
                model_config.get("path", "model/Qwen3-VL-8B-Instruct"),
                config_dir
            )
        },
        "prompt": {
            "file": resolve_path(
                prompt_config.get("file", "configs/prompt.txt"),
                config_dir
            )
        },
        "generation": {
            "max_new_tokens": generation_config.get("max_new_tokens")
        },
        "output": {
            "json_path": resolve_path(
                output_config.get("json_path", "data/output/captions.json"),
                config_dir
            )
        }
    }


def parse_args():

    parser = argparse.ArgumentParser(
        description="Generate captions for images with a local Qwen3-VL model."
    )
    parser.add_argument(
        "-c",
        "--config",
        default="caption.yaml",
        help="Path to the YAML config file."
    )
    parser.add_argument(
        "-i",
        "--image-dir",
        "--input-path",
        dest="image_dir",
        help="Override the input directory or single media file in caption.yaml."
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Override the output JSON path in caption.yaml."
    )
    parser.add_argument(
        "-p",
        "--prompt-file",
        help="Override the prompt file path in caption.yaml."
    )
    parser.add_argument(
        "-m",
        "--model-path",
        help="Override the local model path in caption.yaml."
    )

    return parser.parse_args()


def validate_config(config):

    image_dir = config["input"]["image_dir"]
    model_path = config["model"]["path"]
    prompt_file = config["prompt"]["file"]
    video_frame_interval_seconds = config["input"]["video_frame_interval_seconds"]
    max_new_tokens = config["generation"]["max_new_tokens"]

    if not image_dir.exists():
        raise FileNotFoundError(f"Input path does not exist: {image_dir}")

    if image_dir.is_file() and image_dir.suffix.lower() not in (
        IMAGE_EXTENSIONS + VIDEO_EXTENSIONS
    ):
        raise ValueError(f"Unsupported input file type: {image_dir}")

    if not image_dir.is_dir() and not image_dir.is_file():
        raise ValueError(f"Input path must be a directory or supported media file: {image_dir}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file does not exist: {prompt_file}")

    if video_frame_interval_seconds <= 0:
        raise ValueError(
            "video_frame_interval_seconds must be greater than 0."
        )

    if max_new_tokens is not None and max_new_tokens <= 0:
        raise ValueError(
            "max_new_tokens must be greater than 0 when provided."
        )

    output_dir = config["output"]["json_path"].parent
    if _is_relative_to(image_dir, output_dir):
        raise ValueError(
            "Output directory cannot contain the input path because it would "
            f"be cleared before processing: {output_dir}"
        )


def main():

    args = parse_args()

    config_path = resolve_path(args.config, PROJECT_ROOT)
    config = load_config(config_path)
    config_dir = config_path.parent

    if args.image_dir:
        config["input"]["image_dir"] = resolve_path(
            args.image_dir,
            config_dir
        )

    if args.output:
        config["output"]["json_path"] = resolve_path(
            args.output,
            config_dir
        )

    if args.prompt_file:
        config["prompt"]["file"] = resolve_path(
            args.prompt_file,
            config_dir
        )

    if args.model_path:
        config["model"]["path"] = resolve_path(
            args.model_path,
            config_dir
        )

    validate_config(config)

    prompt_text = load_prompt_text(
        config["prompt"]["file"]
    )
    output_json_path = config["output"]["json_path"]
    clear_output_directory(output_json_path.parent)
    output_image_dir = output_json_path.parent / "img"

    prepared_items = prepare_caption_inputs(
        str(config["input"]["image_dir"]),
        str(output_image_dir),
        recursive=config["input"]["recursive"],
        frame_interval_seconds=config["input"]["video_frame_interval_seconds"]
    )

    if not prepared_items:
        print("No supported images or videos found.")
        return 0

    generator = CaptionGenerator(
        str(config["model"]["path"])
    )

    results = []

    for item in prepared_items:

        prepared_image = item["prepared_image"]

        print("Processing:", prepared_image)

        messages = build_caption_prompt(
            prepared_image,
            prompt_text
        )

        caption = generator.generate(
            messages,
            max_new_tokens=config["generation"]["max_new_tokens"]
        )

        parsed_caption = parse_caption_response(
            prepared_image,
            caption
        )

        results.append(
            parsed_caption
        )




    save_json(
        results,
        output_json_path
    )

    print("Done!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
