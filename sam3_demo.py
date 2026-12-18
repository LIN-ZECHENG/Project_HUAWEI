# ============================================================
# 0. Environment & Basic Configuration
# ============================================================

import os
import sys
import argparse
from functools import partial

import torch
import yaml

try:
    from IPython.display import display, Image
    HAS_IPYTHON = True
except ImportError:
    HAS_IPYTHON = False


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Demo SAM3 Inference")
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam3_demo.yaml"),
        help="Path to YAML configuration file",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # -------------------------
    # CUDA configuration
    # -------------------------
    cuda_cfg = cfg.get("cuda", {})
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_cfg.get("visible_devices", "0"))

    project_root = os.path.dirname(os.path.abspath(__file__))
    sam3_root = os.path.join(project_root, "sam3")
    if os.path.isdir(sam3_root) and sam3_root not in sys.path:
        sys.path.insert(0, sam3_root)
    os.chdir(project_root)

    # Enable TF32 for Ampere GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Use bfloat16 for inference
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()

    # Enable inference mode
    torch.inference_mode().__enter__()


    # ============================================================
    # 1. SAM3 Configuration
    # ============================================================

    import sam3

    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor


    # -------------------------
    # Model checkpoint
    # -------------------------

    sam3_cfg = cfg.get("sam3", {})
    CHECKPOINT_PATH = sam3_cfg.get("checkpoint_path", "/home/linzecheng/model/SAM3/sam3.pt")


    # ============================================================
    # 2. Load SAM3 Model
    # ============================================================

    model = build_sam3_image_model(
        checkpoint_path=CHECKPOINT_PATH,
        load_from_HF=sam3_cfg.get("load_from_hf", False),
    )

    processor = Sam3Processor(
        model,
        confidence_threshold=sam3_cfg.get("confidence_threshold", 0.5),
    )


    # ============================================================
    # 3. LLM Configuration
    # ============================================================

    llm_cfg = cfg.get("llm", {})
    model_name = llm_cfg.get("model_name", "qwen3_vl_8b_instruct")

    LLM_CONFIGS = llm_cfg.get("configs", {
        "qwen3_vl_8b_instruct": {
            "provider": "vllm",
            "model": "Qwen3-VL-8B-Instruct",
        },
    })

    LLM_API_KEY = llm_cfg.get("api_key", "DUMMY_API_KEY")

    llm_config = LLM_CONFIGS.get(model_name, {})
    llm_config["api_key"] = LLM_API_KEY
    llm_config["name"] = model_name


    # ============================================================
    # 4. LLM Server Configuration
    # ============================================================

    server_cfg = cfg.get("llm_server", {})
    if llm_config.get("provider") == "vllm":
        LLM_SERVER_URL = server_cfg.get("vllm_url", "http://127.0.0.1:8001/v1")
    else:
        LLM_SERVER_URL = llm_config.get("base_url", server_cfg.get("default_url", ""))


    # ============================================================
    # 5. Import SAM3 Agent Components
    # ============================================================

    from sam3.agent.client_llm import (
        send_generate_request as send_generate_request_orig,
    )

    from sam3.agent.client_sam3 import (
        call_sam_service as call_sam_service_orig,
    )

    from sam3.agent.inference import (
        run_single_image_inference,
    )


    # ============================================================
    # 6. Bind LLM / SAM3 Services
    # ============================================================

    send_generate_request = partial(
        send_generate_request_orig,
        server_url=LLM_SERVER_URL,
        model=llm_config.get("model", ""),
        api_key=llm_config.get("api_key", ""),
    )

    call_sam_service = partial(
        call_sam_service_orig,
        sam3_processor=processor,
    )


    # ============================================================
    # 7. Inference Input
    # ============================================================

    inference_cfg = cfg.get("inference", {})
    image = inference_cfg.get("image", "")
    prompt = inference_cfg.get("prompt", "")
    debug = inference_cfg.get("debug", True)
    output_dir = inference_cfg.get("output_dir", os.path.join(project_root, "agent_output"))


    # ============================================================
    # 8. Run Inference
    # ============================================================

    output_image_path = run_single_image_inference(
        image,
        prompt,
        llm_config,
        send_generate_request,
        call_sam_service,
        debug=debug,
        output_dir=output_dir,
    )


    # ============================================================
    # 9. Display Result
    # ============================================================

    if output_image_path is not None and HAS_IPYTHON:
        display(Image(filename=output_image_path))
    elif output_image_path is not None:
        print(f"Result image saved to: {output_image_path}")


if __name__ == "__main__":
    main()
