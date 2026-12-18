import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# =========================
# Configuration
# =========================

IMAGE_PATH = "DATA/DEMO/3.png"
PROMPT = "cup"

CHECKPOINT_PATH = "/home/linzecheng/model/SAM3/sam3.pt"
SAVE_PATH = "/home/linzecheng/Project_HUAWEI/sam3-main/sam3"


# =========================
# 1. Load local SAM3 model
# =========================

model = build_sam3_image_model(
    checkpoint_path=CHECKPOINT_PATH,
    load_from_HF=False,
)

processor = Sam3Processor(model)


# =========================
# 2. Load image
# =========================

image = Image.open(IMAGE_PATH).convert("RGB")
image_np = np.array(image)


# =========================
# 3. Inference
# =========================

with torch.autocast(
    device_type="cuda",
    dtype=torch.bfloat16,
):
    inference_state = processor.set_image(image)

    output = processor.set_text_prompt(
        state=inference_state,
        prompt=PROMPT,
    )


# =========================
# 4. Get results
# =========================

masks = output["masks"]
boxes = output["boxes"]
scores = output["scores"]

print("检测到目标数量:", len(scores))


# =========================
# 5. Visualize results
# =========================

fig, ax = plt.subplots(figsize=(12, 8))

ax.imshow(image_np)

for i in range(len(scores)):

    # -------------------------
    # Mask
    # -------------------------

    mask = masks[i]

    if torch.is_tensor(mask):
        mask = mask.detach().cpu().numpy()

    mask = np.squeeze(mask)

    ax.imshow(
        np.ma.masked_where(
            ~mask.astype(bool),
            mask,
        ),
        alpha=0.5,
    )

    # -------------------------
    # Bounding box
    # -------------------------

    box = boxes[i]

    if torch.is_tensor(box):
        box = box.detach().cpu().numpy()

    x1, y1, x2, y2 = box

    rect = plt.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        fill=False,
        linewidth=2,
    )

    ax.add_patch(rect)

    # -------------------------
    # Score
    # -------------------------

    ax.text(
        x1,
        y1,
        f"{PROMPT}: {scores[i].item():.3f}",
        fontsize=10,
        backgroundcolor="white",
    )


ax.axis("off")
plt.tight_layout()


# =========================
# 6. Save result
# =========================

plt.savefig(
    SAVE_PATH,
    bbox_inches="tight",
    pad_inches=0,
    dpi=200,
)

plt.close()

print("结果已保存到:", SAVE_PATH)