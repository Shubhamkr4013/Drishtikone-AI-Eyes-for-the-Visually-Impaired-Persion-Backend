# depth_utils.py

import torch
import cv2
import numpy as np
from PIL import Image
import os

# Path to local MiDaS checkpoint
CHECKPOINT_PATH = os.path.expanduser(
    r"C:\Users\shubh\.cache\torch\hub\checkpoints\dpt_large_384.pt"
)  # <-- Change <YourUsername> to your Windows username

def load_midas_model():
    model_type = "DPT_Large"

    # Load MiDaS model from local checkpoint
    midas = torch.hub.load(
        "intel-isl/MiDaS", model_type
    )
    
    # Load local weights if available
    if os.path.exists(CHECKPOINT_PATH):
        print(f"✅ Loading MiDaS weights from {CHECKPOINT_PATH}")
        state_dict = torch.load(CHECKPOINT_PATH, map_location=torch.device("cpu"))
        midas.load_state_dict(state_dict)
    else:
        print("⚠ Local checkpoint not found, will try to download via TorchHub.")

    midas.eval()
    transform = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform
    return midas, transform


midas_model, midas_transform = load_midas_model()


def estimate_depth(image):
    """
    Estimate depth from a BGR image (OpenCV format) and return
    a normalized depth map in meters.
    """
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    input_image = Image.fromarray(img_rgb)
    input_tensor = midas_transform(input_image).unsqueeze(0)

    with torch.no_grad():
        prediction = midas_model(input_tensor)

    prediction = torch.nn.functional.interpolate(
        prediction.unsqueeze(1),
        size=image.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze()

    depth_map = prediction.cpu().numpy()

    # Normalize approx. between 0.5m and 5.0m
    normalized = cv2.normalize(depth_map, None, 0.5, 5.0, cv2.NORM_MINMAX)
    return normalized