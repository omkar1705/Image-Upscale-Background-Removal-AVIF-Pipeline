import os
import re
import sys
import cv2
import torch
import numpy as np
from PIL import Image
from rembg import remove, new_session
from tqdm import tqdm

# Fix for torchvision compatibility
try:
    import torchvision.transforms._functional_tensor as _tv_functional_tensor
    sys.modules.setdefault("torchvision.transforms.functional_tensor", _tv_functional_tensor)
except Exception:
    pass

from basicsr.archs.rrdbnet_arch import RRDBNet
from basicsr.utils.download_util import load_file_from_url
from realesrgan import RealESRGANer
import pillow_avif


# ---------------- SETTINGS ----------------

INPUT_FOLDER = "input_images"
OUTPUT_FOLDER = "output_frames"

MODEL_PATH = "Real-ESRGAN/weights/RealESRGAN_x4plus.pth"
MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

UPSCALE_FACTOR = 4
AVIF_QUALITY = 65

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ---------------- UTIL ----------------

def extract_frame_number(filename):
    nums = re.findall(r"\d+", filename)
    return int(nums[0]) if nums else None


# ---------------- LOAD MODEL ----------------

print("Loading RealESRGAN model...")

if not os.path.isfile(MODEL_PATH):
    model_dir = os.path.dirname(MODEL_PATH)
    os.makedirs(model_dir, exist_ok=True)
    MODEL_PATH = load_file_from_url(MODEL_URL, model_dir=model_dir)

use_half = torch.cuda.is_available()

model = RRDBNet(
    num_in_ch=3,
    num_out_ch=3,
    num_feat=64,
    num_block=23,
    num_grow_ch=32,
    scale=UPSCALE_FACTOR,
)

upsampler = RealESRGANer(
    scale=UPSCALE_FACTOR,
    model_path=MODEL_PATH,
    model=model,
    tile=0,
    tile_pad=10,
    pre_pad=0,
    half=use_half,
)

print("RealESRGAN loaded")


# ---------------- REMBG SESSION ----------------

print("Loading background removal model...")
session = new_session()
print("rembg model ready")


# ---------------- GET FRAMES ----------------

files = sorted(os.listdir(INPUT_FOLDER))
frames = []

for file in files:
    if not file.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    frame_number = extract_frame_number(file)
    if frame_number is None:
        continue

    # use only even frames
    if frame_number % 2 != 0:
        continue

    frames.append((file, frame_number))

print(f"Frames to process: {len(frames)}")


# ---------------- PROCESS PIPELINE ----------------

for file, frame_number in tqdm(frames, desc="Processing frames"):

    input_path = os.path.join(INPUT_FOLDER, file)

    # LOAD IMAGE
    img = cv2.imread(input_path)

    if img is None:
        print(f"Skipping {file}")
        continue

    # UPSCALE
    upscaled_bgr, _ = upsampler.enhance(img, outscale=UPSCALE_FACTOR)

    # convert BGR → RGB
    upscaled_rgb = cv2.cvtColor(upscaled_bgr, cv2.COLOR_BGR2RGB)

    # REMOVE BACKGROUND
    no_bg_np = remove(upscaled_rgb, session=session)

    # convert to PIL
    no_bg = Image.fromarray(no_bg_np)

    # SAVE AS AVIF
    output_name = f"frame_{frame_number:04d}.avif"
    output_path = os.path.join(OUTPUT_FOLDER, output_name)

    no_bg.save(
        output_path,
        format="AVIF",
        quality=AVIF_QUALITY,
        speed=6
    )

print("Pipeline finished successfully!")