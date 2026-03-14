# Image Upscale + Background Removal + AVIF Pipeline

A practical Windows-friendly pipeline for batch image processing built on Real-ESRGAN and rembg.

This project does three core things:

1. Upscales images with Real-ESRGAN.
2. Removes background with rembg.
3. Saves final outputs as AVIF for better compression.

It also includes a lightweight AVIF-only compressor script.

---

## 1) What This Project Does

Main script: pipeline.py

Flow per image:

1. Read image from input_images.
2. Keep only files with frame numbers and process only even-numbered frames.
3. Upscale using Real-ESRGAN x4 model.
4. Remove background with rembg.
5. Save as AVIF into output_frames.

Second script: compress.py

1. Read images from input_images.
2. Convert and compress directly to AVIF.
3. Save into output_avif.

---

## 2) Project Layout

```text
project/
  pipeline.py
  compress.py
  requirements.txt
  input_images/
  output_frames/        (created automatically by pipeline.py)
  output_avif/          (created automatically by compress.py)
  Real-ESRGAN/          (local dependency source)
    weights/
      RealESRGAN_x4plus.pth
```

---

## 3) How The Pipeline Works (Detailed)

### Frame Selection Logic

The script expects filenames containing numbers, for example:

- frame_0001.png
- image_0020.jpg

It extracts the first number found in each filename and only processes frames where:

- frame_number % 2 == 0

That means odd-numbered frames are skipped by design.

### Upscaling Stage

- Model architecture: RRDBNet
- Upscale factor: 4
- Precision: FP16 on CUDA, FP32 on CPU

If model file is missing, pipeline.py auto-downloads:

- RealESRGAN_x4plus.pth

into:

- Real-ESRGAN/weights/

### Background Removal Stage

Background removal is handled by rembg using a session created by new_session().

On first run, rembg may download its required model files automatically.

### Output Encoding Stage

Final image is saved as AVIF using pillow-avif-plugin.

Default settings in pipeline.py:

- AVIF quality: 65
- AVIF speed: 6

Output format:

- frame_XXXX.avif

---

## 4) Requirements

- Windows PowerShell (recommended)
- Python 3.10+ (3.11 also fine)
- A virtual environment (recommended)
- Optional GPU with CUDA for faster upscaling

---

## 5) Installation

### Step 1: Open project folder

```powershell
cd D:\project
```

### Step 2: Create virtual environment (if not already created)

```powershell
python -m venv .venv
```

### Step 3: Activate virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

Important notes:

- requirements.txt installs local Real-ESRGAN package from ./Real-ESRGAN.
- It also installs rembg, onnxruntime, and pillow-avif-plugin.

---

## 6) How To Run

### A) Full processing pipeline (upscale + remove background + AVIF)

```powershell
python pipeline.py
```

Input folder:

- input_images/

Output folder:

- output_frames/

### B) AVIF compression only

```powershell
python compress.py
```

Input folder:

- input_images/

Output folder:

- output_avif/

---

## 7) Configuration

You can edit these constants in pipeline.py:

- INPUT_FOLDER
- OUTPUT_FOLDER
- UPSCALE_FACTOR
- AVIF_QUALITY
- MODEL_PATH
- MODEL_URL

In compress.py you can edit:

- input_folder
- output_folder
- quality

---

## 8) Performance Tips

- GPU available: Real-ESRGAN uses half precision for speed.
- CPU-only mode works but will be slower.
- AVIF encoding can be CPU intensive; lower quality or increase speed value for faster output.

---

## 9) Common Issues

### Issue: ModuleNotFoundError

Fix:

1. Ensure virtual environment is active.
2. Reinstall dependencies:

```powershell
pip install -r requirements.txt
```

### Issue: No images processed

Causes:

- input_images folder is empty.
- Filenames do not contain numeric frame index.
- Only odd-numbered frames exist.

### Issue: Slow first run

Cause:

- Model downloads for Real-ESRGAN and/or rembg are happening.

### Issue: AVIF save error

Fix:

- Reinstall pillow-avif-plugin inside the active environment.

```powershell
pip install --force-reinstall pillow-avif-plugin
```

---

## 10) Example Workflow

1. Put JPG/PNG frames in input_images.
2. Run pipeline.py.
3. Collect background-removed AVIF files from output_frames.
4. If needed, run compress.py for direct AVIF conversion flow.

---

## 11) Credits

- Real-ESRGAN: xinntao/Real-ESRGAN
- rembg
- Pillow and pillow-avif-plugin
- OpenCV and PyTorch ecosystem

---

## 12) Quick Commands

```powershell
cd D:\project
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python pipeline.py
```
