import os
from PIL import Image
import pillow_avif

# input folder containing images
input_folder = "input_images"

# output folder for AVIF images
output_folder = "output_avif"

os.makedirs(output_folder, exist_ok=True)

# compression quality (0–100)
quality = 65

for file in os.listdir(input_folder):
    if file.lower().endswith((".png", ".jpg", ".jpeg")):
        input_path = os.path.join(input_folder, file)

        # remove extension and replace with avif
        output_file = os.path.splitext(file)[0] + ".avif"
        output_path = os.path.join(output_folder, output_file)

        with Image.open(input_path) as img:
            img.save(
                output_path,
                format="AVIF",
                quality=quality,
                speed=6
            )

        print(f"Compressed: {file} → {output_file}")

print("All images converted to AVIF successfully.")