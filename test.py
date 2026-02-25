import os
import pandas as pd
from PIL import Image

# Load CSV
df = pd.read_csv('anotherCvDataset/valid/_annotations.csv')

# Input image folder
image_dir = "anotherCvDataset/train"   # change if needed

# Output dataset folder
output_dir = 'mnt1/data/train'
os.makedirs(output_dir, exist_ok=True)

for _, row in df.iterrows():
    img_path = os.path.join(image_dir, row['filename'])
    label = row['class']

    # Create label folder if needed
    label_dir = os.path.join(output_dir, label)
    os.makedirs(label_dir, exist_ok=True)

    try:
        img = Image.open(img_path)

        # crop bounding box
        crop = img.crop((row['xmin'], row['ymin'], row['xmax'], row['ymax']))

        # save
        save_path = os.path.join(label_dir, row['filename'])
        crop.save(save_path)

    except Exception as e:
        print("Error:", img_path, e)

print("Done! Cropped dataset saved to:", output_dir)
