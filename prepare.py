from pathlib import Path

import torch
from torch.utils.data import random_split


folder = Path("data/Dataset")
classes = ["AnnualCrop", "Forest", "Industrial", "Residential", "SeaLake"]

images = []

for name in classes:
    images += sorted(folder.glob(f"{name}_*.jpg"))

splits = random_split(
    images,
    [0.7, 0.15, 0.15],
    generator=torch.Generator().manual_seed(42)
)

for split, split_images in zip(["train", "val", "test"], splits):
    for image in split_images:
        category = image.stem.split("_")[0]

        target = folder / split / category
        target.mkdir(parents=True, exist_ok=True)

        image.rename(target / image.name)

print("Dataset prepared successfully.")
