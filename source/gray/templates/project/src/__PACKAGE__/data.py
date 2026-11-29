"""CSV inputs and image preprocessing shared by training and prediction."""
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} requires CSV columns {sorted(required)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return rows


def split_rows(rows, target_column, num_classes, fraction, seed):
    """Split each class independently, reserving at least one sample per side."""
    if not 0 < fraction < 1:
        raise ValueError("data.validation_size must be between 0 and 1")
    classes = defaultdict(list)
    for row in rows:
        label = int(row[target_column])
        if not 0 <= label < num_classes:
            raise ValueError(f"label {label} is outside [0, {num_classes})")
        classes[label].append(row)
    rng = random.Random(seed)
    train, valid = [], []
    for label, samples in sorted(classes.items()):
        if len(samples) < 2:
            raise ValueError(f"class {label} requires at least two samples")
        rng.shuffle(samples)
        count = max(1, min(len(samples) - 1, round(len(samples) * fraction)))
        valid.extend(samples[:count])
        train.extend(samples[count:])
    return train, valid


class ImageClassificationDataset(Dataset):
    def __init__(self, rows, image_root, image_column, image_size, target_column=None):
        self.rows = rows
        self.image_root = image_root
        self.image_column = image_column
        self.image_size = image_size
        self.target_column = target_column

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = row[self.image_column]
        with Image.open(self.image_root / path) as source:
            image = source.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
            tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        sample = {"image": tensor, "sample_id": row.get("id") or path}
        if self.target_column is not None:
            sample["target"] = int(row[self.target_column])
        return sample
