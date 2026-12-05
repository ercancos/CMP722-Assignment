"""Load prepared manifests; instance bounding boxes are deliberately unused."""

import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


def _records(manifest_path, subset_size=None, seed=42):
    with Path(manifest_path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload["images"]
    if subset_size is not None:
        if subset_size < 1:
            raise ValueError("subset_size must be positive")
        indices = sorted(random.Random(seed).sample(range(len(records)), min(subset_size, len(records))))
        records = [records[index] for index in indices]
    return records


def _image_path(root, filename):
    root = Path(root).resolve()
    target = (root / filename).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Image path escapes image_root: {filename}")
    return target


class COCOMultiLabelDataset(Dataset):
    """Images and float32 multi-hot targets; unannotated images have zero targets."""

    def __init__(self, manifest_path, image_root, transform=None, num_classes=80,
                 subset_size=None, seed=42):
        self.records = _records(manifest_path, subset_size, seed)
        self.image_root = Path(image_root)
        self.transform = transform
        self.num_classes = num_classes
        for record in self.records:
            if "labels" not in record:
                raise ValueError("Supervised dataset requires labels in the manifest")
            if any(not 0 <= index < num_classes for index in record["labels"]):
                raise ValueError("Manifest contains an invalid category index")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(_image_path(self.image_root, record["file_name"])) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        target = torch.zeros(self.num_classes, dtype=torch.float32)
        target[record["labels"]] = 1.0
        return image, target


class COCOImageDataset(Dataset):
    """Load images from a label-free manifest, without opening annotation files."""

    def __init__(self, manifest_path, image_root, transform=None, subset_size=None, seed=42):
        self.records = _records(manifest_path, subset_size, seed)
        if any("labels" in record for record in self.records):
            raise ValueError("SSL requires the label-free train_images.json manifest")
        self.image_root = Path(image_root)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        with Image.open(_image_path(self.image_root, self.records[index]["file_name"])) as source:
            image = source.convert("RGB")
        return self.transform(image) if self.transform is not None else image
