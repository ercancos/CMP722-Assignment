"""Convert official COCO instances into deterministic image classification manifests."""

import argparse
import hashlib
import json
import random
from pathlib import Path


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_instances(path, split, expected_categories=None, verify_images=False, raw_root=None):
    with path.open(encoding="utf-8") as handle:
        annotation = json.load(handle)
    categories = sorted(annotation["categories"], key=lambda item: item["id"])
    if len(categories) != 80:
        raise ValueError(f"Expected 80 COCO categories, found {len(categories)} in {path}")
    categories = [{"id": item["id"], "name": item["name"], "index": index}
                  for index, item in enumerate(categories)]
    if expected_categories is not None and categories != expected_categories:
        raise ValueError("Train and held-out category IDs/names differ")
    mapping = {item["id"]: item["index"] for item in categories}
    images = {item["id"]: item for item in annotation["images"]}
    labels = {image_id: set() for image_id in images}
    for instance in annotation["annotations"]:
        # Include iscrowd instances: their category is still present in the image.
        labels[instance["image_id"]].add(mapping[instance["category_id"]])
    records = []
    for image_id in sorted(images):
        filename = f"{split}/{images[image_id]['file_name']}"
        if verify_images and not (raw_root / filename).is_file():
            raise FileNotFoundError(raw_root / filename)
        records.append({"image_id": image_id, "file_name": filename,
                        "labels": sorted(labels[image_id])})
    return categories, records


def prepare(raw_root, output_root, seed=42, val_fraction=0.1, subset_size=None,
            verify_images=True):
    raw_root, output_root = Path(raw_root), Path(output_root)
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between zero and one")
    train_path = raw_root / "annotations/instances_train2014.json"
    heldout_path = raw_root / "annotations/instances_val2014.json"
    categories, records = load_instances(train_path, "train2014", verify_images=verify_images,
                                          raw_root=raw_root)
    shuffled = list(range(len(records)))
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, round(len(records) * val_fraction))
    validation_indices = set(shuffled[:validation_count])
    train_records = [record for index, record in enumerate(records) if index not in validation_indices]
    internal_val = [record for index, record in enumerate(records) if index in validation_indices]
    _, heldout = load_instances(heldout_path, "val2014", expected_categories=categories,
                               verify_images=verify_images, raw_root=raw_root)
    mapping = {str(category["id"]): category["index"] for category in categories}
    mapping_payload = {"categories": categories, "category_id_to_index": mapping,
                       "index_to_category_id": [category["id"] for category in categories]}
    mapping_sha256 = hashlib.sha256(json.dumps(mapping_payload, sort_keys=True).encode()).hexdigest()
    write_json(output_root / "categories.json", mapping_payload)
    common = {"seed": seed, "num_classes": 80, "category_mapping_sha256": mapping_sha256}
    for name, partition in [("train", train_records), ("internal_val", internal_val), ("heldout", heldout)]:
        write_json(output_root / f"{name}.json", {**common, "split": name, "images": partition})
    unlabeled = [{"image_id": item["image_id"], "file_name": item["file_name"]} for item in train_records]
    write_json(output_root / "train_images.json", {"seed": seed, "split": "train", "images": unlabeled})
    if subset_size is not None:
        if not 1 <= subset_size <= len(train_records):
            raise ValueError("subset_size must be positive and no larger than the training partition")
        indices = sorted(random.Random(seed).sample(range(len(train_records)), subset_size))
        write_json(output_root / f"train_subset_{subset_size}.json",
                   {**common, "split": "train_subset", "source_indices": indices,
                    "images": [train_records[index] for index in indices]})
        write_json(output_root / f"train_images_subset_{subset_size}.json",
                   {"seed": seed, "split": "train_subset", "source_indices": indices,
                    "images": [unlabeled[index] for index in indices]})
    metadata = {**common, "validation_fraction": val_fraction, "train2014_total": len(records),
                "train_count": len(train_records), "internal_val_count": len(internal_val),
                "heldout_count": len(heldout), "empty_target_policy": "retain as all-zero 80-vector",
                "crowd_policy": "include category presence", "subset_size": subset_size,
                "image_files_verified": verify_images,
                "empty_targets": {"train": sum(not item["labels"] for item in train_records),
                                  "internal_val": sum(not item["labels"] for item in internal_val),
                                  "heldout": sum(not item["labels"] for item in heldout)}}
    write_json(output_root / "metadata.json", metadata)
    print(json.dumps(metadata, indent=2))
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/coco2014"))
    parser.add_argument("--output-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--subset-size", type=int)
    args = parser.parse_args()
    prepare(args.raw_root, args.output_root, args.seed, args.val_fraction, args.subset_size)


if __name__ == "__main__":
    main()
