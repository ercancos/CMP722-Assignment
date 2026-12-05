"""Evaluate an explicit checkpoint; official val2014 is the final held-out split."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.coco_multilabel import COCOMultiLabelDataset
from src.datasets.transforms import supervised_transforms
from src.evaluation.metrics import multilabel_metrics, save_metrics
from src.models.resnet import build_resnet50
from src.training.trainer import require_cuda, resolve_path, downstream_protocol_metadata
from src.utils.checkpoint import load_checkpoint
from src.utils.seed import seed_everything, seed_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Trusted project best.pt checkpoint")
    parser.add_argument("--split", choices=("heldout", "internal_val"), default="heldout")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--output-prefix", help="Default outputs/metrics/<run>_<split>")
    parser.add_argument("--max-steps", type=int, help="Partial diagnostic only; never a final result")
    args = parser.parse_args()
    checkpoint_path = resolve_path(args.checkpoint)
    checkpoint = load_checkpoint(checkpoint_path)
    if checkpoint.get("experiment") == "simclr":
        raise ValueError("Evaluate a downstream classifier after SSL fine-tuning, not its projection head")
    config = checkpoint["config"]
    seed_everything(config["seed"], deterministic=config["deterministic"])
    processed = resolve_path(config["data"]["processed_root"])
    categories_path = processed / "categories.json"
    category_hash = hashlib.sha256(categories_path.read_bytes()).hexdigest()
    if checkpoint["manifest_sha256"].get("categories.json") != category_hash:
        raise ValueError("Category mapping changed since training")
    categories = json.loads(categories_path.read_text(encoding="utf-8"))
    category_list = categories["categories"]
    names = [item["name"] for item in sorted(category_list, key=lambda item: item["index"])]
    manifest_path = processed / f"{args.split}.json"
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if (args.split == "internal_val" and
            checkpoint["manifest_sha256"].get("internal_val.json") != manifest_hash):
        raise ValueError("Internal-validation manifest changed since training")
    dataset = COCOMultiLabelDataset(manifest_path,
        resolve_path(config["data"]["raw_root"]),
        supervised_transforms(config["data"]["image_size"], train=False,
                              preprocessing=config["data"].get("preprocessing")))
    batch_size = args.batch_size if args.batch_size is not None else config["data"]["batch_size"]
    workers = args.num_workers if args.num_workers is not None else config["data"]["num_workers"]
    if batch_size < 1 or workers < 0 or (args.max_steps is not None and args.max_steps < 1):
        raise ValueError("batch-size and max-steps must be positive; num-workers must be nonnegative")
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=False,
                        pin_memory=True, worker_init_fn=seed_worker,
                        generator=torch.Generator().manual_seed(config["seed"]))
    expected_partial = args.max_steps is not None and args.max_steps < len(loader)
    suffix = "_partial" if expected_partial else ""
    prefix = resolve_path(args.output_prefix) if args.output_prefix else (
        resolve_path(config["output"]["metrics_root"]) / f"{config['run_name']}_{args.split}{suffix}")
    expected_paths = (prefix.with_suffix(".json"), prefix.with_suffix(".csv"),
                      prefix.with_name(prefix.name + "_summary").with_suffix(".csv"))
    if len(set(expected_paths)) != len(expected_paths):
        raise ValueError("Output prefix produces overlapping metric filenames; use a name without a suffix")
    existing = [str(path) for path in expected_paths if path.exists()]
    if existing:
        raise FileExistsError("Evaluation output already exists; choose a new --output-prefix: " + ", ".join(existing))
    device = require_cuda()
    model = build_resnet50(num_classes=80, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    targets, probabilities = [], []
    with torch.inference_mode():
        for step, (images, target) in enumerate(tqdm(loader, desc=args.split)):
            if args.max_steps is not None and step >= args.max_steps:
                break
            # Full-precision inference gives a consistent metric protocol for all methods.
            logits = model(images.to(device, non_blocking=True))
            probabilities.append(logits.sigmoid().cpu().numpy())
            targets.append(target.numpy())
    if not targets:
        raise ValueError("No evaluation images were loaded")
    metrics = multilabel_metrics(np.concatenate(targets), np.concatenate(probabilities),
                                threshold=config["evaluation"]["threshold"], class_names=names)
    metadata_path = resolve_path(config["output"]["log_root"]) / config["run_name"] / "run_metadata.json"
    run_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    metrics.update({"experiment": checkpoint["experiment"], "run_name": config["run_name"],
                    "split": args.split, "checkpoint": str(checkpoint_path),
                    "partial": metrics["num_images"] != len(dataset),
                    "trained_epochs": checkpoint["epoch"] + 1,
                    "training_seconds": run_metadata.get("training_seconds", checkpoint["training_seconds"]),
                    "selected_checkpoint_training_seconds": checkpoint["training_seconds"],
                    "pretraining_cost": checkpoint.get("pretraining_cost"),
                    "imagenet_pretraining_cost": checkpoint.get("imagenet_pretraining_cost"),
                    "initialization_seconds": checkpoint.get("initialization_seconds"),
                    "evaluation_manifest_sha256": manifest_hash,
                    "training_manifest_sha256": checkpoint["manifest_sha256"],
                    "training_subset_sha256": checkpoint["training_subset_sha256"],
                    "image_size": config["data"]["image_size"]})
    for key in ("selection", "selection_metric", "selection_mode", "selection_value",
                "best_metric", "best_epoch", "best_value"):
        if key in checkpoint:
            metrics[key] = checkpoint[key]
    metrics.update(downstream_protocol_metadata(config))
    if "diagnostic" in checkpoint or "diagnostic" in config["training"]:
        metrics["diagnostic"] = bool(checkpoint.get("diagnostic", config["training"].get("diagnostic")))
    if metrics["partial"] != expected_partial:
        raise RuntimeError("Evaluation count does not match the planned output scope")
    paths = save_metrics(metrics, prefix)
    print(json.dumps({key: metrics[key] for key in ("num_images", "micro_f1", "macro_f1", "map", "partial")}, indent=2))
    print("Saved:", ", ".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
