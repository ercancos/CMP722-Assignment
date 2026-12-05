"""Plot measured downstream classification results; never invent missing runs."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.training.trainer import resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", help="JSON files produced by evaluate.py")
    parser.add_argument("--output-dir", default="outputs/figures")
    args = parser.parse_args()
    output = resolve_path(args.output_dir)
    if any((output / name).exists() for name in ("comparison.csv", "comparison.png")):
        raise FileExistsError("Comparison output already exists; choose a new --output-dir")
    results = [json.loads(resolve_path(path).read_text(encoding="utf-8")) for path in args.metrics]
    if len({item["run_name"] for item in results}) != len(results):
        raise ValueError("Each comparison input must have a distinct run_name")
    if any(item.get("partial") or item.get("diagnostic") or
           item.get("downstream_protocol", {}).get("training", {}).get("diagnostic")
           for item in results):
        raise ValueError("Diagnostic or partial smoke-test metrics cannot be included in research comparison plots")
    if any(not item.get("downstream_protocol_sha256") for item in results):
        raise ValueError("Missing downstream protocol metadata; rerun evaluate.py for these checkpoints")
    keys = ("split", "threshold", "num_images", "evaluation_manifest_sha256", "image_size",
            "training_subset_sha256", "downstream_protocol_sha256")
    for key in keys:
        if len({str(item[key]) for item in results}) != 1:
            raise ValueError(f"Results differ in {key}; comparison requires identical evaluation conditions")
    for key in ("train.json", "internal_val.json", "categories.json"):
        if len({item["training_manifest_sha256"].get(key) for item in results}) != 1:
            raise ValueError(f"Results use different training manifests: {key}")
    rows = [{"experiment": item["experiment"], "run_name": item["run_name"],
             **{metric: item[metric] for metric in ("micro_f1", "macro_f1", "map", "training_seconds")},
             "ssl_pretraining_seconds": (item.get("pretraining_cost") or {}).get("seconds"),
             "local_training_seconds": item["training_seconds"] +
                 (item.get("pretraining_cost") or {}).get("seconds", 0.0),
             "imagenet_pretraining_cost": item.get("imagenet_pretraining_cost")}
            for item in results]
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).set_index("run_name")
    frame.to_csv(output / "comparison.csv")
    ax = frame[["micro_f1", "macro_f1", "map"]].plot.bar(figsize=(10, 5), ylim=(0, 1), rot=15)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_title("MS COCO 2014 image-level multi-label classification")
    ax.legend(["Micro F1", "Macro F1", "Classification mAP"])
    ax.figure.tight_layout()
    ax.figure.savefig(output / "comparison.png", dpi=160)
    plt.close(ax.figure)
    print(f"Saved {output / 'comparison.csv'} and {output / 'comparison.png'}")


if __name__ == "__main__":
    main()
