"""Classification mAP uses image-level scores, with no boxes or IoU matching."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def multilabel_metrics(targets, probabilities, threshold=0.5, class_names=None):
    """Compute F1 at a fixed threshold and threshold-free average precision.

    Zero-positive classes receive F1=0, AP=None and are excluded from mAP.
    Macro F1 includes every class. Use the same convention in every experiment.
    The default threshold is fixed before training, never fitted on held-out data.
    """
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 2 or targets.shape != probabilities.shape or not targets.size:
        raise ValueError("Targets and probabilities must have matching nonempty N x C shapes")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("Targets must be binary multi-label indicators")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Expected finite sigmoid probabilities in [0, 1]")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    num_classes = targets.shape[1]
    names = list(class_names) if class_names is not None else [str(i) for i in range(num_classes)]
    if len(names) != num_classes:
        raise ValueError("class_names length does not match targets")
    predictions = probabilities >= threshold
    per_f1 = f1_score(targets, predictions, average=None, zero_division=0)
    supports = targets.sum(axis=0)
    per_class = []
    valid_ap = []
    for index, name in enumerate(names):
        ap = None
        if supports[index] > 0:
            ap = float(average_precision_score(targets[:, index], probabilities[:, index]))
            valid_ap.append(ap)
        per_class.append({
            "index": index, "name": name, "support": int(supports[index]),
            "f1": float(per_f1[index]), "average_precision": ap,
        })
    return {
        "num_images": int(targets.shape[0]), "num_classes": num_classes,
        "threshold": float(threshold),
        "micro_f1": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "map": float(np.mean(valid_ap)) if valid_ap else None,
        "map_num_classes": len(valid_ap),
        "metric_type": "image_level_multilabel_classification",
        "per_class": per_class,
    }


def save_metrics(metrics, output_prefix):
    """Write JSON, per-class CSV, and scalar summary CSV next to one another."""
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    csv_path = prefix.with_suffix(".csv")
    summary_path = prefix.with_name(prefix.name + "_summary").with_suffix(".csv")
    json_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = metrics["per_class"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "name", "support", "f1", "average_precision"])
        writer.writeheader()
        writer.writerows(rows)
    scalar = {key: value for key, value in metrics.items() if not isinstance(value, (list, dict))}
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scalar))
        writer.writeheader()
        writer.writerow(scalar)
    return json_path, csv_path, summary_path
