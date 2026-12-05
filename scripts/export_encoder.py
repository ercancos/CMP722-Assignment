"""Export a CPU-only SimCLR backbone from a trusted completed checkpoint."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import os
from pathlib import Path
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.resnet import build_resnet50, load_encoder
from src.training.trainer import resolve_path
from src.utils.checkpoint import load_checkpoint


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def export_encoder(checkpoint: Path, output: Path, expected_epoch: int, horizon: int) -> str:
    """Write a verified backbone artifact without replacing any existing file."""
    if checkpoint.name != "last.pt":
        raise ValueError("Use the completed SimCLR run's last.pt")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Encoder destination already exists: {output}")
    digest = _sha256(checkpoint)
    source = load_checkpoint(checkpoint, map_location="cpu")
    if source.get("experiment") != "simclr":
        raise ValueError("Expected a SimCLR training checkpoint")

    completed = source["epoch"] + 1
    training = source["config"]["training"]
    scheduler = source["scheduler"]
    lr = scheduler["_last_lr"]
    if not (completed == expected_epoch and 0 < completed <= horizon
            and training["scheduler"] == "cosine" and training["epochs"] == horizon
            and scheduler["T_max"] == horizon and scheduler["last_epoch"] == completed
            and [group["lr"] for group in source["optimizer"]["param_groups"]] == lr):
        raise ValueError("Completed epoch, configured cosine horizon or saved schedule does not match")

    measurement = source["epoch_measurements"]["training"]
    if not measurement["completed"]:
        raise ValueError("Expected a complete training epoch")
    weights = {key.removeprefix("encoder."): tensor for key, tensor in source["model"].items()
               if key.startswith("encoder.")}
    if not weights or not all(
        isinstance(tensor, torch.Tensor) and torch.isfinite(tensor).all().item()
        for tensor in weights.values()
    ):
        raise ValueError("Missing or nonfinite encoder tensors")

    payload = {
        key: source[key] for key in ("experiment", "config", "manifest_sha256", "transforms",
                                     "source_sha256", "pretraining_protocol",
                                     "pretraining_protocol_sha256", "training_subset_sha256", "epoch")
    }
    payload.update(
        encoder=weights,
        export_selection="checkpoint_epoch",
        source_checkpoint=str(checkpoint),
        source_checkpoint_sha256=digest,
        source_epoch=completed,
        scheduler_horizon=horizon,
        scheduler_learning_rates=lr,
        pretraining_cost={
            "epochs": completed, "seconds": source["training_seconds"],
            "optimizer_steps": source["optimizer_steps"],
            "amp_skipped_updates": source["amp_skipped_updates_total"],
            "eligible_images_per_epoch": source["train_images"],
            "images_per_epoch": measurement["images"], "images_seen": source["images_seen"],
        },
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        saved = load_checkpoint(temporary, map_location="cpu")
        if (saved.keys() != payload.keys()
                or any(saved[key] != value for key, value in payload.items() if key != "encoder")
                or saved["encoder"].keys() != weights.keys()
                or any(not torch.equal(saved["encoder"][key], value) for key, value in weights.items())):
            raise ValueError("Serialized encoder differs from the source checkpoint")

        classifier = build_resnet50(num_classes=80, pretrained=False)
        head = {key: value.detach().clone() for key, value in classifier.fc.state_dict().items()}
        load_encoder(classifier, saved)
        restored = classifier.state_dict()
        if (any(not torch.equal(head[key], value) for key, value in classifier.fc.state_dict().items())
                or any(not torch.equal(restored[key], value) for key, value in weights.items())):
            raise ValueError("Backbone transfer changed the downstream head or the encoder weights")
        if _sha256(checkpoint) != digest:
            raise ValueError("Source checkpoint changed during export")

        if os.name == "nt":
            # Windows rename refuses an existing destination.
            temporary.rename(output)
        else:
            os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return _sha256(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Trusted completed SimCLR last.pt")
    parser.add_argument("--output", required=True, help="New encoder artifact path")
    parser.add_argument("--expected-epoch", required=True, type=int, help="One-based completed epoch")
    parser.add_argument("--scheduler-horizon", required=True, type=int, help="Configured cosine epochs")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output = resolve_path(args.output)
    digest = export_encoder(resolve_path(args.checkpoint), output, args.expected_epoch, args.scheduler_horizon)
    print(f"Saved derived encoder: {output}")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
