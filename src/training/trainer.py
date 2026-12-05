"""Small, explicit training loops; CUDA is required and never silently replaced."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import stat
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from src.datasets.coco_multilabel import COCOMultiLabelDataset, COCOImageDataset
from src.datasets.transforms import supervised_transforms, simclr_transforms, transform_metadata
from src.models.resnet import build_resnet50, load_encoder
from src.models.simclr import SimCLR
from src.training.losses import NTXentLoss
from src.training.epoch import run_epoch as _epoch
from src.utils.checkpoint import save_checkpoint, load_checkpoint
from src.utils.seed import seed_everything, seed_worker, capture_rng_state, restore_rng_state


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _merge(base: dict, update: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in update.items():
        result[key] = _merge(result.get(key, {}), value) if isinstance(value, dict) else value
    return result


def load_config(path: str | Path, _seen: set | None = None) -> dict:
    path = resolve_path(path).resolve()
    seen = set() if _seen is None else _seen
    if path in seen:
        raise ValueError(f"Circular configuration inheritance: {path}")
    seen.add(path)
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    parent = config.pop("extends", None)
    if parent:
        config = _merge(load_config(path.parent / parent, seen), config)
    return config


def downstream_protocol_metadata(config: dict) -> dict:
    """Fingerprint experimental choices independently of paths and worker hardware."""
    details = {
        "schema_version": 1,
        "seed": config["seed"],
        "deterministic": config["deterministic"],
        "data": {key: config["data"].get(key) for key in
                 ("image_size", "batch_size", "crop_scale", "subset_size")},
        "training": copy.deepcopy(config["training"]),
        "evaluation": copy.deepcopy(config["evaluation"]),
    }
    if int(config.get("protocol_version", 1)) >= 2:
        # Effective crop parameters live in the resolved transform specification;
        # an unused legacy crop_scale must not split whole-image comparisons.
        details["data"].pop("crop_scale")
        details.update({
            "schema_version": 2,
            "transforms": transform_metadata(config),
            "validation_precision": "float32",
            "model": {"backbone": "resnet50", "num_classes": 80},
            "metric_conventions": {"primary": "classification_map", "f1_classes": 80,
                                   "absent_positive_ap": None, "map_excludes_absent": True},
        })
    canonical = json.dumps(details, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {"downstream_protocol": details,
            "downstream_protocol_sha256": hashlib.sha256(canonical.encode()).hexdigest()}


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run scripts/check_environment.py; CPU fallback is disabled.")
    device = torch.device("cuda")
    probe = torch.ones((8, 8), device=device)
    if not torch.isfinite(probe @ probe).all().item():
        raise RuntimeError("CUDA tensor validation failed")
    torch.cuda.synchronize()
    return device


def _validate_config(config: dict) -> None:
    version = int(config.get("protocol_version", 1))
    if version not in (1, 2):
        raise ValueError("protocol_version must be 1 or 2")
    metric = config["training"].get("selection_metric", "bce")
    if metric not in ("bce", "map"):
        raise ValueError("selection_metric must be bce or map")
    if version == 1 and (config["data"].get("preprocessing") is not None or metric != "bce"):
        raise ValueError("Explicit revised preprocessing/selection requires protocol_version: 2")
    if version == 2 and not config["training"].get("diagnostic", False):
        if any(config["training"].get(key) is not None
               for key in ("val_subset_size", "max_val_steps", "max_train_steps")):
            raise ValueError("Partial validation or bounded training requires training.diagnostic: true")
    export = config.get("simclr", {}).get("encoder_export", "best")
    if export not in ("best", "final"):
        raise ValueError("encoder_export must be best or final")
    if config.get("device", "cuda") != "cuda":
        raise ValueError("This project requires device: cuda; no automatic CPU training.")
    for value, name in [(config["data"]["batch_size"], "batch_size"),
                        (config["training"]["epochs"], "epochs")]:
        if value < 1:
            raise ValueError(f"{name} must be positive")
    if not 0 < float(config["evaluation"]["threshold"]) < 1:
        raise ValueError("F1 threshold must be between 0 and 1")
    if int(config["data"]["num_workers"]) < 0:
        raise ValueError("num_workers must be nonnegative")
    for name in ("max_train_steps", "max_val_steps"):
        value = config["training"].get(name)
        if value is not None and int(value) < 1:
            raise ValueError(f"{name} must be positive or null")


def _subset(dataset, size, seed: int):
    indices = list(range(len(dataset)))
    if size is not None:
        if int(size) < 1:
            raise ValueError("subset_size must be positive or null")
        indices = sorted(np.random.default_rng(seed).choice(
            len(dataset), min(int(size), len(dataset)), replace=False).tolist())
        dataset = Subset(dataset, indices)
    return dataset, indices


def make_loaders(config: dict, ssl: bool = False):
    """SSL reads only train_images.json. The official heldout manifest is never read."""
    data = config["data"]
    processed = resolve_path(data["processed_root"])
    image_root = resolve_path(data["raw_root"])
    image_size = int(data["image_size"])
    if ssl:
        transform = simclr_transforms(image_size, crop_scale=tuple(data["crop_scale"]))
        train = COCOImageDataset(processed / "train_images.json", image_root, transform)
    else:
        train = COCOMultiLabelDataset(processed / "train.json", image_root,
            supervised_transforms(image_size, train=True, crop_scale=tuple(data["crop_scale"]),
                                  preprocessing=data.get("preprocessing")))
    train, indices = _subset(train, data.get("subset_size"), config["seed"])
    if len(train) < (2 if ssl else 1):
        raise ValueError("Insufficient training images (SimCLR requires at least two)")
    generator = torch.Generator().manual_seed(config["seed"])
    kwargs = dict(batch_size=int(data["batch_size"]), num_workers=int(data["num_workers"]),
                  pin_memory=True, worker_init_fn=seed_worker, generator=generator)
    # Nonpersistent workers restart with an epoch seed, making epoch-boundary resume reproducible.
    train_loader = DataLoader(train, shuffle=True, drop_last=ssl, **kwargs)
    if len(train_loader) == 0:
        raise ValueError("SimCLR subset is smaller than its batch size; reduce data.batch_size")
    val_loader = None
    if not ssl:
        val = COCOMultiLabelDataset(processed / "internal_val.json", image_root,
                                   supervised_transforms(image_size, train=False,
                                                         preprocessing=data.get("preprocessing")))
        val, _ = _subset(val, config["training"].get("val_subset_size"), config["seed"])
        val_loader = DataLoader(val, shuffle=False, **{**kwargs,
            "generator": torch.Generator().manual_seed(config["seed"] + 1)})
    return train_loader, val_loader, indices


def _optimizer(model, config):
    cfg = config["training"]
    kwargs = dict(lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    name = cfg["optimizer"].lower()
    if name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), **kwargs)
    elif name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), momentum=float(cfg["momentum"]), **kwargs)
    else:
        raise ValueError("optimizer must be adamw or sgd")
    if cfg["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg["epochs"]))
    elif cfg["scheduler"] == "none":
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    else:
        raise ValueError("scheduler must be cosine or none")
    return optimizer, scheduler


def _amp(config):
    enabled = bool(config["training"]["amp"])
    name = config["training"].get("amp_dtype", "float16")
    if name not in ("float16", "bfloat16"):
        raise ValueError("amp_dtype must be float16 or bfloat16")
    dtype = torch.float16 if name == "float16" else torch.bfloat16
    if enabled and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requested bfloat16 AMP is unsupported by this GPU")
    return enabled, dtype, torch.amp.GradScaler("cuda", enabled=enabled and dtype == torch.float16,
        init_scale=float(config["training"].get("amp_init_scale", 1024.0)))



def _fingerprints(config, ssl):
    processed = resolve_path(config["data"]["processed_root"])
    names = ["train_images.json"] if ssl else ["train.json", "internal_val.json", "categories.json"]
    return {name: hashlib.sha256((processed / name).read_bytes()).hexdigest() for name in names}


def _validate_resume(
        checkpoint, config, experiment, fingerprints, resume_path, checkpoint_dir):
    """Reject protocol or run changes before touching existing run artifacts."""
    if checkpoint["experiment"] != experiment or checkpoint["manifest_sha256"] != fingerprints:
        raise ValueError("Resume checkpoint experiment or split manifests do not match")
    old_config = checkpoint["config"]
    keys = ["seed", "deterministic", "data", "training", "evaluation", "run_name", "protocol_version"]
    if experiment == "simclr":
        keys.append("simclr")
    for key in keys:
        if old_config.get(key) != config.get(key):
            raise ValueError(f"Resume configuration differs at {key}; start a new run")
    for key in ("checkpoint_root", "log_root"):
        old_path = resolve_path(old_config["output"][key]).resolve()
        if old_path != resolve_path(config["output"][key]).resolve():
            raise ValueError(f"Resume output path differs at {key}; use the original run")
    resolved_resume = resume_path.resolve()
    if resolved_resume.parent != checkpoint_dir.resolve():
        raise ValueError("Resume checkpoint is outside the configured run directory")
    if resume_path.name != "last.pt" or resolved_resume.name != "last.pt":
        raise ValueError("Resume requires the run's last.pt checkpoint")
    if int(config.get("protocol_version", 1)) >= 2:
        expected = transform_metadata(config, ssl=experiment == "simclr")
        if checkpoint.get("transforms") != expected:
            raise ValueError("Resume transform specification differs; start a new run")


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _check_plain_path(path: Path, *, directory: bool) -> None:
    attrs = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    reparse = getattr(attrs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    if (not expected(attrs.st_mode) or reparse or path.resolve() != path
            or (not directory and attrs.st_nlink != 1)):
        raise ValueError(f"Expected an independent continuation path: {path}")


def _continuation_outputs(workspace, checkpoint_dir, log_dir, checkpoint, stop_after_epoch):
    """Check the isolated copies after validating the original resume path."""
    root = resolve_path(workspace)
    checkpoints_root, logs_root = root / "checkpoints", root / "logs"
    destination_checkpoint = checkpoints_root / checkpoint_dir.name
    destination_log = logs_root / log_dir.name
    for directory in (root, checkpoints_root, logs_root, destination_checkpoint, destination_log):
        _check_plain_path(directory, directory=True)
    for source in (checkpoint_dir, log_dir):
        _check_plain_path(source, directory=True)
        if root == source or root.is_relative_to(source) or source.is_relative_to(root):
            raise ValueError("Continuation workspace must be separate from the original run")
    marker = root / "trainer_continuation.json"
    if marker.exists():
        raise FileExistsError(f"Continuation was already started: {marker}")
    required = (
        (checkpoint_dir, destination_checkpoint, {"last.pt", "best.pt", "encoder.pt"}),
        (log_dir, destination_log, {"history.csv", "epoch_measurements.jsonl", "run_metadata.json",
                                   "config.yaml", "subset_indices.json"}),
    )
    original_hashes = {}
    for source, destination, mandatory in required:
        names = {item.name for item in source.iterdir()}
        if (not mandatory <= names or {"encoder_final.pt", "failed_epochs.jsonl"} & names
                or any(Path(name).suffix == ".tmp" for name in names)
                or names != {item.name for item in destination.iterdir()}):
            raise ValueError(f"Continuation files do not match the original baseline: {source}")
        for name in sorted(names):
            original, cloned = source / name, destination / name
            _check_plain_path(original, directory=False)
            _check_plain_path(cloned, directory=False)
            checksum = _sha256(original)
            if checksum != _sha256(cloned):
                raise ValueError(f"Continuation copy differs from the original: {cloned}")
            original_hashes[original] = checksum
    completed = checkpoint["epoch"] + 1
    expected_epochs = list(range(1, completed + 1))
    with (destination_log / "history.csv").open(newline="", encoding="utf-8") as handle:
        history_epochs = [int(row["epoch"]) for row in csv.DictReader(handle)]
    with (destination_log / "epoch_measurements.jsonl").open(encoding="utf-8") as handle:
        measurements = [json.loads(line) for line in handle]
    telemetry_epochs = [record["epoch"] for record in measurements]
    metadata = json.loads((destination_log / "run_metadata.json").read_text(encoding="utf-8"))
    if (history_epochs != expected_epochs or telemetry_epochs != expected_epochs
            or metadata.get("completed_epochs") != completed
            or metadata.get("last_epoch_measurements") != measurements[-1]):
        raise ValueError("Continuation baseline must contain exactly the saved completed epochs")
    source_last = checkpoint_dir / "last.pt"
    provenance = {
        "source_checkpoint": str(source_last),
        "source_checkpoint_sha256": original_hashes[source_last],
        "source_completed_epochs": completed,
        "stop_after_epoch": stop_after_epoch,
        "checkpoint_directory": str(destination_checkpoint),
        "log_directory": str(destination_log),
    }
    with marker.open("x", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2)
        handle.write("\n")
    return destination_checkpoint, destination_log, provenance


def selection_policy(config: dict, ssl: bool = False) -> tuple[str, str]:
    if ssl:
        return "nt_xent", "min"
    metric = config["training"].get("selection_metric", "bce")
    return metric, "max" if metric == "map" else "min"


def selection_improved(value: float, best: float, mode: str) -> bool:
    """Strict comparison preserves the earliest epoch when values tie exactly."""
    if not math.isfinite(value):
        raise ValueError("Checkpoint selection requires a finite metric")
    if mode not in ("min", "max"):
        raise ValueError("Selection mode must be min or max")
    return value > best if mode == "max" else value < best


def _source_hashes() -> dict:
    paths = ["src/training/trainer.py", "src/training/epoch.py", "src/training/losses.py",
             "src/datasets/transforms.py", "src/datasets/coco_multilabel.py",
             "src/models/resnet.py", "src/models/simclr.py", "src/evaluation/metrics.py",
             "src/utils/checkpoint.py", "src/utils/seed.py"]
    return {path: hashlib.sha256((PROJECT_ROOT / path).read_bytes()).hexdigest() for path in paths}


def _phase_totals(log_dir: Path, completed_epochs: int) -> dict:
    keys = ("training_seconds", "validation_seconds", "checkpoint_write_seconds")
    if completed_epochs == 0:
        return dict.fromkeys(keys, 0.0)
    path = log_dir / "epoch_measurements.jsonl"
    if not path.exists():
        return dict.fromkeys(keys, None)
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if int(record["epoch"]) <= completed_epochs:
            records[int(record["epoch"])] = record
    if set(records) != set(range(1, completed_epochs + 1)):
        return dict.fromkeys(keys, None)
    return {
        "training_seconds": sum(row["training"]["seconds"] for row in records.values()),
        "validation_seconds": sum((row["validation"] or {}).get("seconds", 0.0) for row in records.values()),
        "checkpoint_write_seconds": sum(row["checkpoint_write_seconds"] for row in records.values()),
    }


def _append_history(path: Path, row: dict) -> None:
    # A historical resume retains its existing CSV schema. New details also live
    # in the measured JSONL records, so old rows never need fabricated values.
    exists = path.exists()
    if exists:
        with path.open(newline="", encoding="utf-8") as handle:
            fields = next(csv.reader(handle))
    else:
        fields = list(row)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _encoder_export(model, config, fingerprints, epoch, seconds, updates, kind):
    return {"encoder": model.encoder_state_dict(), "config": config,
            "manifest_sha256": fingerprints, "experiment": "simclr", "epoch": epoch,
            "export_selection": kind, "transforms": transform_metadata(config, ssl=True),
            "pretraining_cost": {"seconds": seconds, "epochs": epoch + 1,
                                 "optimizer_steps": updates, "images_per_epoch": None}}


def train(config: dict, experiment: str, resume=None, encoder_path=None, *,
          stop_after_epoch: int | None = None, continuation_dir: str | Path | None = None):
    _validate_config(config)
    ssl = experiment == "simclr"
    continuation_requested = continuation_dir is not None or (bool(resume) and stop_after_epoch is not None)
    if continuation_requested and not (ssl and resume and continuation_dir
                                       and type(stop_after_epoch) is int):
        raise ValueError("SimCLR continuation requires --resume, --continuation-dir and --stop-after-epoch")
    configured_epochs = int(config["training"]["epochs"])
    epoch_limit = configured_epochs
    fresh_epoch_cap = stop_after_epoch is not None and not continuation_requested
    if fresh_epoch_cap:
        if not (ssl and type(stop_after_epoch) is int and 1 <= stop_after_epoch <= configured_epochs):
            raise ValueError("Fresh SimCLR epoch cap must be within the configured budget")
        epoch_limit = stop_after_epoch
    revised = int(config.get("protocol_version", 1)) >= 2
    metric, mode = selection_policy(config, ssl)
    fingerprints = _fingerprints(config, ssl)
    run_name = config["run_name"]
    if Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("run_name must be a simple directory name")
    checkpoint_dir = resolve_path(config["output"]["checkpoint_root"]) / run_name
    log_dir = resolve_path(config["output"]["log_root"]) / run_name
    if not resume and any(path.exists() and any(path.iterdir()) for path in (checkpoint_dir, log_dir)):
        raise FileExistsError(f"Existing run artifacts for {run_name}; use --resume or a new --run-name")
    checkpoint = None
    continuation = None
    if resume:
        resume_path = resolve_path(resume)
        checkpoint = load_checkpoint(resume_path)
        _validate_resume(checkpoint, config, experiment, fingerprints, resume_path, checkpoint_dir)
        if revised and (checkpoint.get("selection_metric"), checkpoint.get("selection_mode")) != (metric, mode):
            raise ValueError("Resume checkpoint selection policy differs")
        if continuation_requested:
            completed = checkpoint["epoch"] + 1
            if not 0 < completed < stop_after_epoch <= configured_epochs:
                raise ValueError("Epoch cap must follow the saved epoch and stay within the configured budget")
            checkpoint_dir, log_dir, continuation = _continuation_outputs(
                continuation_dir, checkpoint_dir, log_dir, checkpoint, stop_after_epoch)
            epoch_limit = stop_after_epoch
    seed_everything(int(config["seed"]), deterministic=bool(config["deterministic"]))
    device = require_cuda()
    train_loader, val_loader, indices = make_loaders(config, ssl=ssl)
    initialization_started = time.perf_counter()
    pretraining_cost = None
    if ssl:
        simcfg = config.get("simclr", {})
        model = SimCLR(projection_dim=simcfg.get("projection_dim", 128),
                       hidden_dim=simcfg.get("hidden_dim", 2048))
        criterion = NTXentLoss(temperature=simcfg.get("temperature", 0.2))
    else:
        model = build_resnet50(num_classes=80, pretrained=experiment == "imagenet_finetune" and not resume,
                              cache_dir=resolve_path(config["output"]["weight_cache"]))
        if experiment == "ssl_finetune" and not resume:
            if encoder_path is None:
                raise ValueError("--encoder is required for SSL fine-tuning")
            encoder_checkpoint = load_checkpoint(resolve_path(encoder_path))
            train_images_hash = hashlib.sha256((resolve_path(config["data"]["processed_root"]) /
                                                "train_images.json").read_bytes()).hexdigest()
            if encoder_checkpoint.get("manifest_sha256", {}).get("train_images.json") != train_images_hash:
                raise ValueError("SSL encoder used a different development partition; use the matching manifests")
            encoder_config = encoder_checkpoint["config"]
            if (encoder_config["seed"] != config["seed"] or
                    encoder_config["data"].get("subset_size") != config["data"].get("subset_size")):
                raise ValueError("SSL encoder and downstream run must use the same reproducible training subset")
            load_encoder(model, encoder_checkpoint)
            pretraining_cost = encoder_checkpoint.get("pretraining_cost")
        criterion = nn.BCEWithLogitsLoss()
    initialization_seconds = time.perf_counter() - initialization_started
    model.to(device)
    optimizer, scheduler = _optimizer(model, config)
    amp_enabled, amp_dtype, scaler = _amp(config)
    start_epoch, best_loss, elapsed_seconds, optimizer_steps = 0, math.inf, 0.0, 0
    best_value = -math.inf if mode == "max" else math.inf
    best_epoch, skipped_total, images_seen = None, 0, 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_loss = checkpoint["best_loss"]
        best_value = checkpoint.get("best_value", best_loss)
        best_epoch = checkpoint.get("best_epoch")
        elapsed_seconds = checkpoint["training_seconds"]
        optimizer_steps = checkpoint["optimizer_steps"]
        skipped_total = checkpoint.get("amp_skipped_updates_total")
        images_seen = checkpoint.get("images_seen")
        pretraining_cost = checkpoint.get("pretraining_cost")
        restore_rng_state(checkpoint["rng_state"])
    if start_epoch >= epoch_limit:
        print(f"Run already completed {start_epoch} epochs; no training performed.")
        return checkpoint_dir / "best.pt"
    phase_totals = _phase_totals(log_dir, start_epoch)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (log_dir / "subset_indices.json").write_text(json.dumps(indices), encoding="utf-8")
    metadata = {
        "experiment": experiment, "config": config, "manifest_sha256": fingerprints,
        "protocol_version": int(config.get("protocol_version", 1)),
        "transforms": transform_metadata(config, ssl=ssl), "source_sha256": _source_hashes(),
        "train_images": len(train_loader.dataset),
        "training_subset_sha256": hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
        "internal_val_images": len(val_loader.dataset) if val_loader else None,
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "CPU test fixture",
        "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda,
        "initialization_seconds": initialization_seconds, "pretraining_cost": pretraining_cost,
        "imagenet_pretraining_cost": "External ImageNet pretraining; compute cost unavailable" if experiment == "imagenet_finetune" else None,
        "selection": "training NT-Xent loss" if ssl else (
            "internal validation classification mAP" if metric == "map" else "internal validation BCE loss"),
        "selection_metric": metric, "selection_mode": mode,
        "diagnostic": bool(config["training"].get("diagnostic", False)),
    }
    if continuation is not None:
        metadata["continuation"] = continuation
    if fresh_epoch_cap:
        metadata["runtime_epoch_cap"] = stop_after_epoch
    if ssl:
        protocol = {"schema_version": 2 if revised else 1, "seed": config["seed"],
                    "data": config["data"], "training": config["training"],
                    "simclr": config.get("simclr", {}), "transforms": metadata["transforms"]}
        canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False)
        metadata.update(pretraining_protocol=protocol,
                        pretraining_protocol_sha256=hashlib.sha256(canonical.encode()).hexdigest())
    else:
        metadata.update(downstream_protocol_metadata(config))
    writer = SummaryWriter(log_dir=str(log_dir), purge_step=start_epoch if resume else None)
    try:
        for epoch in range(start_epoch, epoch_limit):
            epoch_started = time.perf_counter()
            train_loader.generator.manual_seed(int(config["seed"]) + epoch)
            if val_loader:
                val_loader.generator.manual_seed(int(config["seed"]) + epoch + 100000)
            learning_rate = optimizer.param_groups[0]["lr"]
            training_stats, validation_stats = {}, {}
            try:
                train_loss, train_count, successful_steps = _epoch(
                    model, train_loader, criterion, device, optimizer, scaler, amp_enabled, amp_dtype,
                    config["training"].get("max_train_steps"), ssl=ssl,
                    gradient_clip=config["training"]["gradient_clip"], instrumentation=training_stats)
                val_loss, metrics = None, None
                if val_loader:
                    val_loss, _, _ = _epoch(
                        model, val_loader, criterion, device, None, scaler, amp_enabled, amp_dtype,
                        config["training"].get("max_val_steps"), compute_metrics=revised,
                        threshold=config["evaluation"]["threshold"], instrumentation=validation_stats)
                    metrics = validation_stats.get("metrics")
            except Exception as error:
                failure = {"epoch": epoch + 1, "error_type": type(error).__name__, "error": str(error),
                           "training": training_stats or None, "validation": validation_stats or None,
                           "checkpoint_advanced": False}
                with (log_dir / "failed_epochs.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(failure, allow_nan=False) + "\n")
                raise
            selection_value = metrics["map"] if metric == "map" else (train_loss if ssl else val_loss)
            if selection_value is None:
                raise ValueError("No supported positive class for mAP checkpoint selection")
            is_best = selection_improved(float(selection_value), best_value, mode)
            if is_best:
                best_value, best_epoch = float(selection_value), epoch
            best_loss = min(best_loss, train_loss if ssl else val_loss)
            if successful_steps:
                scheduler.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            epoch_seconds = time.perf_counter() - epoch_started
            elapsed_seconds += epoch_seconds
            optimizer_steps += successful_steps
            images_seen = None if images_seen is None else images_seen + train_count
            skipped = training_stats["amp_skipped_updates"]
            skipped_total = None if skipped_total is None else skipped_total + skipped
            state = {
                **metadata, "epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "rng_state": capture_rng_state(),
                "best_loss": best_loss, "best_value": best_value, "best_epoch": best_epoch,
                "selection_value": float(selection_value), "validation_metrics": metrics,
                "training_seconds": elapsed_seconds, "optimizer_steps": optimizer_steps,
                "images_seen": images_seen,
                "amp_skipped_updates_total": skipped_total,
                "epoch_measurements": {"training": training_stats, "validation": validation_stats or None},
            }
            checkpoint_started = time.perf_counter()
            if is_best:
                save_checkpoint(state, checkpoint_dir / "best.pt")
                if ssl:
                    exported = _encoder_export(model, config, fingerprints, epoch,
                                               elapsed_seconds, optimizer_steps, "best_loss")
                    exported["pretraining_cost"].update(images_per_epoch=train_count,
                        eligible_images_per_epoch=len(train_loader.dataset), images_seen=images_seen)
                    save_checkpoint(exported, checkpoint_dir / "encoder.pt")
            final_epoch = epoch + 1 == configured_epochs
            if ssl and final_epoch:
                if not is_best:
                    exported = load_checkpoint(checkpoint_dir / "encoder.pt")
                    exported["pretraining_cost"].update(seconds=elapsed_seconds, epochs=epoch + 1,
                                                       optimizer_steps=optimizer_steps, images_seen=images_seen)
                    save_checkpoint(exported, checkpoint_dir / "encoder.pt")
                if config.get("simclr", {}).get("encoder_export", "best") == "final":
                    final = _encoder_export(model, config, fingerprints, epoch,
                                            elapsed_seconds, optimizer_steps, "final_budget")
                    final["pretraining_cost"].update(images_per_epoch=train_count,
                        eligible_images_per_epoch=len(train_loader.dataset), images_seen=images_seen)
                    save_checkpoint(final, checkpoint_dir / "encoder_final.pt")
            # Completion is saved after any final encoder export, so a completed
            # last.pt cannot precede the declared final export.
            save_checkpoint(state, checkpoint_dir / "last.pt")
            checkpoint_seconds = time.perf_counter() - checkpoint_started
            measurement = {"epoch": epoch + 1, "training": training_stats,
                           "validation": validation_stats or None,
                           "checkpoint_write_seconds": checkpoint_seconds}
            with (log_dir / "epoch_measurements.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(measurement, allow_nan=False) + "\n")
            for key, value in (("training_seconds", training_stats["seconds"]),
                               ("validation_seconds", validation_stats.get("seconds", 0.0)),
                               ("checkpoint_write_seconds", checkpoint_seconds)):
                if phase_totals[key] is not None:
                    phase_totals[key] += value
            row = dict(epoch=epoch + 1, train_loss=train_loss, val_loss=val_loss,
                       learning_rate=learning_rate, epoch_seconds=epoch_seconds,
                       train_images_seen=train_count, optimizer_steps=successful_steps,
                       val_map=(metrics or {}).get("map"), val_micro_f1=(metrics or {}).get("micro_f1"),
                       val_macro_f1=(metrics or {}).get("macro_f1"),
                       val_num_classes=(metrics or {}).get("num_classes"),
                       val_map_num_classes=(metrics or {}).get("map_num_classes"),
                       training_seconds=training_stats["seconds"],
                       validation_seconds=validation_stats.get("seconds"),
                       checkpoint_write_seconds=checkpoint_seconds, amp_skipped_updates=skipped,
                       scaler_scale_start=training_stats["scaler_scale_start"],
                       scaler_scale_end=training_stats["scaler_scale_end"],
                       gradient_norm_mean=training_stats["gradient_norm_mean"],
                       gradient_norm_max=training_stats["gradient_norm_max"],
                       nonfinite_gradient_events=len(training_stats["nonfinite_gradient_events"]),
                       gpu_peak_allocated_bytes=training_stats["gpu_peak_allocated_bytes"],
                       gpu_peak_reserved_bytes=training_stats["gpu_peak_reserved_bytes"])
            _append_history(log_dir / "history.csv", row)
            writer.add_scalar("loss/train", train_loss, epoch)
            if val_loss is not None:
                writer.add_scalar("loss/internal_validation", val_loss, epoch)
            if metrics:
                for key in ("map", "micro_f1", "macro_f1"):
                    writer.add_scalar(f"internal_validation/{key}", metrics[key], epoch)
            writer.add_scalar("learning_rate", learning_rate, epoch)
            writer.add_scalar("amp/skipped_updates", skipped, epoch)
            writer.add_scalar("amp/scale", training_stats["scaler_scale_end"], epoch)
            if training_stats["gradient_norm_mean"] is not None:
                writer.add_scalar("gradient/norm_mean", training_stats["gradient_norm_mean"], epoch)
            for key, value in (("train", training_stats["seconds"]),
                               ("validation", validation_stats.get("seconds", 0.0)),
                               ("checkpoint_write", checkpoint_seconds)):
                writer.add_scalar(f"seconds/{key}", value, epoch)
            writer.flush()
            (log_dir / "run_metadata.json").write_text(json.dumps({
                **metadata, "training_seconds": elapsed_seconds, "optimizer_steps": optimizer_steps,
                "images_seen": images_seen,
                "completed_epochs": epoch + 1, "best_loss": best_loss, "best_value": best_value,
                "best_epoch": best_epoch, "amp_skipped_updates_total": skipped_total,
                "phase_timings": phase_totals, "last_epoch_measurements": measurement,
                "validation_metrics": metrics,
            }, indent=2, allow_nan=False), encoding="utf-8")
            print(f"Epoch {epoch + 1}: train={train_loss:.5f}" +
                  (f" internal_val={val_loss:.5f}" if val_loss is not None else "") +
                  (f" map={metrics['map']:.5f}" if metrics else "") + f" ({epoch_seconds:.1f}s)")
    finally:
        writer.close()
    print(f"Best checkpoint: {checkpoint_dir / 'best.pt'}")
    return checkpoint_dir / "best.pt"


def training_main(experiment: str, default_config: str):
    parser = argparse.ArgumentParser(description=f"Run {experiment} using the common ResNet-50 backbone")
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--run-name", help="Separate checkpoint/log directory name")
    parser.add_argument("--resume", help="Trusted local last.pt checkpoint")
    parser.add_argument("--encoder", help="SimCLR encoder.pt (SSL fine-tuning only)")
    parser.add_argument("--subset-size", type=int, help="Same seed selects identical train images in all methods")
    if experiment == "simclr":
        parser.add_argument("--stop-after-epoch", type=int,
                            help="Stop after this completed epoch on the configured schedule")
        parser.add_argument("--continuation-dir", type=Path, help="Isolated copy of existing SimCLR artifacts")
    args = parser.parse_args()
    config = load_config(args.config)
    config["experiment"] = experiment
    default_name = experiment + ("_v2" if int(config.get("protocol_version", 1)) >= 2 else "")
    if Path(args.config).stem.startswith("pilot_v2"):
        default_name = experiment + "_pilot_10k_v2"
    if Path(args.config).stem in ("smoke", "revised_smoke"):
        default_name += "_smoke"
    config["run_name"] = args.run_name or config.get("run_name") or default_name
    if args.subset_size is not None:
        config["data"]["subset_size"] = args.subset_size
    if experiment == "simclr":
        train(config, experiment, resume=args.resume, encoder_path=args.encoder,
              stop_after_epoch=args.stop_after_epoch, continuation_dir=args.continuation_dir)
    else:
        train(config, experiment, resume=args.resume, encoder_path=args.encoder)
