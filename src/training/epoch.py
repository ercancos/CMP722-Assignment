"""Execute a bounded epoch and record measured optimization diagnostics."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from src.evaluation.metrics import multilabel_metrics


def _gradient_norm(parameters) -> float:
    # Measure large finite gradients without overflowing the diagnostic norm.
    norms = [torch.linalg.vector_norm(parameter.grad.detach(), dtype=torch.float64)
             for parameter in parameters if parameter.grad is not None]
    if not norms:
        return 0.0
    return float(torch.linalg.vector_norm(torch.stack(norms)).item())


def run_epoch(model, loader, criterion, device, optimizer, scaler, amp_enabled,
              amp_dtype, max_steps, ssl=False, gradient_clip=1.0, *,
              compute_metrics=False, threshold=0.5, instrumentation=None):
    """Return weighted mean loss, source-image count and successful updates.

    Validation metrics use the same full-precision logits as diagnostic BCE.
    The optional instrumentation dictionary receives phase measurements even
    when an exception interrupts the epoch. CPU callers receive null CUDA peaks.
    """
    training = optimizer is not None
    if compute_metrics and (training or ssl):
        raise ValueError("Classification metrics require supervised validation")
    if gradient_clip is not None and float(gradient_clip) < 0:
        raise ValueError("gradient_clip must be nonnegative")
    device = torch.device(device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    measured = instrumentation if instrumentation is not None else {}
    measured.clear()
    scale_start = float(scaler.get_scale()) if scaler is not None else 1.0
    measured.update({
        "seconds": None, "batches": 0, "images": 0,
        "successful_updates": 0, "amp_skipped_updates": 0,
        "scaler_scale_start": scale_start, "scaler_scale_end": scale_start,
        "scale_changes": [], "gradient_norms": [], "gradient_norm_mean": None,
        "gradient_norm_max": None, "gradient_norm_count": 0,
        "nonfinite_gradient_events": [], "gpu_peak_allocated_bytes": None,
        "gpu_peak_reserved_bytes": None, "completed": False,
    })
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    finite_norms = []
    targets_for_metrics, probabilities = [], []
    loss_sum, count, optimizer_steps = 0.0, 0, 0
    model.train(training)
    progress = tqdm(loader, desc="train" if training else "internal validation", leave=False)
    context = torch.enable_grad() if training else torch.no_grad()
    try:
        with context:
            for step, batch in enumerate(progress):
                if max_steps is not None and step >= int(max_steps):
                    break
                if training:
                    optimizer.zero_grad(set_to_none=True)
                if ssl:
                    view1, view2 = (view.to(device, non_blocking=True) for view in batch)
                    batch_size = view1.shape[0]
                else:
                    images, targets = (tensor.to(device, non_blocking=True) for tensor in batch)
                    batch_size = images.shape[0]
                with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                    enabled=bool(amp_enabled) and not compute_metrics):
                    if ssl:
                        projected = model(torch.cat((view1, view2), dim=0))
                        z1, z2 = projected.chunk(2, dim=0)
                        loss = criterion(z1, z2)
                    else:
                        logits = model(images)
                        if compute_metrics and (targets.shape != (batch_size, 80)
                                                or logits.shape != targets.shape):
                            raise ValueError(
                                "Validation logits and targets must have shape [N, 80]")
                        loss = criterion(logits, targets)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Non-finite loss encountered; checkpoint was not advanced")
                loss_sum += float(loss.detach()) * batch_size
                count += batch_size
                measured["batches"] += 1
                measured["images"] = count
                if training:
                    previous_scale = float(scaler.get_scale()) if scaler is not None else 1.0
                    if scaler is None:
                        loss.backward()
                    else:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                    norm = _gradient_norm(parameters)
                    finite = math.isfinite(norm)
                    measured["gradient_norms"].append({
                        "batch": step, "norm": norm if finite else None})
                    if finite:
                        finite_norms.append(norm)
                        if gradient_clip:
                            nn.utils.clip_grad_norm_(parameters, float(gradient_clip))
                    else:
                        measured["nonfinite_gradient_events"].append({"batch": step, "norm": None})
                    scaler_enabled = scaler is not None and scaler.is_enabled()
                    if not finite and not scaler_enabled:
                        raise RuntimeError(
                            "Non-finite gradients encountered without an enabled GradScaler")
                    if scaler is None:
                        optimizer.step()
                        current_scale = previous_scale
                    else:
                        scaler.step(optimizer)
                        scaler.update()
                        current_scale = float(scaler.get_scale())
                    skipped = current_scale < previous_scale
                    optimizer_steps += int(not skipped)
                    measured["successful_updates"] = optimizer_steps
                    measured["amp_skipped_updates"] += int(skipped)
                    measured["scaler_scale_end"] = current_scale
                    if current_scale != previous_scale:
                        measured["scale_changes"].append({
                            "batch": step, "old": previous_scale,
                            "new": current_scale, "skipped": skipped,
                        })
                elif compute_metrics:
                    probabilities.append(logits.sigmoid().cpu().numpy())
                    targets_for_metrics.append(targets.cpu().numpy())
                progress.set_postfix(loss=f"{loss_sum / count:.4f}")
        if count == 0:
            raise RuntimeError("No batches were processed; check the split and step limits")
        if compute_metrics:
            measured["metrics"] = multilabel_metrics(
                np.concatenate(targets_for_metrics), np.concatenate(probabilities),
                threshold=threshold)
        measured["completed"] = True
        return loss_sum / count, count, optimizer_steps
    finally:
        progress.close()
        if cuda:
            torch.cuda.synchronize(device)
            measured["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            measured["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        measured["seconds"] = time.perf_counter() - started
        measured["gradient_norm_count"] = len(finite_norms)
        if finite_norms:
            measured["gradient_norm_mean"] = float(np.mean(finite_norms))
            measured["gradient_norm_max"] = max(finite_norms)
