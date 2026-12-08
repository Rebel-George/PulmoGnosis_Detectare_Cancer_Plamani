"""Training and evaluation of the U-Net localiser: fixed number of iterations, last-iteration weights."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pulmognosis.checkpoint_io import load_checkpoint_file, plain
from pulmognosis.segmentation.unet import (CHANNELS, MIN_COMPONENT_ML, PATCH, SPACING_MM, Volume, augment_patch, build_unet,
                                           centre_error_mm, dice, locate_tumour, lung_region, predict_probability,
                                           sample_patch)


@dataclass
class SegConfig:
    iterations: int = 4000
    batch_size: int = 2
    lr: float = 2e-4
    weight_decay: float = 1e-5
    patch: tuple[int, int, int] = PATCH
    channels: tuple[int, ...] = CHANNELS
    positive_fraction: float = 2 / 3
    amp: str = "auto"  # auto | bf16 | fp16 | off
    seed: int = 42

    def as_dict(self) -> dict:
        return {**asdict(self), "patch": list(self.patch), "channels": list(self.channels)}


def _amp_dtype(setting: str, device: torch.device):
    if device.type != "cuda" or setting == "off":
        return None
    if setting == "fp16":
        return torch.float16
    return torch.bfloat16 if (setting == "bf16" or torch.cuda.is_bf16_supported()) else torch.float16


def train_unet(volumes: list[Volume], cfg: SegConfig, device: torch.device, init: torch.nn.Module | None = None,
               log=print, log_every: int = 100) -> tuple[torch.nn.Module, list[dict]]:
    """Train on random patches of `volumes` (each with a mask). `init` continues from existing weights
    (fine-tuning after LIDC-IDRI pre-training)."""
    from monai.losses import DiceCELoss

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)  # patch sampling and augmentation, in the main process
    model = (init if init is not None else build_unet(cfg.channels)).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = DiceCELoss(sigmoid=True, squared_pred=True)
    dtype = _amp_dtype(cfg.amp, device)
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)

    history, running, t0 = [], [], time.time()
    for step in range(1, cfg.iterations + 1):
        for group in optimiser.param_groups:  # polynomial decay to zero
            group["lr"] = cfg.lr * (1.0 - (step - 1) / cfg.iterations) ** 0.9
        batch = [augment_patch(*sample_patch(volumes[rng.integers(len(volumes))], rng, cfg.patch, cfg.positive_fraction), rng)
                 for _ in range(cfg.batch_size)]
        x = torch.from_numpy(np.stack([b[0] for b in batch]))[:, None].to(device)
        y = torch.from_numpy(np.stack([b[1] for b in batch]))[:, None].to(device)
        model.train()
        optimiser.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        running.append(float(loss.detach()))
        if step % log_every == 0 or step == cfg.iterations:
            row = {"iteration": step, "loss": float(np.mean(running)), "seconds": round(time.time() - t0)}
            history.append(row)
            running = []
            log("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
    return model, history


def evaluate_unet(model: torch.nn.Module, volumes: dict[str, Volume], device: torch.device, patch=PATCH,
                  threshold: float = 0.5, log=print) -> pd.DataFrame:
    """Per patient: Dice of the thresholded probability, centre error and hit of the located tumour.

    The `*_lung` columns score the same prediction after the false-alarm filter (detections restricted to
    the lungs, specks dropped), so both ways of locating are compared on the same network and patients.
    """
    rows = []
    for patient_id, volume in volumes.items():
        t0 = time.time()
        probability = predict_probability(model, volume.ct, device, patch=patch)
        detection = locate_tumour(probability, volume.origin, volume.spacing, threshold)
        error, hit = centre_error_mm(detection, volume.mask, volume.origin, volume.spacing)
        region = lung_region(volume.ct, volume.spacing)
        filtered = locate_tumour(probability, volume.origin, volume.spacing, threshold, region, MIN_COMPONENT_ML)
        error_lung, hit_lung = centre_error_mm(filtered, volume.mask, volume.origin, volume.spacing)
        inside = probability >= threshold if region is None else (probability >= threshold) & region
        rows.append({
            "patient_id": patient_id, "dice": dice(probability >= threshold, volume.mask), "centre_error_mm": error,
            "hit": bool(hit), "confident": detection.peak_probability >= threshold, "peak_probability": detection.peak_probability,
            "n_components": detection.n_components, "pred_volume_ml": detection.volume_ml,
            "true_volume_ml": float(volume.mask.sum()) * volume.spacing**3 / 1000.0,
            "lung_found": region is not None, "dice_lung": dice(inside, volume.mask), "centre_error_mm_lung": error_lung,
            "hit_lung": bool(hit_lung), "n_components_lung": filtered.n_components, "seconds": round(time.time() - t0, 1),
        })
        log(f"  {patient_id}: dice {rows[-1]['dice']:.3f} centre error {error:.1f} mm {'hit' if hit else 'MISS'}"
            f" | lung filter: {error_lung:.1f} mm {'hit' if hit_lung else 'MISS'}")
    return pd.DataFrame(rows)


def summarise_segmentation(results: pd.DataFrame) -> dict:
    """Dice (mean, median), sensitivity of detection (share of tumours whose located centre is a hit) and centre error."""
    errors = results["centre_error_mm"].replace(np.inf, np.nan)
    return {
        "patients": int(len(results)),
        "dice_mean": float(results["dice"].mean()), "dice_median": float(results["dice"].median()),
        "detection_sensitivity": float(results["hit"].mean()),
        "centre_error_mm_median": float(errors.median()), "centre_error_mm_p90": float(errors.quantile(0.9)),
        "confident_share": float(results["confident"].mean()),
        **_lung_summary(results),
    }


def _lung_summary(results: pd.DataFrame) -> dict:
    """The same summary for the false-alarm filter's columns, when present."""
    if "hit_lung" not in results:
        return {}
    errors = results["centre_error_mm_lung"].replace(np.inf, np.nan)
    return {
        "lung_filter": {
            "dice_mean": float(results["dice_lung"].mean()), "detection_sensitivity": float(results["hit_lung"].mean()),
            "centre_error_mm_median": float(errors.median()), "centre_error_mm_p90": float(errors.quantile(0.9)),
            "lung_found_share": float(results["lung_found"].mean()),
            "components_median": float(results["n_components_lung"].median()),
        }
    }


def save_unet(path: str | Path, model: torch.nn.Module, cfg: SegConfig, extra: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                **plain({"config": cfg.as_dict(), "spacing": SPACING_MM, **(extra or {})})}, path)
    return path


def load_unet(path: str | Path, device: torch.device | str = "cpu") -> tuple[torch.nn.Module, dict]:
    blob = load_checkpoint_file(path, device)
    model = build_unet(tuple(blob["config"]["channels"]))
    model.load_state_dict(blob["state_dict"])
    return model.to(device).eval(), blob
