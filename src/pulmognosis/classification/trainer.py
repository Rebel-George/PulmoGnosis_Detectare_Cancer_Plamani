"""Training engine for `PulmoNet`: one model, cross-validation, external validation, export.

Design choices, each aimed at a failure seen before on ~140 patients (see PREDARE.md and the report):

- Fixed number of epochs, last-epoch model: no early stopping on a handful of validation patients,
  whose loss is too noisy to choose an epoch (that stopped the first fine-tuning before it learned).
- Head first, then everything (`warmup_epochs`): a randomly initialised head on top of frozen pretrained
  features, then a lower learning rate for the encoder, so the pretrained filters are not destroyed.
- BatchNorm on the pretrained statistics (`bn="eval"`): batches of 4-8 are too small to estimate them.
  `bn="recal"` first re-estimates those statistics on the training cubes (MedicalNet's stored ones do not
  match our [0, 1] input scale), then keeps them fixed the same way.
- Held-out AUC is logged during training for monitoring only; it is never used to pick an epoch.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pulmognosis.checkpoint_io import load_checkpoint_file, plain
from pulmognosis.classification.augment import augment_batch, shift_cubes
from pulmognosis.classification.data import ClinicalScaler, task_arrays
from pulmognosis.classification.multitask import (TASKS, PulmoNet, batchnorm_to_eval, drop_pet, masked_multitask_loss,
                                                  positive_weights, recalibrate_batchnorm, set_encoder_trainable)
from pulmognosis.evaluation.calibration import PlattCalibrator
from pulmognosis.evaluation.metrics import binary_metrics, bootstrap_ci

AUGMENT_LEVELS = {
    "none": None,
    "flip": dict(rotate_deg=0.0, scale=0.0, shift_voxels=0.0, flip=True, intensity=False, noise=0.0),
    "full": dict(rotate_deg=10.0, scale=0.1, shift_voxels=8.0, flip=True, intensity=True, noise=0.01),
}


@dataclass
class TrainConfig:
    tasks: tuple[str, ...] = ("histology",)
    use_pet: bool = False  # two input channels (CT, PET); needs cubes with a PET channel
    clinical: bool = False  # add the age / sex / smoking branch
    pretrained: str = "medicalnet"  # or "none"
    epochs: int = 30
    warmup_epochs: int = 5  # epochs with the encoder frozen; 0 trains everything from the start
    lr_head: float = 1e-3
    lr_encoder: float = 1e-4  # a fine-tuning rate; with pretrained="none" the encoder is trained like the head
    weight_decay: float = 1e-4
    batch_size: int = 4
    accum: int = 1  # gradient accumulation steps
    bn: str = "eval"  # "eval": stored statistics, "recal": re-estimated on the training cubes, then fixed, "train": batch statistics
    loss: str = "bce"  # or "focal"
    focal_gamma: float = 2.0
    class_weights: bool = True
    augment: str = "full"
    pet_dropout: float = 0.3  # share of training cubes whose PET channel is zeroed
    dropout: float = 0.3
    amp: str = "auto"  # auto | bf16 | fp16 | off
    seed: int = 42
    max_grad_norm: float = 1.0

    def validate(self) -> None:
        if self.augment not in AUGMENT_LEVELS:
            raise ValueError(f"augment must be one of {list(AUGMENT_LEVELS)}")
        if self.bn not in ("eval", "recal", "train") or self.amp not in ("auto", "bf16", "fp16", "off"):
            raise ValueError("bn must be eval|recal|train and amp auto|bf16|fp16|off")
        if not set(self.tasks) <= set(TASKS):
            raise ValueError(f"tasks must be a subset of {TASKS}")
        if self.warmup_epochs >= self.epochs:
            raise ValueError("warmup_epochs must be smaller than epochs")

    def as_dict(self) -> dict:
        return {**asdict(self), "tasks": list(self.tasks)}


def amp_dtype(setting: str, device: torch.device):
    if device.type != "cuda" or setting == "off":
        return None
    if setting == "fp16":
        return torch.float16
    if setting == "bf16" or torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)
    return generator


def lr_factor(epoch: int, cfg: TrainConfig) -> float:
    """Cosine decay over the epochs after the warm-up (epoch is 1-based); 1.0 during the warm-up."""
    if epoch <= cfg.warmup_epochs:
        return 1.0
    progress = (epoch - cfg.warmup_epochs - 1) / max(cfg.epochs - cfg.warmup_epochs, 1)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def predict_logits(model: PulmoNet, X: torch.Tensor, clinical: torch.Tensor, device: torch.device,
                   amp: str = "auto", batch_size: int = 8, transform=None) -> dict[str, np.ndarray]:
    """Logits per task for every cube of `X` (N, C, D, H, W), in eval mode. `transform` (optional) is applied to each
    batch of cubes before the model sees it (used to evaluate with displaced cubes)."""
    model.eval()
    dtype = amp_dtype(amp, device)
    out: dict[str, list[np.ndarray]] = {t: [] for t in model.tasks}
    for start in range(0, len(X), batch_size):
        xb = X[start:start + batch_size].to(device).float()
        if transform is not None:
            xb = transform(xb)
        cb = clinical[start:start + batch_size].to(device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            logits = model(xb, cb if model.use_clinical else None)
        for task, z in logits.items():
            out[task].append(z.float().cpu().numpy())
    return {t: np.concatenate(v) for t, v in out.items()}


def train_model(cfg: TrainConfig, rows: pd.DataFrame, X: torch.Tensor, device: torch.device, monitor=None,
                log=print) -> tuple[PulmoNet, ClinicalScaler, list[dict]]:
    """Train one model on `rows` (aligned with the cubes `X`); returns the last-epoch model.

    `monitor(model, epoch)` is called after every epoch and may return extra fields for the history row;
    it is for diagnosis only and cannot influence training.

    Pretrained encoders get the linear-probe-then-fine-tune schedule (frozen for `warmup_epochs`, then `lr_encoder`).
    A randomly initialised encoder has no filters to protect, so it is trained from the first epoch at `lr_head`;
    otherwise the random arm of the pretraining ablation would be handicapped by a schedule made for the other arm.
    """
    cfg.validate()
    if cfg.pretrained == "none":
        cfg = replace(cfg, warmup_epochs=0, lr_encoder=cfg.lr_head)
    torch.manual_seed(cfg.seed)
    batch_order = torch.Generator().manual_seed(cfg.seed)  # CPU generator: which cubes go in which batch
    gen = make_generator(cfg.seed, device)  # augmentation and PET dropout, on the training device
    scaler = ClinicalScaler.fit(rows)
    clinical = torch.tensor(scaler.transform(rows))
    labels, masks = task_arrays(rows, cfg.tasks)
    labels_dev = {t: v.to(device) for t, v in labels.items()}
    masks_dev = {t: v.to(device) for t, v in masks.items()}
    pos_weight = positive_weights(labels, masks, device) if cfg.class_weights else None

    model = PulmoNet(X.shape[1], cfg.pretrained, cfg.clinical, cfg.tasks, dropout=cfg.dropout).to(device)
    bn_eval = cfg.bn in ("eval", "recal") and cfg.pretrained != "none"  # stored statistics only exist when pretrained
    if cfg.bn == "recal" and cfg.pretrained != "none":
        n_bn = recalibrate_batchnorm(model.encoder, X, device, cfg.batch_size)
        log(f"  BatchNorm statistics re-estimated on {len(X)} training cubes ({n_bn} layers)")
    encoder_params = list(model.encoder.parameters())
    other_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimiser = torch.optim.AdamW([{"params": encoder_params, "lr": cfg.lr_encoder},
                                   {"params": other_params, "lr": cfg.lr_head}], weight_decay=cfg.weight_decay)
    dtype = amp_dtype(cfg.amp, device)
    grad_scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    augment = AUGMENT_LEVELS[cfg.augment]

    n, history = len(rows), []
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        set_encoder_trainable(model, epoch > cfg.warmup_epochs)
        factor = lr_factor(epoch, cfg)
        optimiser.param_groups[0]["lr"] = cfg.lr_encoder * factor
        optimiser.param_groups[1]["lr"] = cfg.lr_head * factor
        model.train()
        if bn_eval or epoch <= cfg.warmup_epochs:
            batchnorm_to_eval(model.encoder)

        order = torch.randperm(n, generator=batch_order)
        totals: dict[str, float] = {}
        steps = 0
        optimiser.zero_grad(set_to_none=True)
        for start in range(0, n, cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            if len(idx) < 2:
                continue  # batch statistics (and a meaningful loss) need at least two cubes
            xb = X[idx].to(device).float()
            if augment is not None:
                xb = augment_batch(xb, gen, **augment)
            xb = drop_pet(xb, cfg.pet_dropout, gen)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
                logits = model(xb, clinical[idx].to(device) if cfg.clinical else None)
            loss, parts = masked_multitask_loss(
                {t: z.float() for t, z in logits.items()}, {t: labels_dev[t][idx.to(device)] for t in cfg.tasks},
                {t: masks_dev[t][idx.to(device)] for t in cfg.tasks}, pos_weight, cfg.loss, cfg.focal_gamma)
            grad_scaler.scale(loss / cfg.accum).backward()
            steps += 1
            if steps % cfg.accum == 0:
                grad_scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.max_grad_norm)
                grad_scaler.step(optimiser)
                grad_scaler.update()
                optimiser.zero_grad(set_to_none=True)
            for task, value in parts.items():
                totals[task] = totals.get(task, 0.0) + value
        row = {"epoch": epoch, "seconds": round(time.time() - t0, 1), "lr_encoder": optimiser.param_groups[0]["lr"],
               **{f"loss_{t}": v / max(steps, 1) for t, v in totals.items()}}
        if monitor is not None:
            row.update(monitor(model, epoch) or {})
        history.append(row)
        log("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
    return model, scaler, history


def cross_validate(cfg: TrainConfig, table: pd.DataFrame, X: torch.Tensor, seeds: list[int], device: torch.device,
                   monitor_every: int = 5, log=print, after_fold=None) -> tuple[pd.DataFrame, dict]:
    """Out-of-fold logits for every patient, seed and task (`table` has a `fold` column aligned with `X`).

    Returns (oof table: patient_id, fold, seed, task, y, logit; training histories). Held-out AUC is added
    to the history every `monitor_every` epochs for diagnosis only. `after_fold(model, scaler, test_rows, test_X,
    seed, fold)`, if given, is called with each fold's trained model before it is discarded (extra evaluations on
    the held-out patients, without retraining).
    """
    rows, histories = [], {}
    for seed in seeds:
        for fold in sorted(table["fold"].unique()):
            train_idx = np.flatnonzero(table["fold"].to_numpy() != fold)
            test_idx = np.flatnonzero(table["fold"].to_numpy() == fold)
            train_rows, test_rows = table.iloc[train_idx].reset_index(drop=True), table.iloc[test_idx].reset_index(drop=True)
            log(f"seed {seed} fold {fold}: train {len(train_idx)} / test {len(test_idx)}")
            test_X = X[test_idx]
            cfg_seed = replace(cfg, seed=seed)

            def monitor(model, epoch, rows_=train_rows, test_rows_=test_rows, test_X_=test_X):
                if epoch % monitor_every and epoch != cfg.epochs:
                    return {}
                scaler = ClinicalScaler.fit(rows_)
                logits = predict_logits(model, test_X_, torch.tensor(scaler.transform(test_rows_)), device, cfg.amp)
                fields = {}
                for task, z in logits.items():
                    y = test_rows_[task].to_numpy(dtype=float)
                    known = ~np.isnan(y)
                    if known.sum() > 1 and len(np.unique(y[known])) == 2:
                        fields[f"heldout_auc_{task}(monitoring only)"] = binary_metrics(y[known], z[known])["auc"]
                return fields

            model, scaler, history = train_model(cfg_seed, train_rows, X[train_idx], device, monitor, log)
            histories[f"seed{seed}_fold{fold}"] = history
            logits = predict_logits(model, test_X, torch.tensor(scaler.transform(test_rows)), device, cfg.amp)
            for task in cfg.tasks:
                rows.append(pd.DataFrame({"patient_id": test_rows["patient_id"], "fold": fold, "seed": seed, "task": task,
                                          "y": test_rows[task].to_numpy(dtype=float), "logit": logits[task]}))
            if after_fold is not None:
                after_fold(model, scaler, test_rows, test_X, seed, fold)
            del model
    return pd.concat(rows, ignore_index=True), histories


def displaced_evaluation(cfg: TrainConfig, shifts_mm: list[float], device: torch.device, spacing_mm: float,
                         collected: dict[float, list[pd.DataFrame]]):
    """An `after_fold` callback for `cross_validate`: re-predicts each fold's held-out patients with every cube displaced
    by `shift_mm` in a random direction, filling `collected[shift]` with oof-format tables (same columns, same patients).

    This is the app's operating condition: the classifier was trained on cubes centred on the radiologist's annotation,
    but in the app the U-Net chooses the centre. No retraining: the models never saw these patients either way.
    """
    def after_fold(model, scaler, test_rows, test_X, seed, fold):
        clinical = torch.tensor(scaler.transform(test_rows))
        for shift in shifts_mm:
            generator = make_generator(10_000 + int(seed) * 100 + int(fold), device)  # reproducible, independent of training
            logits = predict_logits(model, test_X, clinical, device, cfg.amp,
                                    transform=lambda xb, s=shift, g=generator: shift_cubes(xb, s, spacing_mm, g))
            for task in cfg.tasks:
                collected.setdefault(shift, []).append(pd.DataFrame({
                    "patient_id": test_rows["patient_id"], "fold": fold, "seed": seed, "task": task,
                    "y": test_rows[task].to_numpy(dtype=float), "logit": logits[task]}))

    return after_fold


def external_validation(cfg: TrainConfig, train_rows: pd.DataFrame, X_train: torch.Tensor, test_rows: pd.DataFrame,
                        X_test: torch.Tensor, seeds: list[int], device: torch.device, log=print) -> pd.DataFrame:
    """Train on one dataset, predict another (no folds): the out-of-fold-style table for the test dataset."""
    rows = []
    for seed in seeds:
        log(f"external validation, seed {seed}: train {len(train_rows)} / test {len(test_rows)}")
        model, scaler, _ = train_model(replace(cfg, seed=seed), train_rows, X_train, device, None, log)
        logits = predict_logits(model, X_test, torch.tensor(scaler.transform(test_rows)), device, cfg.amp)
        for task in cfg.tasks:
            rows.append(pd.DataFrame({"patient_id": test_rows["patient_id"], "fold": -1, "seed": seed, "task": task,
                                      "y": test_rows[task].to_numpy(dtype=float), "logit": logits[task]}))
        del model
    return pd.concat(rows, ignore_index=True)


def summarise(oof: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Per task: AUC (with bootstrap CI), F1 / sensitivity / specificity at 0.5, per-fold and per-seed AUCs, counts.

    The primary figure averages the predicted probabilities of all seeds per patient (an ensemble of the
    repeated runs); the AUC of every single seed is reported next to it.
    """
    result = {}
    for task, group in oof.groupby("task"):
        group = group[group["y"].notna()].copy()
        group["prob"] = 1.0 / (1.0 + np.exp(-group["logit"]))
        mean = group.groupby("patient_id").agg(y=("y", "first"), prob=("prob", "mean"), fold=("fold", "first")).reset_index()
        if mean["y"].nunique() < 2:
            result[task] = {"patients": int(len(mean)), "positives": int(mean["y"].sum()), "note": "one class only"}
            continue
        auc_lo, auc_hi = bootstrap_ci(mean["y"].to_numpy(), mean["prob"].to_numpy(), n_resamples=n_boot, seed=seed)
        pooled = binary_metrics(mean["y"], mean["prob"])
        per_seed = {int(s): binary_metrics(g["y"], g["prob"])["auc"] for s, g in group.groupby("seed") if g["y"].nunique() == 2}
        per_fold = {int(f): binary_metrics(g["y"], g["prob"])["auc"] for f, g in mean.groupby("fold") if g["y"].nunique() == 2}
        counts = mean.groupby("fold")["y"].agg(patients="count", positives="sum").reset_index().astype(int)
        result[task] = {
            **pooled, "auc_ci95": [auc_lo, auc_hi], "auc_per_seed": per_seed, "auc_seed_mean": float(np.mean(list(per_seed.values()))),
            "auc_seed_sd": float(np.std(list(per_seed.values()))), "auc_per_fold": per_fold,
            "patients": int(len(mean)), "positives": int(mean["y"].sum()), "per_fold_counts": counts.to_dict("records"),
            "seeds": sorted(int(s) for s in group["seed"].unique()),
        }
    return result


def fit_calibrators(oof: pd.DataFrame) -> dict[str, PlattCalibrator]:
    """One Platt calibrator per task, fitted on the seed-averaged out-of-fold logits."""
    calibrators = {}
    for task, group in oof.groupby("task"):
        group = group[group["y"].notna()]
        mean = group.groupby("patient_id").agg(y=("y", "first"), logit=("logit", "mean"))
        calibrators[task] = PlattCalibrator.fit(mean["logit"], mean["y"])
    return calibrators


def save_checkpoint(path: str | Path, model: PulmoNet, scaler: ClinicalScaler, cfg: TrainConfig,
                    calibrators: dict[str, PlattCalibrator], cv: dict, train_rows: pd.DataFrame) -> Path:
    """Everything the app needs to run the model: weights, architecture, clinical scaling, calibration, CV results."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        **plain({
            "architecture": {"in_channels": model.in_channels, "use_clinical": model.use_clinical, "tasks": list(model.tasks)},
            "config": cfg.as_dict(),
            "clinical_scaler": {"age_mean": scaler.age_mean, "age_std": scaler.age_std},
            "calibrators": {t: c.to_dict() for t, c in calibrators.items()},
            "cv": cv,
            "patients": {t: {"patients": int(train_rows[t].notna().sum()), "positives": int((train_rows[t] == 1).sum())} for t in cfg.tasks},
            "sources": sorted(train_rows["source"].unique().tolist()),
        }),
    }, path)
    return path


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[PulmoNet, dict]:
    """The model (pretrained weights are not downloaded: the checkpoint holds the trained ones) and its metadata."""
    blob = load_checkpoint_file(path, device)
    arch = blob["architecture"]
    model = PulmoNet(arch["in_channels"], pretrained="none", use_clinical=arch["use_clinical"], tasks=tuple(arch["tasks"]),
                     dropout=blob["config"].get("dropout", 0.3))
    model.load_state_dict(blob["state_dict"])
    return model.to(device).eval(), blob
