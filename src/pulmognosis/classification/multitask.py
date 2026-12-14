"""Multi-task, multi-modal classifier: 3D ResNet-18 on CT (+ PET) cubes, clinical MLP, late fusion, three outputs.

    cube (CT[, PET], 128^3) --> 3D ResNet-18 (MedicalNet) --> 512 ---+
                                                                     +--> shared dense --> histology (squamous vs adeno)
    age, sex, smoking ---------> small MLP ---------------> 32 ------+                 --> EGFR mutant
                                                                                       --> KRAS mutant

Each output is one logit. Labels are often missing (EGFR / KRAS are unknown for ~20% of NSCLC-Radiogenomics
patients and do not exist for Lung-PET-CT-Dx), so the loss is masked per task: a missing label contributes
nothing, it is never treated as negative.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from pulmognosis.classification.model3d import FEATURES, _medicalnet_resnet18

TASKS = ("histology", "egfr", "kras")
CLINICAL_FEATURES = ("age_z", "sex_female", "smoking_ever")
PET_SUV_CAP = 20.0  # SUV above this is clipped; typical lung tumours are 2-20


def widen_first_conv(encoder: nn.Module, in_channels: int) -> None:
    """Give the encoder more input channels. The pretrained CT filters are kept on channel 0 and the new
    channels start at zero, so before any training the network behaves exactly like the CT-only one."""
    old = encoder.conv1
    if in_channels == old.in_channels:
        return
    new = nn.Conv3d(in_channels, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, : old.in_channels] = old.weight
        if old.bias is not None:
            new.bias.copy_(old.bias)
    encoder.conv1 = new


class PulmoNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        pretrained: str = "medicalnet",
        use_clinical: bool = True,
        tasks: tuple[str, ...] = TASKS,
        hidden: int = 128,
        dropout: float = 0.3,
        clinical_dim: int = 32,
    ):
        super().__init__()
        self.encoder = _medicalnet_resnet18(pretrained == "medicalnet")
        widen_first_conv(self.encoder, in_channels)
        self.in_channels, self.use_clinical, self.tasks = in_channels, use_clinical, tuple(tasks)
        self.clinical = (nn.Sequential(nn.Linear(len(CLINICAL_FEATURES), clinical_dim), nn.ReLU(), nn.Dropout(dropout))
                         if use_clinical else None)
        fused = FEATURES + (clinical_dim if use_clinical else 0)
        self.trunk = nn.Sequential(nn.Dropout(dropout), nn.Linear(fused, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.heads = nn.ModuleDict({t: nn.Linear(hidden, 1) for t in self.tasks})

    def forward(self, x: torch.Tensor, clinical: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Logits per task, each of shape (batch,). `x` is (batch, in_channels, D, H, W)."""
        h = self.encoder(x)
        if self.use_clinical:
            if clinical is None:
                raise ValueError("this model uses clinical data: pass `clinical` (batch, 3)")
            h = torch.cat([h, self.clinical(clinical)], dim=1)
        h = self.trunk(h)
        return {t: head(h).squeeze(1) for t, head in self.heads.items()}


def set_encoder_trainable(model: PulmoNet, trainable: bool) -> None:
    for p in model.encoder.parameters():
        p.requires_grad = trainable


def batchnorm_to_eval(model: nn.Module) -> None:
    """Keep BatchNorm layers on their stored (pretrained) statistics: with batches of 4-8 cubes the batch
    statistics are too noisy to train on. Call after every `model.train()`."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


@torch.no_grad()
def recalibrate_batchnorm(encoder: nn.Module, X: torch.Tensor, device: torch.device, batch_size: int = 8) -> int:
    """Replace the encoder's stored BatchNorm statistics with ones computed on the cubes `X` (AdaBN).

    MedicalNet's stored statistics come from inputs on a different intensity scale than our [0, 1] cubes:
    on real cubes most first-layer channels come out almost constant. Re-estimating them on the training
    cubes (exact average over all of them, no augmentation, no gradients) lets the frozen statistics match
    our data. Pass only training-fold cubes. Returns the number of BatchNorm layers recalibrated.
    """
    layers = [m for m in encoder.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [(m.momentum, m.training) for m in layers]
    for m in layers:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over all batches instead of an exponential one
        m.train()
    for start in range(0, len(X), batch_size):
        encoder(X[start:start + batch_size].to(device).float())
    for m, (momentum, training) in zip(layers, saved):
        m.momentum = momentum
        m.train(training)
    return len(layers)


def drop_pet(x: torch.Tensor, probability: float, generator: torch.Generator) -> torch.Tensor:
    """Modality dropout: zero the PET channel (channel 1) of a random share of the batch, so the network
    also works from CT alone. No-op for CT-only input."""
    if x.shape[1] < 2 or probability <= 0:
        return x
    drop = torch.rand(x.shape[0], device=x.device, generator=generator) < probability
    x = x.clone()
    x[drop, 1] = 0.0
    return x


def masked_multitask_loss(
    logits: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
    pos_weight: dict[str, torch.Tensor] | None = None,
    loss: str = "bce",
    gamma: float = 2.0,
    task_weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sum over tasks of the mean loss over the patients that have a label for the task.

    `pos_weight` (per task, shape (1,)) up-weights the positive class; `loss="focal"` multiplies each term by
    (1 - p_t)^gamma, which focuses on the examples the model still gets wrong.
    """
    if loss not in ("bce", "focal"):
        raise ValueError("loss must be 'bce' or 'focal'")
    total = sum(z.sum() for z in logits.values()) * 0.0  # keeps the graph alive when a batch has no labels at all
    parts: dict[str, float] = {}
    for task, logit in logits.items():
        valid = masks[task] > 0.5
        if not valid.any():
            continue
        z, y = logit[valid], targets[task][valid]
        weight = None if pos_weight is None else pos_weight.get(task)
        term = F.binary_cross_entropy_with_logits(z, y, pos_weight=weight, reduction="none")
        if loss == "focal":
            p_true = torch.exp(-F.binary_cross_entropy_with_logits(z, y, reduction="none")).detach()
            term = (1.0 - p_true) ** gamma * term
        task_loss = term.mean()
        total = total + (1.0 if task_weights is None else task_weights.get(task, 1.0)) * task_loss
        parts[task] = float(task_loss.detach())
    return total, parts


def positive_weights(labels: dict[str, torch.Tensor], masks: dict[str, torch.Tensor], device) -> dict[str, torch.Tensor]:
    """(negatives / positives) per task over the labelled training patients, to balance the classes in the loss."""
    weights = {}
    for task, y in labels.items():
        valid = masks[task] > 0.5
        pos = float(y[valid].sum())
        neg = float(valid.sum()) - pos
        weights[task] = torch.tensor([neg / max(pos, 1.0)], device=device)
    return weights
