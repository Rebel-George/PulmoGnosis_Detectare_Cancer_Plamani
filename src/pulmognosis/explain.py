"""Grad-CAM for the 3D classifier: which regions of the cube pushed a prediction up.

Gradient-weighted class activation mapping on the last residual stage of the encoder: the activations of that
stage are averaged with weights equal to the mean gradient of the chosen output with respect to them, passed
through a ReLU (only evidence *for* the output) and upsampled to the cube's size. Implemented with hooks, so the
network needs no changes.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from pulmognosis.classification.multitask import PulmoNet


def grad_cam(model: PulmoNet, x: torch.Tensor, clinical: torch.Tensor | None, task: str = "histology",
             layer: torch.nn.Module | None = None) -> np.ndarray:
    """Heatmap in [0, 1] with the cube's shape (D, H, W) for the single cube `x` (1, C, D, H, W).

    The model is put in eval mode (so BatchNorm and dropout behave as at prediction time) and is left unchanged.
    """
    if x.shape[0] != 1:
        raise ValueError("grad_cam works on one cube at a time")
    if task not in model.tasks:
        raise ValueError(f"model has no output {task!r}; it has {model.tasks}")
    layer = layer if layer is not None else model.encoder.layer4
    store: dict[str, torch.Tensor] = {}
    forward_hook = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    try:
        was_training = model.training
        model.eval()
        with torch.enable_grad():
            x = x.detach().clone().requires_grad_(True)
            logit = model(x, clinical)[task].sum()
            activations = store["a"]
            gradients = torch.autograd.grad(logit, activations)[0]
        model.train(was_training)
    finally:
        forward_hook.remove()
    weights = gradients.mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((weights * activations).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="trilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    peak = float(cam.max())
    return cam / peak if peak > 0 else np.zeros_like(cam)
