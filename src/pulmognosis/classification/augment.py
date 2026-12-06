"""GPU-side 3D augmentation for cubes (B, C, D, H, W) from one seeded generator.

Done on the GPU in one `grid_sample` call per batch, with every random number drawn from the generator
that the training loop seeds: runs are reproducible and, unlike augmentation inside DataLoader workers,
no two workers can share a random state.

Geometry: small rotations, scale, a shift of several millimetres (which also teaches the network to
tolerate the localiser being a little off the tumour centre) and flips along left-right only: front-back
or head-to-foot flips would produce impossible anatomy (spine in front, lungs below the abdomen).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

CT_CHANNEL, PET_CHANNEL = 0, 1


def _rotation_matrices(angles: torch.Tensor) -> torch.Tensor:
    """(B, 3) Euler angles in radians -> (B, 3, 3) rotation matrices."""
    cx, cy, cz = torch.cos(angles).unbind(1)
    sx, sy, sz = torch.sin(angles).unbind(1)
    one, zero = torch.ones_like(cx), torch.zeros_like(cx)
    rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], 1).view(-1, 3, 3)
    ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], 1).view(-1, 3, 3)
    rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], 1).view(-1, 3, 3)
    return rz @ ry @ rx


def shift_cubes(x: torch.Tensor, shift_mm: float, spacing_mm: float, generator: torch.Generator) -> torch.Tensor:
    """Every cube of the batch displaced by exactly `shift_mm` in a random direction (uniform on the sphere).

    Models how far off the tumour centre the cube is when the U-Net, not the radiologist, picks the centre. The same
    translation moves every channel (CT and PET share their geometry); what leaves the cube is lost, and what enters
    is air / no uptake (zero padding), as in training. `generator` must live on the device of `x`.
    """
    b, _, d, h, w = x.shape
    if shift_mm == 0:
        return x
    direction = torch.randn(b, 3, device=x.device, generator=generator)
    direction = direction / direction.norm(dim=1, keepdim=True).clamp_min(1e-9)  # (x: W, y: H, z: D)
    sizes = torch.tensor([w, h, d], device=x.device, dtype=x.dtype)
    shift = direction.to(x.dtype) * (shift_mm / spacing_mm) * 2.0 / sizes  # grid units: 2 * voxels / size
    theta = torch.cat([torch.eye(3, device=x.device, dtype=x.dtype).expand(b, 3, 3), shift.unsqueeze(2)], dim=2)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def augment_batch(
    x: torch.Tensor,
    generator: torch.Generator,
    rotate_deg: float = 10.0,
    scale: float = 0.1,
    shift_voxels: float = 8.0,
    flip: bool = True,
    intensity: bool = True,
    noise: float = 0.01,
) -> torch.Tensor:
    """A randomly transformed copy of the batch. All amounts are maxima; zeros give the identity.

    CT is expected in [0, 1] with air at 0 and PET as SUV / cap, so the zero padding of `grid_sample`
    means "air" and "no uptake" respectively.
    """
    b, _, d, h, w = x.shape
    dev = x.device
    uniform = lambda *shape: torch.rand(*shape, device=dev, generator=generator) * 2.0 - 1.0  # in [-1, 1]

    rotation = _rotation_matrices(uniform(b, 3) * math.radians(rotate_deg))
    zoom = 1.0 + uniform(b, 1, 1) * scale
    theta_linear = rotation * zoom
    if flip:  # grid x is the W axis, which is left-right in the cubes; never flip H (front-back) or D (head-foot)
        signs = torch.ones(b, 3, device=dev, dtype=theta_linear.dtype)
        signs[:, 0] = torch.where(torch.rand(b, device=dev, generator=generator) < 0.5, -1.0, 1.0)
        theta_linear = theta_linear * signs.view(b, 1, 3)
    # grid coordinates run over [-1, 1], so a shift of n voxels is 2n / size (x: W, y: H, z: D)
    sizes = torch.tensor([w, h, d], device=dev, dtype=x.dtype)
    shift = uniform(b, 3) * shift_voxels * 2.0 / sizes
    theta = torch.cat([theta_linear, shift.unsqueeze(2)], dim=2)
    grid = F.affine_grid(theta.to(x.dtype), list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    if intensity:
        out[:, CT_CHANNEL] = out[:, CT_CHANNEL] * (1.0 + 0.1 * uniform(b, 1, 1, 1)) + 0.05 * uniform(b, 1, 1, 1)
        if out.shape[1] > PET_CHANNEL:
            out[:, PET_CHANNEL] = out[:, PET_CHANNEL] * (1.0 + 0.15 * uniform(b, 1, 1, 1))
    if noise > 0:
        out[:, CT_CHANNEL] = out[:, CT_CHANNEL] + noise * torch.randn(out[:, CT_CHANNEL].shape, device=dev, generator=generator)
    return out
