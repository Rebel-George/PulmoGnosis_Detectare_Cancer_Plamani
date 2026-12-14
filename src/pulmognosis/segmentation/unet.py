"""3D U-Net tumour localiser: whole-chest CT -> tumour probability -> tumour centre in millimetres.

The classifier needs a cube centred on the tumour. In training that centre comes from the radiologist's
mask; for a new patient it comes from this network. Volumes are resampled to `SPACING_MM` (coarser than the
classifier's cube: finding the tumour needs context, not texture), patches of `PATCH` voxels are trained on,
and whole chests are segmented with a sliding window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
import torch
from scipy import ndimage

from pulmognosis.preprocessing.intensity import normalize_ct

SPACING_MM = 1.5
PATCH = (96, 96, 96)
CHANNELS = (16, 32, 64, 128, 256)


def build_unet(channels: tuple[int, ...] = CHANNELS) -> torch.nn.Module:
    """MONAI UNet with `channels[0]` output features, then a plain 1x1x1 convolution to one logit.

    With residual units MONAI's top layer applies instance norm and PReLU to its output; with a single output
    channel that normalised the logit map itself and capped the tumour probability below 0.5. The extra
    convolution keeps the logits free.
    """
    from monai.networks.nets import UNet

    return torch.nn.Sequential(
        UNet(spatial_dims=3, in_channels=1, out_channels=channels[0], channels=channels,
             strides=(2,) * (len(channels) - 1), num_res_units=1, norm="INSTANCE"),
        torch.nn.Conv3d(channels[0], 1, kernel_size=1),
    )


# ------------------------------------------------------------------------------------ volumes

@dataclass
class Volume:
    """A CT resampled to isotropic voxels, with the tumour mask on the same grid (None when unknown)."""

    ct: np.ndarray  # (z, y, x) HU, int16
    mask: np.ndarray | None  # (z, y, x) bool
    origin: np.ndarray  # (x, y, z) mm of voxel [0, 0, 0]
    spacing: float

    def save(self, path) -> None:
        arrays = {"ct": self.ct, "origin": self.origin, "spacing": self.spacing}
        if self.mask is not None:
            arrays["mask"] = self.mask
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path) -> "Volume":
        with np.load(path) as z:
            return cls(z["ct"], z["mask"] if "mask" in z.files else None, z["origin"], float(z["spacing"]))

    def index_to_mm(self, zyx) -> np.ndarray:
        z, y, x = zyx
        return self.origin + np.array([x, y, z], float) * self.spacing


def resample_volume(ct: sitk.Image, mask: np.ndarray | None, spacing: float = SPACING_MM) -> Volume:
    """CT (and mask) on a `spacing` mm grid aligned with the CT's axes. The mask is resampled as a fraction
    (linear) and thresholded at one half, which keeps small tumours that nearest-neighbour would drop."""
    from pulmognosis.preprocessing.spatial import resample_isotropic, to_array

    direction = np.array(ct.GetDirection()).reshape(3, 3)
    if not np.allclose(direction, np.eye(3), atol=1e-3):
        raise ValueError("oblique CT grids are not supported by the localiser")
    ct_iso = resample_isotropic(sitk.Cast(ct, sitk.sitkFloat32), spacing, sitk.sitkLinear, default_value=-1024.0)
    array = np.clip(np.rint(to_array(ct_iso)), -1024, 3071).astype(np.int16)
    mask_iso = None
    if mask is not None:
        fraction = sitk.GetImageFromArray(mask.astype(np.float32))
        fraction.CopyInformation(ct)
        mask_iso = to_array(resample_isotropic(fraction, spacing, sitk.sitkLinear, default_value=0.0)) >= 0.5
    return Volume(array, mask_iso, np.array(ct_iso.GetOrigin(), float), spacing)


def to_network_input(ct_hu: np.ndarray) -> np.ndarray:
    return normalize_ct(ct_hu.astype(np.float32))


# --------------------------------------------------------------------------------------- patches

def sample_patch(volume: Volume, rng: np.random.Generator, patch=PATCH, positive_fraction: float = 2 / 3):
    """A random patch (CT in [0, 1], mask) that contains tumour with probability `positive_fraction`.

    Positive patches are centred on a random tumour voxel plus a random offset, so the tumour is not always in
    the middle; the rest are uniform over the volume (mostly background, which the network must learn to ignore).
    """
    shape = np.array(volume.ct.shape)
    size = np.array(patch)
    if volume.mask is not None and volume.mask.any() and rng.random() < positive_fraction:
        voxels = np.argwhere(volume.mask)
        centre = voxels[rng.integers(len(voxels))] + rng.integers(-size // 4, size // 4 + 1)
        start = centre - size // 2
    else:
        start = rng.integers(0, np.maximum(shape - size, 0) + 1)
    start = np.clip(start, 0, np.maximum(shape - size, 0))
    sl = tuple(slice(int(s), int(s + n)) for s, n in zip(start, size))
    ct = volume.ct[sl]
    mask = volume.mask[sl] if volume.mask is not None else np.zeros(ct.shape, bool)
    pad = [(0, int(n - c)) for n, c in zip(size, ct.shape)]  # volumes smaller than the patch
    if any(p[1] for p in pad):
        ct, mask = np.pad(ct, pad, constant_values=-1024), np.pad(mask, pad)
    return to_network_input(ct), mask.astype(np.float32)


def augment_patch(ct: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
    """Left-right flip, intensity scale / shift and noise (the tumour's position and shape are what is learned)."""
    if rng.random() < 0.5:
        ct, mask = ct[:, :, ::-1], mask[:, :, ::-1]
    ct = ct * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05) + rng.normal(0, 0.01, ct.shape).astype(np.float32)
    return np.ascontiguousarray(ct, dtype=np.float32), np.ascontiguousarray(mask)


# -------------------------------------------------------------------------------------- inference

@torch.no_grad()
def predict_probability(model: torch.nn.Module, volume_ct: np.ndarray, device: torch.device, overlap: float = 0.25,
                        batch: int = 2, progress=None, patch=PATCH) -> np.ndarray:
    """Tumour probability for every voxel of a CT (z, y, x HU) by sliding window."""
    from monai.inferers import sliding_window_inference

    model.eval()
    x = torch.from_numpy(to_network_input(volume_ct))[None, None]
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
        logits = sliding_window_inference(x.to(device), tuple(patch), batch, model, overlap=overlap, mode="gaussian",
                                          sw_device=device, device=torch.device("cpu"), progress=bool(progress))
    return torch.sigmoid(logits.float())[0, 0].numpy()


@dataclass
class Detection:
    center_mm: np.ndarray | None  # (x, y, z); None when nothing exceeded the threshold
    n_components: int
    peak_probability: float
    volume_ml: float


LUNG_AIR_HU = -400.0  # lung parenchyma is far below this; soft tissue and tumour are above
LUNG_MIN_ML = 100.0  # an air pocket smaller than this is bowel gas or noise, not a lung
LUNG_MARGIN_MM = 10.0  # grows the lung region so tumours touching the pleura or mediastinum stay inside
MIN_COMPONENT_ML = 0.2  # detections smaller than this (about 6 mm across) are dropped as specks


def lung_region(ct_hu: np.ndarray, spacing: float, margin_mm: float = LUNG_MARGIN_MM) -> np.ndarray | None:
    """Where a lung tumour can be: the lungs, holes filled, plus a margin. None if no lung is found.

    Air below `LUNG_AIR_HU` that touches the left/right/front/back edge of the scan is outside the body and
    is dropped (the top and bottom are not used: lungs often reach them in a cropped scan). Of the rest, the
    two largest pockets of at least `LUNG_MIN_ML` are the lungs. Holes are filled slice by slice, so vessels
    and tumours inside the lung are included, and the region is grown by `margin_mm`.
    """
    air = ct_hu < LUNG_AIR_HU
    labels, n = ndimage.label(air)
    if n == 0:
        return None
    edges = np.unique(np.concatenate([labels[:, 0, :].ravel(), labels[:, -1, :].ravel(),
                                      labels[:, :, 0].ravel(), labels[:, :, -1].ravel()]))
    sizes = ndimage.sum(air, labels, index=range(1, n + 1)) * spacing**3 / 1000.0
    candidates = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= LUNG_MIN_ML and (i + 1) not in edges][:2]
    if not candidates:
        return None
    lungs = np.isin(labels, candidates)
    lungs = np.stack([ndimage.binary_fill_holes(s) for s in lungs])
    radius = max(1, int(round(margin_mm / spacing)))
    ball = ndimage.generate_binary_structure(3, 1)
    return ndimage.binary_dilation(lungs, ball, iterations=radius)


def locate_tumour(probability: np.ndarray, origin: np.ndarray, spacing: float, threshold: float = 0.5,
                  region: np.ndarray | None = None, min_ml: float = 0.0) -> Detection:
    """The most probable connected component above `threshold` (largest summed probability): its centre in mm.

    With `region` (see `lung_region`) only components that overlap it are considered, and components smaller
    than `min_ml` are dropped: both remove false alarms outside the lungs and specks. If nothing remains,
    the single most probable voxel (inside `region` when given) is returned instead, flagged by a peak
    probability below the threshold, so a caller can tell a confident detection from a guess.
    """
    if region is not None:
        probability = np.where(region, probability, 0.0)
    peak = float(probability.max())
    labels, n = ndimage.label(probability >= threshold)
    if n and (region is not None or min_ml > 0):
        index = range(1, n + 1)
        keep = np.ones(n, bool)
        if min_ml > 0:
            keep &= ndimage.sum(np.ones_like(labels), labels, index=index) * spacing**3 / 1000.0 >= min_ml
        if not keep.all():
            labels = np.where(np.isin(labels, np.flatnonzero(keep) + 1), labels, 0)
            labels, n = ndimage.label(labels > 0)
    if n == 0:
        z, y, x = np.unravel_index(int(np.argmax(probability)), probability.shape)
        return Detection(origin + np.array([x, y, z], float) * spacing, 0, peak, 0.0)
    mass = ndimage.sum(probability, labels, index=range(1, n + 1))
    best = int(np.argmax(mass)) + 1
    z, y, x = ndimage.center_of_mass(probability * (labels == best))
    volume = float((labels == best).sum()) * spacing**3 / 1000.0
    return Detection(origin + np.array([x, y, z], float) * spacing, n, peak, volume)


# ----------------------------------------------------------------------------------------- metrics

def dice(prediction: np.ndarray, truth: np.ndarray) -> float:
    p, t = prediction.astype(bool), truth.astype(bool)
    denominator = p.sum() + t.sum()
    return float(2.0 * (p & t).sum() / denominator) if denominator else 1.0


def centre_error_mm(detection: Detection, truth: np.ndarray, origin: np.ndarray, spacing: float) -> tuple[float, bool]:
    """Distance from the detected centre to the true tumour's centroid, and whether the detection counts as a hit:
    the detected centre lies within the true tumour's half extent (at least 10 mm) of its centroid."""
    zyx = np.argwhere(truth)
    centroid = origin + zyx.mean(axis=0)[::-1] * spacing
    extent = (zyx.max(axis=0) - zyx.min(axis=0) + 1) * spacing
    error = float(np.linalg.norm(detection.center_mm - centroid)) if detection.center_mm is not None else float("inf")
    return error, error <= max(10.0, float(extent.max()) / 2.0)
