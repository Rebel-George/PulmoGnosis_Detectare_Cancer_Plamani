"""Training cubes: CT (and PET) in a fixed window around the tumour, for NSCLC-Radiogenomics and Lung-PET-CT-Dx.

Every cube is `MODEL_PATCH_SIZE`³ voxels of `MODEL_SPACING_MM`, centred on a radiologist's annotation:
the SEG mask centroid (NSCLC-Radiogenomics) or the centre of the 3D box (Lung-PET-CT-Dx). Three PET cases:

- the PET shares the CT's frame of reference (Lung-PET-CT-Dx, some NSCLC patients): read it directly;
- the PET is in another study (most NSCLC patients, whose mask is drawn on a different CT): register the
  PET/CT study's own CT onto the annotated CT and carry the PET through the same transform;
- no usable PET: the cube has no PET channel and `has_pet` is False.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

from pulmognosis.data.dicom import SeriesInfo, load_series, pick_series, read_header
from pulmognosis.data.lung_pet_ct_dx import BoxReport, box_in_mm
from pulmognosis.data.seg import SegMask
from pulmognosis.pipeline import MODEL_PATCH_SIZE, MODEL_SPACING_MM, Case, extract_model_patch_mm
from pulmognosis.preprocessing.intensity import suv_scale_factor
from pulmognosis.preprocessing.registration import needs_registration, register_rigid
from pulmognosis.preprocessing.spatial import resample_around

UPTAKE_RADIUS_MM = 25.0  # the PET hotspot is looked for this close to the tumour centre (quality report only)


@dataclass
class Cube:
    """What is saved per patient."""

    ct: np.ndarray  # HU, (z, y, x)
    pet: np.ndarray | None  # SUV, same shape, None without a usable PET
    center_mm: np.ndarray
    extent_mm: np.ndarray
    info: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        arrays = {"ct": self.ct.astype(np.float16), "center_mm": self.center_mm, "extent_mm": self.extent_mm,
                  "patch_spacing_mm": MODEL_SPACING_MM, "has_pet": self.pet is not None}
        if self.pet is not None:
            arrays["pet"] = self.pet.astype(np.float16)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)


def is_axial(series: SeriesInfo) -> bool:
    """False for coronal / sagittal reformats (their slices are not stacked along z)."""
    ds = pydicom.dcmread(series.files[0], stop_before_pixels=True, specific_tags=["ImageOrientationPatient"])
    orientation = np.array(ds.ImageOrientationPatient, dtype=float)
    return abs(float(np.cross(orientation[:3], orientation[3:])[2])) > 0.9


def study_ct_of_pet(series: list[SeriesInfo], pet: SeriesInfo) -> SeriesInfo | None:
    """The PET/CT study's own axial CT: same frame of reference as the PET, the one with the most slices."""
    candidates = [s for s in series if s.modality == "CT" and s.frame_of_reference == pet.frame_of_reference
                  and pet.frame_of_reference and s.study_uid == pet.study_uid and is_axial(s)]
    return max(candidates, key=lambda s: s.num_slices) if candidates else None


def load_pet_suv(pet: SeriesInfo) -> tuple[sitk.Image | None, str]:
    """The PET in SUV on its native grid, or (None, reason) when the header cannot convert it."""
    image = load_series(pet)
    try:
        return image * suv_scale_factor(read_header(pet)), ""
    except ValueError as exc:
        return None, f"no SUV: {exc}"


def _uptake_near_centre(pet_cube: np.ndarray) -> float:
    """Highest SUV within UPTAKE_RADIUS_MM of the cube centre."""
    n = pet_cube.shape[0]
    zz, yy, xx = np.indices(pet_cube.shape)
    radius = np.sqrt(((zz - (n - 1) / 2) ** 2 + (yy - (n - 1) / 2) ** 2 + (xx - (n - 1) / 2) ** 2)) * MODEL_SPACING_MM
    return float(pet_cube[radius <= UPTAKE_RADIUS_MM].max())


def _pet_channel(series: list[SeriesInfo], ct: SeriesInfo, ct_image: sitk.Image, center_mm, info: dict,
                 registration_seed: int = 0) -> np.ndarray | None:
    """PET cube for the annotated CT `ct`, or None; fills the PET and registration fields of `info`."""
    pet = pick_series(series, "PT")
    if pet is None:
        info["pet_status"] = "no PET"
        return None
    pet_image, problem = load_pet_suv(pet)
    if pet_image is None:
        info["pet_status"] = problem
        return None

    transform = None
    if needs_registration(ct, pet):
        moving_series = study_ct_of_pet(series, pet)
        if moving_series is None:
            info["pet_status"] = "PET in another study and no CT in that study to register"
            return None
        t0 = time.time()
        result = register_rigid(ct_image, load_series(moving_series), center_mm=tuple(center_mm), seed=registration_seed)
        info.update(registration_seconds=round(time.time() - t0, 1), registration_ok=result.ok,
                    registration_note=result.note, registration_displacement_mm=round(result.displacement_mm, 1),
                    registration_rotation_deg=round(result.rotation_deg, 1),
                    registration_mi_start=round(result.metric_start, 4), registration_mi_end=round(result.metric_end, 4),
                    registration_ncc_before=round(result.ncc_before, 3), registration_ncc_after=round(result.ncc_after, 3))
        if not result.ok:
            info["pet_status"] = f"registration failed: {result.note}"
            return None
        transform = result.transform
        info["pet_status"] = "registered"
    else:
        info["pet_status"] = "same frame of reference"

    cube = resample_around(pet_image, tuple(center_mm), MODEL_PATCH_SIZE, MODEL_SPACING_MM, ct_image.GetDirection(),
                           default_value=0.0, transform=transform)
    info["pet_suv_near_tumour"] = round(_uptake_near_centre(cube), 2)
    return cube


def _finish(ct_info: SeriesInfo, ct_image: sitk.Image, center_mm, extent_mm, series, with_pet, how: str,
            registration_seed: int) -> Cube:
    ct_cube, _ = extract_model_patch_mm(Case(ct=ct_image, pet=None), center_mm)
    info = {
        "ct_series": ct_info.uid, "ct_choice": how, "ct_slices": ct_info.num_slices,
        "ct_spacing_mm": "x".join(f"{v:.2f}" for v in ct_image.GetSpacing()),
        "tumour_extent_mm": "x".join(f"{v:.0f}" for v in extent_mm),
        "center_hu": float(ct_cube[(MODEL_PATCH_SIZE // 2,) * 3]),
        "pet_status": "not used",
    }
    pet_cube = _pet_channel(series, ct_info, ct_image, center_mm, info, registration_seed) if with_pet else None
    return Cube(ct_cube, pet_cube, np.asarray(center_mm, float), np.asarray(extent_mm, float), info)


def build_nsclc_cube(series: list[SeriesInfo], mask: SegMask, with_pet: bool = True, registration_seed: int = 0) -> Cube:
    """Cube for an NSCLC-Radiogenomics patient from its image series and its SEG mask."""
    ct = next((s for s in series if s.uid == mask.referenced_series_uid), None)
    how = "referenced by SEG"
    if ct is None:  # fall back to the largest CT of the SEG's study
        in_study = [s for s in series if s.modality == "CT" and mask.study_uid and s.study_uid == mask.study_uid]
        ct = pick_series(in_study or series, "CT")
        how = "largest CT in SEG study" if in_study else "largest CT"
    if ct is None:
        raise ValueError("no CT series")
    return _finish(ct, load_series(ct), mask.center_mm, mask.extent_mm, series, with_pet, how, registration_seed)


def build_lung_dx_cube(series: list[SeriesInfo], report: BoxReport, ct: SeriesInfo, with_pet: bool = True,
                       registration_seed: int = 0) -> Cube:
    """Cube for a Lung-PET-CT-Dx patient from the CT its boxes were drawn on."""
    center, extent = box_in_mm(report, ct)
    return _finish(ct, load_series(ct), center, extent, series, with_pet, "SR boxes' CT", registration_seed)


def cube_figure(cube: Cube, title: str = ""):
    """Quality-control picture: axial / coronal / sagittal CT through the cube centre, PET as a hot overlay."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pulmognosis.preprocessing.intensity import WINDOWS, window

    n = MODEL_PATCH_SIZE // 2
    views = [("axial", lambda a: a[n]), ("coronal", lambda a: a[:, n]), ("sagittal", lambda a: a[:, :, n])]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for ax, (name, take) in zip(axes, views):
        ax.imshow(window(take(cube.ct), *WINDOWS["lung"]), cmap="gray", vmin=0, vmax=1, origin="upper" if name == "axial" else "lower")
        if cube.pet is not None:
            overlay = np.ma.masked_less(take(cube.pet), 2.0)
            ax.imshow(overlay, cmap="hot", vmin=2.0, vmax=max(float(cube.pet.max()), 2.1), alpha=0.5,
                      origin="upper" if name == "axial" else "lower")
        ax.axhline(n, color="#00e5ff", lw=0.6)
        ax.axvline(n, color="#00e5ff", lw=0.6)
        ax.set_title(name, fontsize=9)
        ax.set_axis_off()
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig
