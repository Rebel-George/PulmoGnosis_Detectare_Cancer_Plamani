"""Rigid CT-to-CT registration: bring a PET from its own study into the frame of the diagnostic CT.

In NSCLC-Radiogenomics the tumour mask is drawn on a diagnostic CT, while the PET belongs to a later
PET/CT study with another patient position (another frame of reference). Physical coordinates then do
not match, so the PET/CT's own CT is registered onto the diagnostic CT, and the same transform is
applied to the PET (the two share one frame of reference).

SimpleITK convention: the transform maps points of the FIXED image (here the diagnostic CT) to points
of the MOVING image (the PET/CT's CT). `sitk.Resample(moving, reference=fixed, transform)` therefore
brings the moving image onto the fixed grid.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk

logger = logging.getLogger(__name__)

# Quality check (heuristic thresholds, derived from one real patient and a phantom: tune them on the
# distribution over all patients, which `scripts/build_cubes.py` logs). Two scans of one patient on
# different days start on independent coordinate origins, so a large displacement is normal and
# is NOT used as a failure criterion; what matters is whether the anatomy lines up afterwards.
MIN_NCC_AFTER = 0.40  # correlation of the two CTs around the tumour after registration
MIN_NCC_GAIN = 0.20  # ... and how much it must improve over no registration
MAX_ROTATION_DEG = 25.0


@dataclass
class RegistrationResult:
    transform: sitk.Transform  # fixed (diagnostic CT) point -> moving (PET/CT CT) point
    displacement_mm: float  # how far the transform moves the region-of-interest centre (informational)
    rotation_deg: float
    metric_start: float  # negative mutual information at the starting point (lower = better aligned)
    metric_end: float
    ncc_before: float  # CT correlation in the region around the tumour, without / with the transform
    ncc_after: float
    ok: bool
    note: str


def needs_registration(ct, pet) -> bool:
    """True unless CT and PET are known to share one frame of reference (then physical coordinates agree)."""
    return not (ct.frame_of_reference and ct.frame_of_reference == pet.frame_of_reference)


def _clip(image: sitk.Image) -> sitk.Image:
    return sitk.Clamp(sitk.Cast(image, sitk.sitkFloat32), sitk.sitkFloat32, -1024.0, 1024.0)


def _isotropic(image: sitk.Image, spacing_mm: float) -> sitk.Image:
    """Smoothed copy on a cubic grid, for the coarse stages."""
    size = [max(int(round(n * s / spacing_mm)), 1) for n, s in zip(image.GetSize(), image.GetSpacing())]
    smoothed = sitk.SmoothingRecursiveGaussian(image, spacing_mm / 2.0)
    return sitk.Resample(smoothed, size, sitk.Transform(), sitk.sitkLinear, image.GetOrigin(),
                         (spacing_mm,) * 3, image.GetDirection(), -1024.0, sitk.sitkFloat32)


def _as_euler(transform: sitk.Transform) -> sitk.Euler3DTransform:
    euler = sitk.Euler3DTransform()
    euler.SetFixedParameters(transform.GetFixedParameters())
    euler.SetParameters(transform.GetParameters())
    return euler


def rotation_angle_deg(transform: sitk.Transform) -> float:
    matrix = np.array(_as_euler(transform).GetMatrix()).reshape(3, 3)
    return float(np.degrees(np.arccos(np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0))))


def _method(sampling: float, seed: int) -> sitk.ImageRegistrationMethod:
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(sampling, seed)
    method.SetInterpolator(sitk.sitkLinear)
    return method


def _metric(fixed: sitk.Image, moving: sitk.Image, transform: sitk.Transform, sampling: float, seed: int) -> float:
    """Negative mutual information (lower is better); infinity when the images do not overlap at all."""
    method = _method(sampling, seed)
    method.SetInitialTransform(transform, inPlace=False)
    try:
        return float(method.MetricEvaluate(fixed, moving))
    except RuntimeError:  # ITK: "all samples map outside the moving image"
        return float("inf")


def _optimise(fixed, moving, initial, shrink, sigmas, learning_rate, min_step, iterations, sampling, seed):
    """Regular-step gradient descent: steps are bounded (about `learning_rate` mm at first, halved on every
    reversal), unlike estimated learning rates, which can fling a small region outside the moving image."""
    method = _method(sampling, seed)
    method.SetOptimizerAsRegularStepGradientDescent(learningRate=learning_rate, minStep=min_step,
                                                    numberOfIterations=iterations, relaxationFactor=0.5,
                                                    gradientMagnitudeTolerance=1e-8)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel(shrink)
    method.SetSmoothingSigmasPerLevel(sigmas)
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetInitialTransform(initial, inPlace=False)
    return _as_euler(method.Execute(fixed, moving))


def _initial_transform(fixed: sitk.Image, moving: sitk.Image, sampling: float, seed: int,
                       z_search_mm: float = 150.0, step_mm: float = 10.0, margin: float = 0.1) -> sitk.Euler3DTransform:
    """Centres of mass first, then a search for the slab position along z: two scans of one patient often
    cover different lengths of the body, and mutual information alone cannot climb out of that.

    A shifted position replaces the centre-of-mass start only if its score is better by at least `margin`
    (relative): where the score is flat along z (little anatomy variation), noise must not pick a shift.
    """
    shift = lambda image: sitk.Clamp(image, sitk.sitkFloat32, -1024.0, 1024.0) + 1024.0  # air = 0, so mass = body
    start = _as_euler(sitk.CenteredTransformInitializer(
        shift(fixed), shift(moving), sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS))
    start_value = _metric(fixed, moving, start, sampling, seed)
    best, best_value = start, start_value
    for dz in np.arange(-z_search_mm, z_search_mm + step_mm / 2, step_mm):
        candidate = sitk.Euler3DTransform(start)
        tx, ty, tz = start.GetTranslation()
        candidate.SetTranslation((tx, ty, tz + float(dz)))
        value = _metric(fixed, moving, candidate, sampling, seed)
        if value < best_value:
            best, best_value = candidate, value
    if np.isfinite(start_value) and best_value > start_value - margin * abs(start_value):
        return start
    return best


def _roi_ncc(fixed: sitk.Image, moving: sitk.Image, transform: sitk.Transform, centre, roi_mm: float = 160.0) -> float:
    """Normalised cross-correlation of the two CTs on a cube around `centre`, over voxels inside both scans."""
    from pulmognosis.preprocessing.spatial import resample_around_image, to_array

    size = int(round(roi_mm / 1.5))
    a = to_array(resample_around_image(fixed, centre, size, 1.5, default_value=np.nan))
    b = to_array(resample_around_image(moving, centre, size, 1.5, default_value=np.nan, transform=transform))
    both = np.isfinite(a) & np.isfinite(b)
    if both.sum() < 1000:  # almost no overlap
        return -1.0
    a, b = a[both], b[both]
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def register_rigid(
    fixed: sitk.Image,
    moving: sitk.Image,
    center_mm: tuple[float, float, float] | None = None,
    roi_mm: float = 160.0,
    seed: int = 0,
) -> RegistrationResult:
    """Rigid (6 degrees of freedom) registration of `moving` onto `fixed`, both CT in HU.

    Stage 1 works on both whole volumes at 4 mm, then 2 mm. If `center_mm` (e.g. the tumour centre in
    the fixed frame) is given, stage 2 refines on a `roi_mm` cube around it at 1.5 mm: the tumour
    region matters more than the whole body, and the body is not rigid (arms, breathing, posture).
    """
    fixed_c, moving_c = _clip(fixed), _clip(moving)
    coarse_f, coarse_m = _isotropic(fixed_c, 4.0), _isotropic(moving_c, 4.0)
    notes: list[str] = []

    def stage(name, fixed_img, moving_img, initial, **settings):
        """One optimisation stage; if it fails, keep the previous transform and say so in the report."""
        t0 = time.time()
        try:
            result = _optimise(fixed_img, moving_img, initial, seed=seed, **settings)
        except RuntimeError as exc:
            notes.append(f"{name} stage failed ({str(exc).splitlines()[0][:60]})")
            logger.warning("registration %s stage failed: %s", name, exc)
            return initial
        logger.info("registration %s stage done in %.0fs", name, time.time() - t0)
        return result

    t0 = time.time()
    start = _initial_transform(coarse_f, coarse_m, sampling=0.2, seed=seed)
    logger.info("registration initial position found in %.0fs", time.time() - t0)
    transform = stage("coarse", coarse_f, coarse_m, start, shrink=[2, 1], sigmas=[2.0, 0.0],
                      learning_rate=4.0, min_step=0.05, iterations=200, sampling=0.2)
    mid_f, mid_m = _isotropic(fixed_c, 2.0), _isotropic(moving_c, 2.0)
    transform = stage("fine", mid_f, mid_m, transform, shrink=[1], sigmas=[0.0],
                      learning_rate=1.0, min_step=0.01, iterations=150, sampling=0.1)

    reference_f, reference_m = mid_f, mid_m
    if center_mm is not None:
        from pulmognosis.preprocessing.spatial import resample_around_image

        size = int(round(roi_mm / 1.5))
        roi_f = resample_around_image(fixed_c, center_mm, size, 1.5, default_value=-1024.0)
        transform = stage("tumour-region", roi_f, moving_c, transform, shrink=[1], sigmas=[0.0],
                          learning_rate=0.5, min_step=0.005, iterations=150, sampling=0.15)
        reference_f, reference_m = roi_f, moving_c

    centre = center_mm if center_mm is not None else fixed.TransformContinuousIndexToPhysicalPoint(
        [(n - 1) / 2.0 for n in fixed.GetSize()])
    displacement = float(np.linalg.norm(np.array(transform.TransformPoint(centre)) - np.array(centre)))
    rotation = rotation_angle_deg(transform)
    metric_start = _metric(reference_f, reference_m, sitk.Euler3DTransform(), 0.2, seed)
    metric_end = _metric(reference_f, reference_m, transform, 0.2, seed)
    ncc_before = _roi_ncc(fixed_c, moving_c, sitk.Euler3DTransform(), centre)
    ncc_after = _roi_ncc(fixed_c, moving_c, transform, centre)

    problems = list(notes)
    if not metric_end < metric_start:
        problems.append("mutual information did not improve")
    if ncc_after < MIN_NCC_AFTER or ncc_after - ncc_before < MIN_NCC_GAIN:
        problems.append(f"CT correlation {ncc_before:.2f} -> {ncc_after:.2f}")
    if rotation > MAX_ROTATION_DEG:
        problems.append(f"rotation {rotation:.0f} deg")
    return RegistrationResult(transform, displacement, rotation, metric_start, metric_end, ncc_before, ncc_after,
                              not problems, "; ".join(problems) if problems else "ok")
