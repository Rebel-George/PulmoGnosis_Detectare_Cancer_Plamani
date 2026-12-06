"""CT-to-CT rigid registration on a phantom with a known motion, and the PET transform direction."""

import numpy as np
import pytest
import SimpleITK as sitk

from pulmognosis.data.dicom import SeriesInfo
from pulmognosis.data.synthetic import TEST, ct_slice_hu
from pulmognosis.preprocessing.registration import needs_registration, register_rigid, rotation_angle_deg
from pulmognosis.preprocessing.spatial import resample_around, resample_to_reference, to_array


def _phantom_ct(seed=0) -> sitk.Image:
    rng = np.random.default_rng(seed)
    volume = np.stack([ct_slice_hu(TEST, k, rng) for k in range(TEST.ct_shape_zyx[0])]).astype(np.float32)
    image = sitk.GetImageFromArray(volume)
    sz, sy, sx = TEST.ct_spacing_zyx
    image.SetSpacing((sx, sy, sz))
    nz, ny, nx = TEST.ct_shape_zyx
    image.SetOrigin((-(nx - 1) / 2 * sx, -(ny - 1) / 2 * sy, -(nz - 1) / 2 * sz))
    return image


def _moved(fixed: sitk.Image, shift_mm, angle_deg) -> tuple[sitk.Image, sitk.Transform]:
    """A copy of `fixed` seen in a different patient position, plus the transform that maps a fixed point to the moving one."""
    true = sitk.Euler3DTransform()
    true.SetCenter((0.0, 0.0, 0.0))
    true.SetRotation(0.0, 0.0, float(np.radians(angle_deg)))
    true.SetTranslation(tuple(float(s) for s in shift_mm))
    grid = sitk.Image(fixed.GetSize(), sitk.sitkFloat32)
    grid.CopyInformation(fixed)
    # moving(true(p)) = fixed(p)  =>  moving = fixed resampled through the inverse
    moving = sitk.Resample(fixed, grid, true.GetInverse(), sitk.sitkLinear, -1000.0)
    return moving, true


def test_registration_recovers_a_known_rigid_motion():
    fixed = _phantom_ct()
    moving, true = _moved(fixed, shift_mm=(12.0, -9.0, 7.0), angle_deg=6.0)

    result = register_rigid(fixed, moving, center_mm=(-60.0, 10.0, 0.0), roi_mm=100.0)

    assert result.ok, result.note
    assert result.metric_end < result.metric_start
    errors = [np.linalg.norm(np.array(result.transform.TransformPoint(p)) - np.array(true.TransformPoint(p)))
              for p in [(-60.0, 10.0, 0.0), (40.0, -20.0, 10.0), (0.0, 50.0, -30.0), (-80.0, -40.0, 20.0)]]
    assert max(errors) < 4.0, errors  # a couple of voxels (the phantom's voxels are 2-2.5 mm)


def test_transform_direction_brings_the_moving_image_onto_the_fixed_grid():
    fixed = _phantom_ct()
    moving, true = _moved(fixed, shift_mm=(15.0, 0.0, 0.0), angle_deg=0.0)
    reference = sitk.Image(fixed.GetSize(), sitk.sitkFloat32)
    reference.CopyInformation(fixed)

    back = resample_to_reference(moving, reference, sitk.sitkLinear, -1000.0, transform=true)

    inside = (to_array(fixed) > -900) & (to_array(back) > -900)
    assert np.abs(to_array(fixed)[inside] - to_array(back)[inside]).mean() < 40.0  # noise is 15 HU, edges differ a little
    # and the opposite direction does not: that is the mistake this guards against
    wrong = resample_to_reference(moving, reference, sitk.sitkLinear, -1000.0, transform=true.GetInverse())
    assert np.abs(to_array(fixed)[inside] - to_array(wrong)[inside]).mean() > 100.0


def test_resample_around_reads_a_cube_through_a_transform():
    fixed = _phantom_ct()
    moving, true = _moved(fixed, shift_mm=(20.0, 10.0, 0.0), angle_deg=0.0)
    tumour = (-60.0, 10.0, 0.0)
    direct = resample_around(fixed, tumour, 32, 1.5, default_value=-1000.0)
    through = resample_around(moving, tumour, 32, 1.5, default_value=-1000.0, transform=true)
    assert np.corrcoef(direct.ravel(), through.ravel())[0, 1] > 0.97


def test_rotation_angle_of_a_known_rotation():
    t = sitk.Euler3DTransform()
    t.SetRotation(0.0, 0.0, float(np.radians(10.0)))
    assert rotation_angle_deg(t) == pytest.approx(10.0, abs=1e-6)


def test_registration_is_needed_only_when_frames_of_reference_differ():
    mk = lambda frame: SeriesInfo(uid="u", modality="CT", description="", frame_of_reference=frame)
    assert not needs_registration(mk("1.2.3"), mk("1.2.3"))
    assert needs_registration(mk("1.2.3"), mk("1.2.4"))
    assert needs_registration(mk(""), mk(""))  # unknown frame: cannot assume alignment
