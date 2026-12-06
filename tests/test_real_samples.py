"""Real-data tests (skipped when data/samples is absent): the objects of three public patients from IDC.

Fetch them with `python scripts/download_test_samples.py` (~0.8 GB). Layout-agnostic by design: the
tests flatten nothing and only rely on DICOM headers.
"""

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from pulmognosis.data.dicom import load_series, scan_folder
from pulmognosis.data.lung_pet_ct_dx import box_in_mm, choose_report, histology_from_finding, histology_from_id, read_box_report
from pulmognosis.data.raw_index import index_dicom_tree, patient_objects, patient_series
from pulmognosis.data.seg import find_seg_files, rasterise_seg, read_seg

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
needs_samples = pytest.mark.skipif(not (SAMPLES / "Lung_Dx-A0255").exists(), reason="run scripts/download_test_samples.py")


@pytest.fixture(scope="module")
def lung_dx():
    root = SAMPLES / "Lung_Dx-A0255"
    index = index_dicom_tree(root)
    return root, index, patient_series(index, "Lung_Dx-A0255")


@needs_samples
def test_index_groups_by_header_not_by_folder(lung_dx):
    root, index, series = lung_dx
    assert set(index["patient_id"]) == {"Lung_Dx-A0255"}
    assert set(index["modality"]) == {"CT", "PT", "SR"}
    # the screenshot CT has no geometry, so only the real CT and the PET are image series
    assert sorted((s.modality, s.num_slices) for s in series) == [("CT", 429), ("PT", 277)]
    assert len(patient_objects(index, "Lung_Dx-A0255", "SR")) == 2


@needs_samples
def test_both_srs_are_parsed_but_only_one_has_a_usable_ct(lung_dx):
    root, index, series = lung_dx
    reports = [read_box_report(p) for p in patient_objects(index, "Lung_Dx-A0255", "SR")["path"]]
    assert sorted(len(r.boxes) for r in reports) == [80, 121]
    chosen = choose_report(reports, series)
    assert chosen is not None
    report, ct = chosen
    assert len(report.boxes) == 121 and ct.num_slices == 429
    assert histology_from_finding(report.finding) == "adenocarcinoma" == histology_from_id("Lung_Dx-A0255")


@needs_samples
def test_box_centre_is_inside_the_ct_and_the_pet_shares_its_frame(lung_dx):
    root, index, series = lung_dx
    reports = [read_box_report(p) for p in patient_objects(index, "Lung_Dx-A0255", "SR")["path"]]
    report, ct = choose_report(reports, series)
    centre, extent = box_in_mm(report, ct)

    image = load_series(ct)
    index_xyz = image.TransformPhysicalPointToContinuousIndex(tuple(centre))
    assert all(0 <= i < n for i, n in zip(index_xyz, image.GetSize()))
    assert 5 < extent.min() and extent.max() < 150  # a lung tumour, in mm
    pet = next(s for s in series if s.modality == "PT")
    assert pet.frame_of_reference == ct.frame_of_reference  # no registration needed here

    # the centre must lie on tissue that is not air: HU well above the -1000 of empty lung/background
    k = np.rint(index_xyz).astype(int)
    assert sitk.GetArrayViewFromImage(image)[k[2], k[1], k[0]] > -900


@needs_samples
def test_nsclc_seg_rasterises_onto_its_ct():
    root = SAMPLES / "R01-080"
    series = scan_folder(root)
    diag = next(s for s in series if s.description == "THIN LUNG WINDOW")
    seg_path = find_seg_files(root)[0]
    ct = load_series(diag)

    mask = rasterise_seg(seg_path, ct)

    assert mask.shape == sitk.GetArrayViewFromImage(ct).shape
    assert int(mask.sum()) == 2973  # voxels measured independently on this patient
    zz, yy, xx = np.nonzero(mask)
    centroid_mm = ct.TransformContinuousIndexToPhysicalPoint((float(xx.mean()), float(yy.mean()), float(zz.mean())))
    assert np.allclose(centroid_mm, read_seg(seg_path).center_mm, atol=0.01)  # same tumour as the centroid reader
    hu = sitk.GetArrayViewFromImage(ct)[mask]
    assert -700 < hu.mean() < -200  # lung nodule: not heart (the ePAD default label) and not air


@needs_samples
def test_a_mask_on_another_study_is_refused_not_silently_misplaced():
    root = SAMPLES / "R01-080"
    series = scan_folder(root)
    pet_study_ct = load_series(next(s for s in series if s.description == "CT_SLICES"))
    with pytest.raises(ValueError):
        rasterise_seg(find_seg_files(root)[0], pet_study_ct)


# ------------------------------------------------------------------------- the U-Net's training volumes


def _seg_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_seg_dataset", Path(__file__).resolve().parents[1] / "scripts" / "build_seg_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_samples
def test_nsclc_segmentation_volume_keeps_the_tumour_where_the_radiologist_put_it():
    root = SAMPLES / "R01-080"
    volume, info = _seg_script().build_nsclc(index_dicom_tree(root), "R01-080", 1.5)
    assert volume.spacing == 1.5 and volume.ct.dtype == np.int16 and volume.mask.dtype == bool and volume.mask.shape == volume.ct.shape
    # the tumour survives the resampling: about the volume measured on the original grid (2973 voxels at the CT's own spacing)
    series = scan_folder(root)
    ct = load_series(next(s for s in series if s.uid == info["ct_series"]))
    original_ml = 2973 * float(np.prod(ct.GetSpacing())) / 1000.0
    assert volume.mask.sum() * 1.5**3 / 1000.0 == pytest.approx(original_ml, rel=0.25)
    # and it is at the same place in space
    zyx = np.argwhere(volume.mask).mean(axis=0)
    assert np.allclose(volume.index_to_mm(zyx), read_seg(find_seg_files(root)[0]).center_mm, atol=2.0)
    hu = volume.ct[volume.mask]
    assert -700 < hu.mean() < -200  # the same part-solid nodule as on the original grid, not air or heart


@needs_samples
def test_lidc_segmentation_volume_is_a_consensus_of_the_nodule_masks_on_the_patients_ct():
    root = SAMPLES / "LIDC-IDRI-0957"
    index = index_dicom_tree(root)
    volume, info = _seg_script().build_lidc(index, "LIDC-IDRI-0957", 1.5)
    assert volume.mask.any() and volume.mask.shape == volume.ct.shape and info["nodules"] >= 1
    assert info["annotations_skipped"] <= info["nodules"] * 4  # a few unreadable annotations are tolerated, not most of them
    ml = volume.mask.sum() * 1.5**3 / 1000.0
    assert 0.01 < ml < 30.0  # nodules, not a lung (litres) or a speck
    hu = volume.ct[volume.mask]
    assert -900 < hu.mean() < 200  # soft-tissue / part-solid nodules
    assert volume.ct.min() <= -900  # a chest CT with lung in it


@needs_samples
def test_a_volume_from_real_data_trains_the_unet_for_a_few_steps():
    """The real volume has the real size (hundreds of voxels per side): patch sampling, augmentation and one optimiser
    step must work on it (a tiny network, a handful of iterations; CPU)."""
    import torch

    from pulmognosis.segmentation.trainer import SegConfig, train_unet

    volume, _ = _seg_script().build_nsclc(index_dicom_tree(SAMPLES / "R01-080"), "R01-080", 1.5)
    cfg = SegConfig(iterations=3, batch_size=2, patch=(32, 32, 32), channels=(8, 16, 32), amp="off")
    model, history = train_unet([volume], cfg, torch.device("cpu"), log=lambda *_: None, log_every=1)
    assert len(history) == 3 and all(np.isfinite(h["loss"]) for h in history)


# ------------------------------------------------------------------------- the whole cube, PET included

def _build(dataset, patient_id, root):
    """The real build path of scripts/build_cubes.py on one patient's files."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_cubes", Path(__file__).resolve().parents[1] / "scripts" / "build_cubes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_patient(index_dicom_tree(root), patient_id, dataset, with_pet=True)


@needs_samples
def test_nsclc_cube_with_pet_registered_from_another_study_aligns_the_two_cts_around_the_tumour():
    cube = _build("nsclc", "R01-080", SAMPLES / "R01-080")
    info = cube.info
    assert info["pet_status"] == "registered", info  # the PET is in another study than the annotated CT
    assert info["registration_ok"] and {"registration_ncc_before", "registration_ncc_after"} <= set(info)
    assert info["registration_ncc_after"] >= 0.40 and info["registration_ncc_after"] - info["registration_ncc_before"] >= 0.20
    assert cube.pet is not None and cube.pet.shape == cube.ct.shape
    # R01-080's tumour is a part-solid nodule (centre HU about -540) and is NOT FDG-avid: the PET around it is lung background
    # (SUV ~0.5, measured on this patient), and the cube's hottest voxel is elsewhere. So "a hotspot at the centre" cannot be
    # the test of a correct registration; the local CT correlation above is, and the PET must simply be sane SUV values.
    assert np.isfinite(cube.pet).all() and 0.0 <= cube.pet.min() and cube.pet.max() < 40.0
    lung_background = np.median(cube.pet[cube.ct < -700])
    assert 0.2 < lung_background < 1.0  # lung is metabolically quiet: an SUV scale that is off by a factor would fail here
    assert 0.0 <= info["pet_suv_near_tumour"] < 2.0


@needs_samples
def test_lung_dx_cube_with_pet_in_the_same_frame_needs_no_registration():
    cube = _build("lung_dx", "Lung_Dx-A0255", SAMPLES / "Lung_Dx-A0255")
    assert cube.info["pet_status"] == "same frame of reference" and "registration_ok" not in cube.info
    assert cube.pet is not None and np.isfinite(cube.pet).all() and cube.pet.max() > 1.0
    assert cube.info["finding_matches_id"] is True  # the SR's finding agrees with the letter in the patient ID
