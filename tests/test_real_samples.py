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
