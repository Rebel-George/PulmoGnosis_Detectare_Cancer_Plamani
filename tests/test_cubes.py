"""Header index, cube builder (CT + PET) and Lung-PET-CT-Dx helpers on the synthetic phantom."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import pytest

from pulmognosis.data.cubes import Cube, build_nsclc_cube, study_ct_of_pet
from pulmognosis.data.dicom import SeriesInfo, scan_folder
from pulmognosis.data.lung_pet_ct_dx import (BoxReport, TumourBox, choose_report, histology_from_finding,
                                             histology_from_id, read_clinical)
from pulmognosis.data.raw_index import index_dicom_tree, load_or_build_index, patient_objects, patient_series
from pulmognosis.data.seg import find_seg_files, rasterise_seg, read_seg
from pulmognosis.data.synthetic import TEST, TUMOUR_CENTER_MM, TUMOUR_SUV, write_demo_case
from pulmognosis.pipeline import MODEL_PATCH_SIZE

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_index_reads_patients_from_headers_whatever_the_folder_names(tmp_path):
    write_demo_case(tmp_path / "some" / "odd" / "layout", TEST)
    index = index_dicom_tree(tmp_path)
    assert set(index["patient_id"]) == {"DEMO-001"}
    assert index.groupby("modality").size().to_dict() == {"CT": 60, "PT": 30, "SEG": 1}
    seg = patient_objects(index, "DEMO-001", "SEG").iloc[0]
    ct_uid = next(s.uid for s in patient_series(index, "DEMO-001") if s.modality == "CT")
    assert seg["referenced_series"] == ct_uid  # the SEG says which CT it was drawn on
    series = patient_series(index, "DEMO-001")
    assert sorted((s.modality, s.num_slices) for s in series) == [("CT", 60), ("PT", 30)]
    assert all(s.frame_of_reference and s.study_uid for s in series)


def test_index_cache_round_trip(tmp_path):
    write_demo_case(tmp_path / "raw", TEST)
    cache = tmp_path / "idx.csv"
    first = load_or_build_index(tmp_path / "raw", cache)
    second = load_or_build_index(tmp_path / "raw", cache)  # read back from the CSV
    assert cache.exists() and len(first) == len(second)
    assert second["has_position"].dtype == bool and set(second["modality"]) == {"CT", "PT", "SEG"}


def test_rasterised_seg_matches_the_phantom_tumour(tmp_path):
    from pulmognosis.data.dicom import load_series, pick_series

    root = write_demo_case(tmp_path, TEST)
    ct = load_series(pick_series(scan_folder(root), "CT"))
    mask = rasterise_seg(find_seg_files(root)[0], ct)
    zz, yy, xx = np.nonzero(mask)
    centroid = ct.TransformContinuousIndexToPhysicalPoint((float(xx.mean()), float(yy.mean()), float(zz.mean())))
    assert np.allclose(centroid, TUMOUR_CENTER_MM, atol=1.5)
    assert np.allclose(centroid, read_seg(find_seg_files(root)[0]).center_mm, atol=1e-6)  # same as the centroid reader
    sx, sy, sz = ct.GetSpacing()
    expected_ml = 4 / 3 * np.pi * 14.0**3 / 1000  # the phantom tumour has a 14 mm radius
    assert abs(mask.sum() * sx * sy * sz / 1000 - expected_ml) / expected_ml < 0.25


def test_nsclc_cube_has_pet_in_the_same_frame_and_the_hotspot_at_the_centre(tmp_path):
    root = write_demo_case(tmp_path, TEST)
    series = scan_folder(root)
    cube = build_nsclc_cube(series, read_seg(find_seg_files(root)[0]))
    assert cube.ct.shape == cube.pet.shape == (MODEL_PATCH_SIZE,) * 3
    assert cube.info["pet_status"] == "same frame of reference"  # phantom CT and PET share one frame
    mid = MODEL_PATCH_SIZE // 2
    assert cube.pet[mid, mid, mid] == pytest.approx(TUMOUR_SUV, rel=0.1)
    assert cube.info["pet_suv_near_tumour"] == pytest.approx(TUMOUR_SUV, rel=0.1)


def test_pet_of_another_study_without_its_own_ct_is_left_out_not_misaligned(tmp_path):
    root = write_demo_case(tmp_path, TEST)
    series = scan_folder(root)
    for s in series:
        if s.modality == "PT":  # pretend the PET was acquired in another study and frame
            s.study_uid, s.frame_of_reference = "other-study", "other-frame"
    cube = build_nsclc_cube(series, read_seg(find_seg_files(root)[0]))
    assert cube.pet is None and "no CT in that study" in cube.info["pet_status"]
    assert cube.ct.shape == (MODEL_PATCH_SIZE,) * 3  # the CT cube is still produced


def test_pet_study_ct_is_found_by_study_and_frame():
    mk = lambda modality, study, frame, n: SeriesInfo(uid=f"{modality}{study}{n}", modality=modality, description="",
                                                      study_uid=study, frame_of_reference=frame,
                                                      files=[Path(f"{i}.dcm") for i in range(n)])
    pet = mk("PT", "S2", "F2", 30)
    other_ct, own_ct = mk("CT", "S1", "F1", 200), mk("CT", "S2", "F2", 100)
    # no files exist on disk here, so axial orientation cannot be read: check only the selection rule
    import pulmognosis.data.cubes as cubes

    original = cubes.is_axial
    cubes.is_axial = lambda s: True
    try:
        assert study_ct_of_pet([other_ct, own_ct, pet], pet) is own_ct
        assert study_ct_of_pet([other_ct, pet], pet) is None
    finally:
        cubes.is_axial = original


def test_cube_round_trip_with_and_without_pet(tmp_path):
    cube = Cube(np.full((4, 4, 4), -500.0), np.ones((4, 4, 4)), np.zeros(3), np.ones(3))
    cube.save(tmp_path / "a.npz")
    Cube(cube.ct, None, cube.center_mm, cube.extent_mm).save(tmp_path / "b.npz")
    with np.load(tmp_path / "a.npz") as z:
        assert bool(z["has_pet"]) and z["pet"].dtype == np.float16
    with np.load(tmp_path / "b.npz") as z:
        assert not bool(z["has_pet"]) and "pet" not in z.files


def test_build_cubes_script_builds_from_the_index_and_logs(tmp_path):
    build = _load_script("build_cubes")
    write_demo_case(tmp_path / "raw" / "whatever", TEST)
    info = build.build_one(tmp_path / "raw", tmp_path / "out" / "DEMO-001.npz")
    assert info["ct_choice"] == "referenced by SEG" and info["pet_status"] == "same frame of reference"
    with np.load(tmp_path / "out" / "DEMO-001.npz") as z:
        assert z["ct"].shape == z["pet"].shape == (128, 128, 128) and bool(z["has_pet"])
        assert np.allclose(z["center_mm"], TUMOUR_CENTER_MM, atol=1.0)


def test_histology_helpers():
    assert histology_from_id("Lung_Dx-G0012") == "squamous" and histology_from_id("A0001") == "adenocarcinoma"
    assert histology_from_id("Lung_Dx-B0042") == "small_cell" and histology_from_id("Lung_Dx-X1") is None
    assert histology_from_finding("Squamous Cell Carcinoma") == "squamous"
    assert histology_from_finding("Adenocarcinoma") == "adenocarcinoma"
    assert histology_from_finding("") is None


def _report(ct_uid, n):
    return BoxReport(Path("x.dcm"), "P", ct_uid, [TumourBox("sop", 0, 0, 1, 1, "Adenocarcinoma")] * n)


def test_report_choice_prefers_the_ct_that_shares_the_pets_frame_then_more_slices():
    mk = lambda uid, modality, frame, n: SeriesInfo(uid=uid, modality=modality, description="", frame_of_reference=frame,
                                                    files=[Path(f"{uid}{i}") for i in range(n)])
    series = [mk("ctA", "CT", "F1", 250), mk("ctB", "CT", "F2", 429), mk("pet", "PT", "F2", 277)]
    report, ct = choose_report([_report("ctA", 80), _report("ctB", 121)], series)
    assert ct.uid == "ctB" and len(report.boxes) == 121
    # without a PET, the CT with more slices wins
    assert choose_report([_report("ctA", 80), _report("ctB", 121)], series[:2])[1].uid == "ctB"
    # a report whose CT has no geometry (not among the series) is unusable
    assert choose_report([_report("screenshot", 50)], series) is None
    report, ct = choose_report([_report("screenshot", 50), _report("ctA", 80)], series)
    assert ct.uid == "ctA"


def test_lung_dx_clinical_table_maps_ids_sex_and_smoking(tmp_path):
    pd.DataFrame({"No.": [1, 2, 3], "NewPatientID": ["A0001", "G0002", "B0003"], "Sex": ["M", "F", "x"],
                  "Age": [58.0, 61.0, 70.0], "weight (kg)": [65, 55, 70], "T-Stage": ["2b", 3, "1c"], "N-Stage": [3, 1, 0],
                  "Ｍ-Stage": ["1b", 0, 0], "Histopathological grading": ["G3", None, "G2"],
                  "Smoking History": [1, 0, 1]}).to_excel(tmp_path / "statistics-clinical-20201221.xlsx", index=False)
    table = read_clinical(tmp_path)
    assert list(table["patient_id"]) == ["Lung_Dx-A0001", "Lung_Dx-G0002", "Lung_Dx-B0003"]
    assert list(table["histology"]) == ["adenocarcinoma", "squamous", "small_cell"]
    assert table["sex"].tolist()[:2] == ["M", "F"] and pd.isna(table["sex"].iloc[2])
    assert table["smoking_ever"].tolist() == [1, 0, 1] and set(table["site"]) == {"LungDx"}
