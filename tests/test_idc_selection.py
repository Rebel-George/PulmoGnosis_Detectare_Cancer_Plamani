"""Which IDC series are downloaded for each dataset (hand-built index mirroring the real one; no network)."""

import numpy as np
import pandas as pd

from pulmognosis.data.idc import (lung_dx_rows, select_lidc_idri, select_lung_dx_images, select_lung_dx_reports,
                                  select_nsclc_radiogenomics, size_report)


def _row(collection, patient, modality, series, study, analysis=None, mb=100.0, desc=""):
    return dict(collection_id=collection, PatientID=patient, Modality=modality, SeriesInstanceUID=series,
                StudyInstanceUID=study, analysis_result_id=analysis, series_size_MB=mb, SeriesDescription=desc)


def _lung_dx_index():
    rows = []
    # A0001: adenocarcinoma, PET, two CT series in the PET study (one annotated), one CT in another study
    rows += [_row("lung_pet_ct_dx", "Lung_Dx-A0001", "SR", "sr1", "s1", "lung_pet_ct_dx_annotations", 0.1),
             _row("lung_pet_ct_dx", "Lung_Dx-A0001", "CT", "ct-annotated", "s1"),
             _row("lung_pet_ct_dx", "Lung_Dx-A0001", "CT", "ct-other-recon", "s1"),
             _row("lung_pet_ct_dx", "Lung_Dx-A0001", "CT", "ct-old-study", "s2"),
             _row("lung_pet_ct_dx", "Lung_Dx-A0001", "PT", "pet1", "s1", mb=30)]
    # G0002: squamous, no PET
    rows += [_row("lung_pet_ct_dx", "Lung_Dx-G0002", "SR", "sr2", "s3", "lung_pet_ct_dx_annotations", 0.1),
             _row("lung_pet_ct_dx", "Lung_Dx-G0002", "CT", "ct-g2", "s3")]
    # B0003: small cell (excluded from the binary task), with PET
    rows += [_row("lung_pet_ct_dx", "Lung_Dx-B0003", "SR", "sr3", "s4", "lung_pet_ct_dx_annotations", 0.1),
             _row("lung_pet_ct_dx", "Lung_Dx-B0003", "CT", "ct-b3", "s4"), _row("lung_pet_ct_dx", "Lung_Dx-B0003", "PT", "pet3", "s4")]
    # an AI mask of the same patient must never be taken for a box report
    rows += [_row("lung_pet_ct_dx", "Lung_Dx-A0001", "SEG", "ai-seg", "s1", "bamf_aimi_annotations")]
    return pd.DataFrame(rows)


def test_lung_dx_phase_one_takes_only_the_box_reports_of_the_wanted_histologies():
    index = _lung_dx_index()
    reports = select_lung_dx_reports(index)
    assert sorted(reports["SeriesInstanceUID"]) == ["sr1", "sr2"]  # small cell and the AI mask are out
    assert sorted(select_lung_dx_reports(index, histologies=None)["SeriesInstanceUID"]) == ["sr1", "sr2", "sr3"]


def test_lung_dx_phase_two_takes_the_annotated_ct_the_pet_and_the_pet_study_ct_only():
    index = _lung_dx_index()
    chosen = select_lung_dx_images(index, {"ct-annotated", "ct-g2", "ct-b3"})
    # other reconstruction of the same exam is in the PET study, so it is kept (the PET is registered with a CT of that study);
    # the CT of another study is not; G0002 has no PET and is skipped by default; B0003 is small cell
    assert sorted(chosen["SeriesInstanceUID"]) == ["ct-annotated", "ct-other-recon", "pet1"]
    with_ct_only = select_lung_dx_images(index, {"ct-annotated", "ct-g2"}, only_with_pet=False)
    assert "ct-g2" in set(with_ct_only["SeriesInstanceUID"]) and "ct-old-study" not in set(with_ct_only["SeriesInstanceUID"])
    allowed = select_lung_dx_images(index, {"ct-b3"}, histologies=None, patients=["Lung_Dx-B0003"])  # small cell allowed
    assert sorted(allowed["SeriesInstanceUID"]) == ["ct-b3", "pet3"]


def test_all_histologies_option_keeps_small_cell():
    index = _lung_dx_index()
    rows = lung_dx_rows(index, histologies=None)
    assert "Lung_Dx-B0003" in set(rows["PatientID"]) and "Lung_Dx-B0003" not in set(lung_dx_rows(index)["PatientID"])


def test_lidc_selection_is_reproducible_and_only_uses_patients_with_one_ct_and_masks():
    rows = []
    for i in range(30):
        pid = f"LIDC-IDRI-{i:04d}"
        rows.append(_row("lidc_idri", pid, "CT", f"ct{i}", f"st{i}"))
        if i % 5 == 0:  # no mask
            continue
        rows.append(_row("lidc_idri", pid, "SEG", f"seg{i}", f"st{i}", "dicom_lidc_idri_nodules"))
        rows.append(_row("lidc_idri", pid, "SR", f"sr{i}", f"st{i}", "dicom_lidc_idri_nodules"))  # reader evaluations: not needed
    rows.append(_row("lidc_idri", "LIDC-IDRI-0001", "CT", "second-ct", "st-other"))  # two CTs: ambiguous, excluded
    index = pd.DataFrame(rows)
    a, b = select_lidc_idri(index, 8, seed=1), select_lidc_idri(index, 8, seed=1)
    assert a["SeriesInstanceUID"].tolist() == b["SeriesInstanceUID"].tolist()
    patients = set(a["PatientID"])
    assert len(patients) == 8 and "LIDC-IDRI-0001" not in patients and "LIDC-IDRI-0000" not in patients
    assert set(a["Modality"]) == {"CT", "SEG"} and a.groupby("PatientID")["Modality"].apply(lambda m: (m == "CT").sum()).eq(1).all()
    assert set(select_lidc_idri(index, 8, seed=2)["PatientID"]) != patients


def test_nsclc_selection_drops_ai_masks_and_uncorrected_pet():
    rows = [_row("nsclc_radiogenomics", "R01-001", "CT", "ct", "s"), _row("nsclc_radiogenomics", "R01-001", "SEG", "seg", "s"),
            _row("nsclc_radiogenomics", "R01-001", "SEG", "ai", "s", "bamf_aimi_annotations"),
            _row("nsclc_radiogenomics", "R01-001", "PT", "ac", "s2", desc="TORSO_3D_AC"),
            _row("nsclc_radiogenomics", "R01-001", "PT", "nac", "s2", desc="TORSO_3D_NAC"),
            _row("nsclc_radiogenomics", "R01-002", "CT", "ct2", "s")]  # no mask: not selected
    chosen = select_nsclc_radiogenomics(pd.DataFrame(rows))
    assert sorted(chosen["SeriesInstanceUID"]) == ["ac", "ct", "seg"]
    assert size_report(chosen).loc["TOTAL", "series"] == 3
