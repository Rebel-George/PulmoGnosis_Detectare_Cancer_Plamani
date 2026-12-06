"""Selective downloads from NCI Imaging Data Commons (the same data as TCIA) with `idc-index`.

Only the series the project uses are selected, so the download fits the
storage budget (see PLAN.md §3.6). The index is a pandas DataFrame with one
row per series (collection_id, PatientID, StudyInstanceUID, SeriesInstanceUID,
Modality, SeriesDescription, series_size_MB, ...).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NSCLC_RADIOGENOMICS = "nsclc_radiogenomics"
# Patient / study / series folders: lets the code tell the diagnostic CT study from the PET/CT study.
DIR_TEMPLATE = "%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID"
# 'NAC' as a word of its own; `\b` would not do because '_' counts as a word character (TORSO_3D_NAC)
_UNCORRECTED_PET = r"NO_AC|NOAC|NON_AC|(?<![A-Z])NAC(?![A-Z])"


def is_original_seg(rows: pd.DataFrame) -> pd.Series:
    """True for the collection's own expert tumour masks.

    IDC also hosts masks added later by analysis projects (e.g. the AI lung + tumour
    segmentations from `bamf_aimi_annotations`); those have an `analysis_result_id`
    and outline the lungs as well, so a cube centred on them would miss the tumour.
    """
    is_seg = rows["Modality"] == "SEG"
    if "analysis_result_id" in rows:
        return is_seg & rows["analysis_result_id"].isna()
    return is_seg & ~rows["SeriesDescription"].fillna("").str.upper().str.startswith("AIMI")


def select_nsclc_radiogenomics(index: pd.DataFrame, patients: list[str] | None = None) -> pd.DataFrame:
    """Series needed for the R01 patients that have an original expert tumour mask (SEG).

    Keeps every CT (the diagnostic CT the mask is drawn on and the low-dose CT of
    the PET/CT study, needed for registration), the original SEG, and the
    attenuation-corrected PET; drops AI-generated masks and uncorrected PET
    reconstructions, which cannot be converted to SUV. `patients` restricts the
    selection further (e.g. a small-data subset).
    """
    r = index[(index["collection_id"] == NSCLC_RADIOGENOMICS) & index["PatientID"].str.startswith("R01")]
    original_seg = is_original_seg(r)
    with_seg = set(r.loc[original_seg, "PatientID"])
    if patients is not None:
        with_seg &= set(patients)
    r, original_seg = r[r["PatientID"].isin(with_seg)], original_seg[r["PatientID"].isin(with_seg)]
    desc = r["SeriesDescription"].fillna("").str.upper()
    keep = (r["Modality"] == "CT") | original_seg | ((r["Modality"] == "PT") & ~desc.str.contains(_UNCORRECTED_PET))
    return r[keep].copy()


LUNG_PET_CT_DX = "lung_pet_ct_dx"
LUNG_DX_BOX_REPORTS = "lung_pet_ct_dx_annotations"  # the analysis-result id of the tumour-box SR objects
LIDC_IDRI = "lidc_idri"
LIDC_NODULE_MASKS = "dicom_lidc_idri_nodules"
# The binary histology task: small-cell and large-cell carcinoma are not downloaded at all.
BINARY_HISTOLOGIES = ("adenocarcinoma", "squamous")


def lung_dx_rows(index: pd.DataFrame, histologies: tuple[str, ...] | None = BINARY_HISTOLOGIES,
                 patients: list[str] | None = None) -> pd.DataFrame:
    """Series of Lung-PET-CT-Dx, optionally only some histologies (read from the patient ID) and patients."""
    from pulmognosis.data.lung_pet_ct_dx import histology_from_id

    r = index[index["collection_id"] == LUNG_PET_CT_DX]
    if histologies is not None:  # the histology is encoded in the patient ID (A / B / E / G)
        r = r[r["PatientID"].map(histology_from_id).isin(histologies)]
    if patients is not None:
        r = r[r["PatientID"].isin(patients)]
    return r


def select_lung_dx_reports(index: pd.DataFrame, histologies: tuple[str, ...] | None = BINARY_HISTOLOGIES,
                           patients: list[str] | None = None) -> pd.DataFrame:
    """Phase 1 of the Lung-PET-CT-Dx download: the tumour-box reports (about 0.1 GB for the whole collection).

    The collection holds ~3 CT series per patient (120 GB), but only the one a report refers to carries the
    boxes. The reports are downloaded first, read, and only then the matching CT is fetched
    (`select_lung_dx_images`).
    """
    r = lung_dx_rows(index, histologies, patients)
    return r[(r["Modality"] == "SR") & (r["analysis_result_id"] == LUNG_DX_BOX_REPORTS)].copy()


def select_lung_dx_images(index: pd.DataFrame, annotated_ct_series: set[str], histologies: tuple[str, ...] | None = BINARY_HISTOLOGIES,
                          patients: list[str] | None = None, only_with_pet: bool = True) -> pd.DataFrame:
    """Phase 2: the CT series the reports refer to, the PET of the same patients and the CT of the PET's study.

    The last one is what the PET is registered with when the diagnostic CT is a different study.
    With `only_with_pet` (default) patients without a PET are skipped. That is a pure saving of disk: for adenocarcinoma and
    squamous the 188 patients without PET would add at most about 13 GB (one annotated CT each) to the 124 with PET, and 32 of the
    61 squamous patients are among them, so the scripts offer `--include-no-pet` and the Lab 6 notebook turns it on.
    Series are dropped that are neither: other reconstructions of the same exam are not needed.
    """
    r = lung_dx_rows(index, histologies, patients)
    pet = r[r["Modality"] == "PT"]
    ct = r[r["Modality"] == "CT"]
    with_pet = set(pet["PatientID"])
    annotated = ct[ct["SeriesInstanceUID"].isin(annotated_ct_series)]
    pet_studies = set(pet["StudyInstanceUID"])
    in_pet_study = ct[ct["StudyInstanceUID"].isin(pet_studies)]
    chosen = pd.concat([annotated, pet, in_pet_study]).drop_duplicates("SeriesInstanceUID")
    if only_with_pet:
        chosen = chosen[chosen["PatientID"].isin(with_pet)]
    return chosen.copy()


def select_lidc_idri(index: pd.DataFrame, n_patients: int, seed: int = 42) -> pd.DataFrame:
    """CT and nodule masks of `n_patients` LIDC-IDRI patients that have masks, for U-Net pre-training.

    The patients are drawn at random (fixed seed) from those with exactly one CT series, so that the masks
    always belong to the CT that is downloaded. Only the masks (SEG) are kept, not the reader evaluations (SR).
    """
    r = index[index["collection_id"] == LIDC_IDRI]
    seg = r[(r["Modality"] == "SEG") & (r["analysis_result_id"] == LIDC_NODULE_MASKS)]
    ct = r[r["Modality"] == "CT"]
    one_ct = ct.groupby("PatientID")["SeriesInstanceUID"].nunique()
    eligible = sorted(set(seg["PatientID"]) & set(one_ct[one_ct == 1].index))
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.permutation(eligible)[:n_patients])
    return pd.concat([ct[ct["PatientID"].isin(chosen)], seg[seg["PatientID"].isin(chosen)]]).copy()


def size_report(selection: pd.DataFrame) -> pd.DataFrame:
    """GB and series count per modality, plus the total."""
    by_mod = selection.groupby("Modality").agg(series=("SeriesInstanceUID", "count"), GB=("series_size_MB", "sum"))
    by_mod["GB"] = by_mod["GB"] / 1024
    by_mod.loc["TOTAL"] = [by_mod["series"].sum(), by_mod["GB"].sum()]
    return by_mod.round({"GB": 1})


def download(client, selection: pd.DataFrame, out_dir: str | Path) -> None:
    """Download the selected series (re-running skips what is already there)."""
    client.download_from_selection(
        seriesInstanceUID=list(selection["SeriesInstanceUID"]),
        downloadDir=str(out_dir),
        dirTemplate=DIR_TEMPLATE,
    )
