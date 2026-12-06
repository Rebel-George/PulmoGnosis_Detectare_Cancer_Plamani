"""Lung-PET-CT-Dx: tumour boxes (DICOM SR) and clinical data.

IDC stores each patient's tumour bounding boxes as DICOM SR objects: one 2D rectangle per CT slice, in
pixel coordinates, each referring to a CT slice by SOP instance UID and carrying the histologic finding.
Stacking the rectangles of one SR gives a 3D box whose centre is where the classifier's cube is placed.

Things that were checked on real patients (see tests/test_lung_pet_ct_dx.py):
- a patient can have several CT series, each with its own SR; some CTs are secondary-capture screenshots
  without geometry, whose SR cannot be used;
- the PET shares its frame of reference with the diagnostic CT (no registration needed), but not always
  with the other CT series;
- the patient ID encodes the histology: A adenocarcinoma, B small cell, E large cell, G squamous.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

from pulmognosis.data.dicom import SeriesInfo

COLLECTION = "lung_pet_ct_dx"
CLINICAL_XLSX = "statistics-clinical-20201221.xlsx"
ID_PREFIX = "Lung_Dx-"
HISTOLOGY_BY_LETTER = {"A": "adenocarcinoma", "B": "small_cell", "E": "large_cell", "G": "squamous"}


def histology_from_id(patient_id: str) -> str | None:
    """Histology encoded in a patient ID such as 'Lung_Dx-G0012' or 'G0012'; None if the letter is unknown."""
    letter = patient_id.removeprefix(ID_PREFIX)[:1].upper()
    return HISTOLOGY_BY_LETTER.get(letter)


def histology_from_finding(finding: str) -> str | None:
    """Normalise the SR finding text (e.g. 'Adenocarcinoma', 'Squamous Cell Carcinoma')."""
    text = finding.lower()
    for key, name in (("adeno", "adenocarcinoma"), ("squamous", "squamous"), ("small", "small_cell"), ("large", "large_cell")):
        if key in text:
            return name
    return None


@dataclass
class TumourBox:
    sop_uid: str  # the CT slice this rectangle is drawn on
    col_min: float
    row_min: float
    col_max: float
    row_max: float
    finding: str


@dataclass
class BoxReport:
    path: Path
    patient_id: str
    ct_series_uid: str  # the CT series the boxes were drawn on
    boxes: list[TumourBox]

    @property
    def finding(self) -> str:
        return self.boxes[0].finding if self.boxes else ""


def _walk(items):
    for item in items:
        yield item
        if "ContentSequence" in item:
            yield from _walk(item.ContentSequence)


def read_box_report(path: str | Path) -> BoxReport:
    """Parse one 'Tumor bounding box' SR file."""
    ds = pydicom.dcmread(path)
    evidence = [str(s.SeriesInstanceUID) for e in getattr(ds, "CurrentRequestedProcedureEvidenceSequence", [])
                for s in getattr(e, "ReferencedSeriesSequence", [])]
    boxes = []
    for group in _walk(ds.ContentSequence):
        if group.ValueType != "CONTAINER" or "ContentSequence" not in group:
            continue
        region = next((c for c in group.ContentSequence if c.ValueType == "SCOORD"), None)
        if region is None or "ContentSequence" not in region:
            continue
        image = next((c for c in region.ContentSequence if c.ValueType == "IMAGE"), None)
        if image is None:
            continue
        finding = next((c.ConceptCodeSequence[0].CodeMeaning for c in group.ContentSequence
                        if c.ValueType == "CODE" and c.ConceptNameCodeSequence[0].CodeMeaning == "Finding"), "")
        points = np.array(region.GraphicData, dtype=float).reshape(-1, 2)  # (column, row) pixel coordinates
        boxes.append(TumourBox(
            sop_uid=str(image.ReferencedSOPSequence[0].ReferencedSOPInstanceUID),
            col_min=float(points[:, 0].min()), row_min=float(points[:, 1].min()),
            col_max=float(points[:, 0].max()), row_max=float(points[:, 1].max()),
            finding=finding,
        ))
    if not boxes:
        raise ValueError(f"No tumour boxes found in {path}")
    if len(evidence) != 1:
        raise ValueError(f"Expected one referenced CT series in {path}, found {len(evidence)}")
    return BoxReport(Path(path), str(getattr(ds, "PatientID", "")), evidence[0], boxes)


def referenced_ct_series(folder: str | Path) -> tuple[set[str], dict[str, str]]:
    """CT series UIDs referred to by the tumour-box reports found under `folder` (any layout), and the reports
    that could not be read as {path: reason}. Used between the two download phases."""
    uids, unreadable = set(), {}
    for path in sorted(Path(folder).expanduser().rglob("*.dcm")):
        try:
            if pydicom.dcmread(path, stop_before_pixels=True, specific_tags=["Modality"]).get("Modality") != "SR":
                continue  # an image slice of a CT or PET series downloaded in phase 2
            uids.add(read_box_report(path).ct_series_uid)
        except Exception as exc:
            unreadable[str(path)] = f"{type(exc).__name__}: {exc}"
    return uids, unreadable


def box_in_mm(report: BoxReport, ct: SeriesInfo) -> tuple[np.ndarray, np.ndarray]:
    """Centre and extent (x, y, z in mm) of the 3D box made by stacking the report's rectangles.

    Pixel coordinates in an SR put the top-left corner of the top-left pixel at (0, 0), so pixel
    centres sit at half-integers: the rectangle's corners are shifted by half a pixel.
    """
    slices = {}
    for path in ct.files:
        ds = pydicom.dcmread(path, stop_before_pixels=True,
                             specific_tags=["SOPInstanceUID", "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing"])
        slices[str(ds.SOPInstanceUID)] = ds
    corners = []
    for box in report.boxes:
        ds = slices.get(box.sop_uid)
        if ds is None:
            raise ValueError(f"Box refers to a slice that is not in CT series {ct.uid[-12:]}")
        position = np.array(ds.ImagePositionPatient, dtype=float)
        orientation = np.array(ds.ImageOrientationPatient, dtype=float)
        row_dir, col_dir = orientation[:3], orientation[3:]  # row_dir: direction of increasing column index
        row_spacing, col_spacing = (float(v) for v in ds.PixelSpacing)
        for col, row in ((box.col_min, box.row_min), (box.col_max, box.row_max)):
            corners.append(position + (col - 0.5) * col_spacing * row_dir + (row - 0.5) * row_spacing * col_dir)
    corners = np.array(corners)
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    return (lo + hi) / 2.0, hi - lo


def choose_report(reports: list[BoxReport], series: list[SeriesInfo]) -> tuple[BoxReport, SeriesInfo] | None:
    """The SR (and its CT) to use for a patient, or None.

    Only reports whose CT is a real, positioned series can be used (secondary-capture screenshots are
    dropped by `scan_folder`). Among those, prefer a CT that shares its frame of reference with a PET
    (no registration needed), then the CT with more slices (thinner reconstruction).
    """
    by_uid = {s.uid: s for s in series if s.modality == "CT"}
    pet_frames = {s.frame_of_reference for s in series if s.modality == "PT" and s.frame_of_reference}
    usable = [(r, by_uid[r.ct_series_uid]) for r in reports if r.ct_series_uid in by_uid]
    if not usable:
        return None
    return max(usable, key=lambda rc: (rc[1].frame_of_reference in pet_frames, rc[1].num_slices))


def read_clinical(metadata_dir: str | Path) -> pd.DataFrame:
    """Clinical table with the same columns as the NSCLC-Radiogenomics cohort where they exist.

    Smoking is only known as ever / never here, so the shared clinical model uses `smoking_ever`.
    """
    raw = pd.read_excel(Path(metadata_dir) / CLINICAL_XLSX)
    raw.columns = [str(c).strip() for c in raw.columns]
    out = pd.DataFrame({
        "patient_id": ID_PREFIX + raw["NewPatientID"].astype(str).str.strip(),
        "histology": [histology_from_id(p) for p in raw["NewPatientID"].astype(str)],
        "age": pd.to_numeric(raw["Age"], errors="coerce"),
        "sex": raw["Sex"].astype(str).str.strip().str.upper().where(lambda s: s.isin(["M", "F"])),
        "smoking_ever": pd.to_numeric(raw["Smoking History"], errors="coerce"),
    })
    out["site"] = "LungDx"
    return out
