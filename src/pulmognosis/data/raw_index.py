"""Header-only index of a DICOM tree in any folder layout (IDC download, NBIA/TCIA export, a hand-made zip).

Patients, studies and series are identified from the DICOM headers, never from folder names, so the
cube builders do not depend on how a download or an archive happens to be organised. Only a few
header tags are read per file (no pixel data), so indexing tens of thousands of files takes minutes.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pydicom

from pulmognosis.data.dicom import SeriesInfo

logger = logging.getLogger(__name__)

_TAGS = [
    "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "Modality", "SeriesDescription",
    "FrameOfReferenceUID", "ImagePositionPatient", "ReferencedSeriesSequence",
    "CurrentRequestedProcedureEvidenceSequence",
]
COLUMNS = ["path", "patient_id", "study_uid", "series_uid", "modality", "description", "frame_of_reference",
           "has_position", "referenced_series"]


def _referenced_series(ds: pydicom.Dataset) -> str:
    """UIDs of the series this object refers to (SEG: the CT it was drawn on; SR: the evidence CT), ';'-joined."""
    uids: list[str] = []
    for item in getattr(ds, "ReferencedSeriesSequence", []):
        uids.append(str(item.SeriesInstanceUID))
    for evidence in getattr(ds, "CurrentRequestedProcedureEvidenceSequence", []):
        for item in getattr(evidence, "ReferencedSeriesSequence", []):
            uids.append(str(item.SeriesInstanceUID))
    return ";".join(dict.fromkeys(uids))


def index_dicom_tree(root: str | Path) -> pd.DataFrame:
    """One row per DICOM file under `root`: patient, study, series, modality, geometry flag and references."""
    rows, unreadable = [], 0
    for path in Path(root).rglob("*"):
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=_TAGS)
        except pydicom.errors.InvalidDicomError:
            continue
        except OSError:
            unreadable += 1
            continue
        if getattr(ds, "SeriesInstanceUID", None) is None:
            continue
        rows.append({
            "path": str(path),
            "patient_id": str(getattr(ds, "PatientID", "")),
            "study_uid": str(getattr(ds, "StudyInstanceUID", "")),
            "series_uid": str(ds.SeriesInstanceUID),
            "modality": str(getattr(ds, "Modality", "")),
            "description": str(getattr(ds, "SeriesDescription", "")),
            "frame_of_reference": str(getattr(ds, "FrameOfReferenceUID", "")),
            "has_position": "ImagePositionPatient" in ds,
            "referenced_series": _referenced_series(ds),
        })
    if unreadable:
        logger.warning("%d files under %s could not be opened (very long paths fail on Windows)", unreadable, root)
    return pd.DataFrame(rows, columns=COLUMNS)


def load_or_build_index(root: str | Path, cache: str | Path | None = None, rebuild: bool = False) -> pd.DataFrame:
    """The index of `root`, cached as CSV (rebuilt when missing or when `rebuild` is True)."""
    if cache is not None and Path(cache).exists() and not rebuild:
        return pd.read_csv(cache, dtype=str, keep_default_na=False).assign(
            has_position=lambda d: d["has_position"] == "True")
    index = index_dicom_tree(root)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        index.to_csv(cache, index=False)
    return index


def patient_series(index: pd.DataFrame, patient_id: str) -> list[SeriesInfo]:
    """Image series (CT, PT) of one patient with at least two positioned slices, as `SeriesInfo` objects."""
    rows = index[(index["patient_id"] == patient_id) & index["modality"].isin(["CT", "PT"]) & index["has_position"]]
    series = []
    for uid, group in rows.groupby("series_uid"):
        first = group.iloc[0]
        if len(group) < 2:
            continue
        series.append(SeriesInfo(
            uid=uid, modality=first["modality"], description=first["description"],
            files=[Path(p) for p in group["path"]], study_uid=first["study_uid"],
            frame_of_reference=first["frame_of_reference"], patient_id=patient_id,
        ))
    return sorted(series, key=lambda s: (s.modality, -s.num_slices))


def patient_objects(index: pd.DataFrame, patient_id: str, modality: str) -> pd.DataFrame:
    """Rows of the non-image objects (SEG, SR) of one patient."""
    return index[(index["patient_id"] == patient_id) & (index["modality"] == modality)]


def original_seg_paths(index: pd.DataFrame, patient_id: str) -> list[str]:
    """The radiologists' SEG files of a patient (AI-generated 'AIMI ...' masks are not tumour annotations)."""
    segs = patient_objects(index, patient_id, "SEG")
    return list(segs.loc[~segs["description"].str.upper().str.startswith("AIMI"), "path"])


def annotated_patients(index: pd.DataFrame, dataset: str) -> list[str]:
    """Patients that carry the annotation the dataset's cubes are centred on: a SEG mask (dataset 'nsclc')
    or SR tumour boxes (dataset 'lung_dx')."""
    if dataset == "nsclc":
        return sorted(p for p in index.loc[index["modality"] == "SEG", "patient_id"].unique() if original_seg_paths(index, p))
    return sorted(index.loc[index["modality"] == "SR", "patient_id"].unique())
