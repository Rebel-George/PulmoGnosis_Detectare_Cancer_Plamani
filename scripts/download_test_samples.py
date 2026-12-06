"""Download three small public patients (~0.8 GB) for the integration tests, into data/samples/ (git-ignored).

    R01-080         NSCLC-Radiogenomics: PET/CT study + diagnostic CT + the radiologist's tumour mask
                    (two studies, so it exercises PET-to-CT registration)
    Lung_Dx-A0255   Lung-PET-CT-Dx: CT, PET and the tumour bounding-box reports (DICOM SR)
    LIDC-IDRI-0957  LIDC-IDRI: CT and six nodule masks (DICOM SEG)

Usage (from the repository root; needs `pip install idc-index`):
    python scripts/download_test_samples.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

DIR_TEMPLATE = "%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID"
NSCLC_CT_SERIES = ("CT_SLICES", "THIN LUNG WINDOW")  # the PET/CT study's CT and the diagnostic CT of R01-080


def select(index):
    """Rows of the IDC index to download."""
    nsclc = index[(index["collection_id"] == "nsclc_radiogenomics") & (index["PatientID"] == "R01-080")]
    nsclc = nsclc[
        nsclc["SeriesDescription"].isin(NSCLC_CT_SERIES)
        | ((nsclc["Modality"] == "PT") & (nsclc["SeriesDescription"] == "TORSO_3D_AC"))
        | ((nsclc["Modality"] == "SEG") & nsclc["analysis_result_id"].isna())
    ]
    lung_dx = index[(index["collection_id"] == "lung_pet_ct_dx") & (index["PatientID"] == "Lung_Dx-A0255")]
    lung_dx = lung_dx[lung_dx["analysis_result_id"].isna() | (lung_dx["analysis_result_id"] == "lung_pet_ct_dx_annotations")]
    lidc = index[(index["collection_id"] == "lidc_idri") & (index["PatientID"] == "LIDC-IDRI-0957")]
    lidc = lidc[lidc["Modality"].isin(["CT", "SEG"])]
    return nsclc, lung_dx, lidc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/samples")
    args = parser.parse_args()

    from idc_index import IDCClient

    client = IDCClient()
    parts = select(client.index)
    for part in parts:
        print(part[["PatientID", "Modality", "SeriesDescription", "series_size_MB"]].to_string(index=False))
    total = sum(float(p["series_size_MB"].sum()) for p in parts)
    print(f"total {total:.0f} MB into {Path(args.out).resolve()}")
    for part in parts:
        client.download_from_selection(seriesInstanceUID=list(part["SeriesInstanceUID"]),
                                       downloadDir=args.out, dirTemplate=DIR_TEMPLATE)


if __name__ == "__main__":
    main()
