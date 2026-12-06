"""Download only the series the project needs from NCI Imaging Data Commons (the same data as TCIA).

    python scripts/download_idc.py --dataset nsclc   --out ~/pulmognosis_data/raw/nsclc_radiogenomics
    python scripts/download_idc.py --dataset lung_dx --out ~/pulmognosis_data/raw/lung_pet_ct_dx
    python scripts/download_idc.py --dataset lidc    --out ~/pulmognosis_data/raw/lidc_idri --lidc-patients 250

Add --dry-run to see what would be fetched and how big it is. Running again resumes: files that are already
there are skipped.

nsclc    144 patients with an expert tumour mask: CT, mask, PET and the PET study's CT.
lung_dx  Lung-PET-CT-Dx in two phases, to avoid ~100 GB of CT series that carry no tumour box: first the tumour-box
         reports (0.1 GB), then only the CT the boxes were drawn on, the PET and the PET study's CT.
         Patients with small-cell or large-cell carcinoma are skipped (the task is adenocarcinoma vs. squamous).
lidc     N LIDC-IDRI patients (CT + nodule masks) for pre-training the U-Net.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pulmognosis.data.idc import (BINARY_HISTOLOGIES, download, lung_dx_rows, select_lidc_idri, select_lung_dx_images,
                                  select_lung_dx_reports, select_nsclc_radiogenomics, size_report)
from pulmognosis.data.lung_pet_ct_dx import referenced_ct_series


def lung_dx_patients(index, histologies, only_with_pet: bool, max_patients: int, seed: int) -> list[str] | None:
    """Patients to fetch (None = everyone eligible); `max_patients` draws a random sample, so a pilot has both classes."""
    r = lung_dx_rows(index, histologies)
    patients = sorted(set(r.loc[r["Modality"] == "PT", "PatientID"]) if only_with_pet else set(r["PatientID"]))
    if max_patients and max_patients < len(patients):
        patients = sorted(np.random.default_rng(seed).permutation(patients)[:max_patients])
    return patients


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["nsclc", "lung_dx", "lidc"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dry-run", action="store_true", help="show the selection and its size, download nothing")
    p.add_argument("--max-patients", type=int, default=0, help="random sample of N patients (pilot runs)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lidc-patients", type=int, default=250)
    p.add_argument("--include-no-pet", action="store_true", help="lung_dx: also patients without a PET (CT series are large)")
    p.add_argument("--all-histologies", action="store_true", help="lung_dx: also small-cell and large-cell carcinoma")
    args = p.parse_args(argv)

    from idc_index import IDCClient

    client = IDCClient()
    index = client.index
    out = Path(args.out).expanduser()

    if args.dataset == "nsclc":
        patients = None
        if args.max_patients:
            all_ids = sorted(select_nsclc_radiogenomics(index)["PatientID"].unique())
            patients = sorted(np.random.default_rng(args.seed).permutation(all_ids)[:args.max_patients])
        selection = select_nsclc_radiogenomics(index, patients)
    elif args.dataset == "lidc":
        selection = select_lidc_idri(index, args.lidc_patients, args.seed)
    else:
        histologies = None if args.all_histologies else BINARY_HISTOLOGIES
        patients = lung_dx_patients(index, histologies, not args.include_no_pet, args.max_patients, args.seed)
        reports = select_lung_dx_reports(index, histologies, patients)
        print(f"phase 1: {len(reports)} tumour-box reports of {len(patients)} patients\n{size_report(reports)}", flush=True)
        if args.dry_run:
            upper = select_lung_dx_images(index, set(index.loc[index["collection_id"] == 'lung_pet_ct_dx', "SeriesInstanceUID"]),
                                          histologies, patients, not args.include_no_pet)
            print("phase 2 (upper bound: every CT of those patients; the real selection is smaller):\n" + str(size_report(upper)))
            return 0
        download(client, reports, out)
        uids, unreadable = referenced_ct_series(out)
        print(f"{len(uids)} CT series referenced by the reports; {len(unreadable)} reports unreadable", flush=True)
        for path, reason in list(unreadable.items())[:5]:
            print(f"  unreadable: {path}: {reason}")
        selection = select_lung_dx_images(index, uids, histologies, patients, not args.include_no_pet)

    print(f"{selection['PatientID'].nunique()} patients, {len(selection)} series\n{size_report(selection)}", flush=True)
    if args.dry_run:
        return 0
    download(client, selection, out)
    print("DOWNLOAD FINISHED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
