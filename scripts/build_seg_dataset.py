"""Build the U-Net's training volumes (CT resampled to 1.5 mm + tumour mask) from downloaded DICOM.

    python scripts/build_seg_dataset.py --dataset nsclc --raw ~/pulmognosis_data/raw/nsclc_radiogenomics \
        --out ~/pulmognosis_data/seg/nsclc
    python scripts/build_seg_dataset.py --dataset lidc --raw ~/pulmognosis_data/raw/lidc_idri \
        --out ~/pulmognosis_data/seg/lidc

nsclc: the radiologist's SEG mask on the CT it references (the diagnostic CT).
lidc:  the consensus of the readers' nodule masks on the patient's CT.
A log (volumes.csv) lists every patient with the tumour volume or the reason it was skipped.
"""

from __future__ import annotations

import argparse
import traceback
from pathlib import Path

import pandas as pd

from pulmognosis.data.dicom import load_series
from pulmognosis.data.lidc import consensus_mask, nodule_groups
from pulmognosis.data.raw_index import annotated_patients, load_or_build_index, original_seg_paths, patient_series
from pulmognosis.data.seg import rasterise_seg
from pulmognosis.segmentation.unet import SPACING_MM, resample_volume


def build_nsclc(index: pd.DataFrame, patient_id: str, spacing: float):
    from pulmognosis.data.seg import read_seg

    segs = original_seg_paths(index, patient_id)
    if not segs:
        raise ValueError("no SEG file")
    series = patient_series(index, patient_id)
    referenced = read_seg(segs[0]).referenced_series_uid
    ct = next((s for s in series if s.uid == referenced), None)
    if ct is None:
        raise ValueError("the SEG's referenced CT series is not in the download")
    image = load_series(ct)
    return resample_volume(image, rasterise_seg(segs[0], image), spacing), {"ct_series": ct.uid}


def build_lidc(index: pd.DataFrame, patient_id: str, spacing: float):
    groups = nodule_groups(index, patient_id)
    cts = [s for s in patient_series(index, patient_id) if s.modality == "CT"]
    if not groups or not cts:
        raise ValueError("no nodule masks" if not groups else "no CT series")
    ct = max(cts, key=lambda s: s.num_slices)
    image = load_series(ct)
    mask, counts = consensus_mask(groups, image)
    return resample_volume(image, mask, spacing), {"ct_series": ct.uid, **counts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["nsclc", "lidc"], required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--spacing", type=float, default=SPACING_MM)
    parser.add_argument("--patients", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--rebuild-index", action="store_true")
    args = parser.parse_args()

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    index = load_or_build_index(Path(args.raw).expanduser(), cache=out / "dicom_index.csv", rebuild=args.rebuild_index)
    if args.dataset == "nsclc":
        patients = annotated_patients(index, "nsclc")
    else:
        patients = sorted(index.loc[index["modality"] == "SEG", "patient_id"].unique())
    if args.patients:
        patients = [p for p in patients if p in set(args.patients.split(","))]
    build = build_nsclc if args.dataset == "nsclc" else build_lidc

    rows = []
    for i, patient_id in enumerate(patients, 1):
        row = {"patient_id": patient_id, "status": "ok", "error": ""}
        path = out / f"{patient_id}.npz"
        if path.exists() and not args.overwrite:
            row["status"] = "exists"
        else:
            try:
                volume, info = build(index[index["patient_id"] == patient_id], patient_id, args.spacing)
                if not volume.mask.any():
                    raise ValueError("empty mask after resampling")
                volume.save(path)
                row.update(info, shape="x".join(map(str, volume.ct.shape)),
                           tumour_ml=round(float(volume.mask.sum()) * args.spacing**3 / 1000.0, 2))
            except Exception as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
        rows.append(row)
        print(f"[{i}/{len(patients)}] {patient_id}: {row['status']} {row['error']}", flush=True)
    log = pd.DataFrame(rows)
    previous = out / "volumes.csv"
    if previous.exists():
        old = pd.read_csv(previous, dtype={"patient_id": str})
        old = old[~old["patient_id"].isin(log.loc[log["status"] != "exists", "patient_id"])]
        log = pd.concat([old, log[log["status"] != "exists"]], ignore_index=True)
    log.sort_values("patient_id").to_csv(previous, index=False)
    print(log["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
