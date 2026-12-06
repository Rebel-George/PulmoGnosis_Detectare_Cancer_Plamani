"""Build the classifier's input cubes from downloaded DICOM (any folder layout).

For every patient: find the annotation (SEG mask for NSCLC-Radiogenomics, SR tumour boxes for
Lung-PET-CT-Dx) -> the CT it was drawn on -> the tumour centre in mm -> a 128^3 cube of 0.75 mm voxels,
saved as <out>/<patient>.npz with the CT (HU, float16) and, when a usable PET exists, the PET (SUV).
A per-patient log (build_log.csv) and a quality-control picture per patient are written next to the cubes.

Patients are identified from the DICOM headers, not from folder names. Usage (repository root):

    python scripts/build_cubes.py --raw ~/pulmognosis_data/raw/nsclc_radiogenomics \
        --out ~/pulmognosis_data/processed/nsclc_radiogenomics --dataset nsclc --workers 4
    python scripts/build_cubes.py --raw ~/pulmognosis_data/raw/lung_pet_ct_dx \
        --out ~/pulmognosis_data/processed/lung_pet_ct_dx --dataset lung_dx
"""

from __future__ import annotations

import argparse
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from pulmognosis.data.cubes import Cube, build_lung_dx_cube, build_nsclc_cube, cube_figure
from pulmognosis.data.lung_pet_ct_dx import choose_report, histology_from_finding, histology_from_id, read_box_report
from pulmognosis.data.raw_index import load_or_build_index, patient_objects, patient_series
from pulmognosis.data.seg import read_seg


def original_seg_paths(index: pd.DataFrame, patient_id: str) -> list[str]:
    """The radiologists' SEG files of a patient (AI-generated 'AIMI ...' masks are not tumour annotations)."""
    segs = patient_objects(index, patient_id, "SEG")
    return list(segs.loc[~segs["description"].str.upper().str.startswith("AIMI"), "path"])


def annotated_patients(index: pd.DataFrame, dataset: str) -> list[str]:
    """Patients that carry the annotation the dataset's cubes are centred on."""
    if dataset == "nsclc":
        return sorted(p for p in index.loc[index["modality"] == "SEG", "patient_id"].unique() if original_seg_paths(index, p))
    return sorted(index.loc[index["modality"] == "SR", "patient_id"].unique())


def build_patient(index: pd.DataFrame, patient_id: str, dataset: str, with_pet: bool = True) -> Cube:
    series = patient_series(index, patient_id)
    if dataset == "nsclc":
        segs = original_seg_paths(index, patient_id)
        if not segs:
            raise ValueError("no SEG file")
        return build_nsclc_cube(series, read_seg(segs[0]), with_pet=with_pet)

    reports = [read_box_report(p) for p in patient_objects(index, patient_id, "SR")["path"]]
    chosen = choose_report(reports, series)
    if chosen is None:
        raise ValueError("no box report whose CT has image geometry")
    report, ct = chosen
    cube = build_lung_dx_cube(series, report, ct, with_pet=with_pet)
    from_finding, from_id = histology_from_finding(report.finding), histology_from_id(patient_id)
    cube.info.update(sr_finding=report.finding, sr_boxes=len(report.boxes),
                     finding_matches_id=(from_finding == from_id) if from_finding and from_id else "")
    return cube


def build_one(patient_dir: Path, out_path: Path, dataset: str = "nsclc", with_pet: bool = True) -> dict:
    """Build the cube of the single patient whose DICOM files are under `patient_dir`; returns the log fields."""
    index = load_or_build_index(patient_dir)
    patients = annotated_patients(index, dataset)
    if len(patients) != 1:
        raise ValueError("no SEG file" if not patients else f"expected one patient, found {len(patients)}")
    cube = build_patient(index, patients[0], dataset, with_pet)
    cube.save(out_path)
    return cube.info


def _work(args):
    index, patient_id, dataset, with_pet, out_dir, figures_dir, threads = args
    import matplotlib

    matplotlib.use("Agg")
    import SimpleITK as sitk

    if threads:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    row = {"patient_id": patient_id, "status": "ok", "error": ""}
    try:
        cube = build_patient(index, patient_id, dataset, with_pet)
        cube.save(out_dir / f"{patient_id}.npz")
        row.update(cube.info)
        if figures_dir is not None:
            import matplotlib.pyplot as plt

            figures_dir.mkdir(parents=True, exist_ok=True)
            fig = cube_figure(cube, f"{patient_id} · PET: {cube.info.get('pet_status')}")
            fig.savefig(figures_dir / f"{patient_id}.png", dpi=80)
            plt.close(fig)
    except Exception as exc:  # keep going; failures are listed in the log
        row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", required=True, help="folder with the DICOM files (any layout)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dataset", choices=["nsclc", "lung_dx"], default="nsclc")
    parser.add_argument("--no-pet", action="store_true", help="CT-only cubes (no registration)")
    parser.add_argument("--patients", default="", help="comma-separated patient IDs (default: all annotated)")
    parser.add_argument("--workers", type=int, default=1, help="patients processed in parallel")
    parser.add_argument("--threads", type=int, default=0, help="ITK threads per worker (0 = ITK default)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    raw, out = Path(args.raw).expanduser(), Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    index = load_or_build_index(raw, cache=out / "dicom_index.csv", rebuild=args.rebuild_index)
    patients = annotated_patients(index, args.dataset)
    if args.patients:
        wanted = {p for p in args.patients.split(",") if p}
        patients = [p for p in patients if p in wanted]
    print(f"{len(patients)} annotated patients ({args.dataset}); {len(index)} DICOM files indexed", flush=True)

    figures = None if args.no_figures else out / "qc"
    rows, todo = [], []
    for patient_id in patients:
        if (out / f"{patient_id}.npz").exists() and not args.overwrite:
            rows.append({"patient_id": patient_id, "status": "exists", "error": ""})
        else:
            todo.append((index[index["patient_id"] == patient_id], patient_id, args.dataset, not args.no_pet,
                         out, figures, args.threads))

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for done, future in enumerate(as_completed([pool.submit(_work, t) for t in todo]), 1):
                row = future.result()
                rows.append(row)
                print(f"[{done}/{len(todo)}] {row['patient_id']}: {row['status']} {row['error']} {row.get('pet_status', '')}", flush=True)
    else:
        for done, task in enumerate(todo, 1):
            row = _work(task)
            rows.append(row)
            print(f"[{done}/{len(todo)}] {row['patient_id']}: {row['status']} {row['error']} {row.get('pet_status', '')}", flush=True)

    log = pd.DataFrame(rows).sort_values("patient_id")
    previous = out / "build_log.csv"
    if previous.exists():  # keep earlier rows of patients that were not rebuilt in this run
        old = pd.read_csv(previous, dtype={"patient_id": str})
        old = old[~old["patient_id"].isin(log.loc[log["status"] != "exists", "patient_id"])]
        log = pd.concat([old, log[log["status"] != "exists"]], ignore_index=True).sort_values("patient_id")
    log.to_csv(previous, index=False)
    print(log["status"].value_counts().to_string())
    if "pet_status" in log:
        print(log["pet_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
