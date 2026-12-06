"""Create the folds for the combined NSCLC-Radiogenomics + Lung-PET-CT-Dx cohort (run once; the CSV is committed).

The NSCLC-Radiogenomics patients keep the fold they already have in configs/splits/nsclc_radiogenomics_5fold.csv,
so earlier results stay comparable. The Lung-PET-CT-Dx patients are spread over the folds, stratified by histology.

    python scripts/make_combined_splits.py --metadata data/metadata
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pulmognosis.data.lung_pet_ct_dx import read_clinical
from pulmognosis.evaluation.splits import extend_splits, load_splits, save_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", default="data/metadata")
    parser.add_argument("--base", default="configs/splits/nsclc_radiogenomics_5fold.csv")
    parser.add_argument("--out", default="configs/splits/combined_5fold.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="overwrite (invalidates every result made with the old folds)")
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists: folds are generated once. Use --force only if you accept losing comparability.")
    base = load_splits(args.base)
    lung = read_clinical(args.metadata)
    lung = lung[lung["histology"].isin(["adenocarcinoma", "squamous", "small_cell", "large_cell"])]
    combined = extend_splits(base.assign(source="NSCLC-R"), lung.assign(source="LungDx"), seed=args.seed)
    save_splits(combined, out)

    summary = combined.merge(lung[["patient_id", "histology"]], on="patient_id", how="left")
    print(f"wrote {len(combined)} patients to {out}")
    print(pd.crosstab(summary["fold"], [summary["source"], summary["histology"].fillna("NSCLC (see cohort)")]).to_string())


if __name__ == "__main__":
    main()
