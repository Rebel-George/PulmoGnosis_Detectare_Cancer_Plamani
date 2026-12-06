"""Histology baselines on the same patients and folds as the networks (see pulmognosis.evaluation.baselines).

    python scripts/run_baselines.py --features clinical      --out runs/baseline_clinical
    python scripts/run_baselines.py --features acquisition   --out runs/baseline_acquisition \\
        --nsclc-cubes ~/pulmognosis_data/processed/nsclc_radiogenomics --lung-dx-cubes ~/pulmognosis_data/processed/lung_dx

Options meant for the network script (--seeds, --epochs, ...) are accepted and ignored, so the experiment runner
can pass the same shared options to every run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pulmognosis.classification.data import build_patient_table
from pulmognosis.classification.trainer import summarise
from pulmognosis.evaluation.baselines import BASELINES, baseline_features, cross_validate_baseline


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", choices=list(BASELINES), required=True)
    p.add_argument("--nsclc-cubes", default="~/pulmognosis_data/processed/nsclc_radiogenomics")
    p.add_argument("--lung-dx-cubes", default="")
    p.add_argument("--nsclc-cohort", default="data/cohort/nsclc_radiogenomics.csv")
    p.add_argument("--metadata", default="data/metadata")
    p.add_argument("--splits", default="configs/splits/combined_5fold.csv")
    p.add_argument("--only-with-pet", action="store_true")
    p.add_argument("--exclude", default="")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--name", default="")
    p.add_argument("--out", required=True)
    args, ignored = p.parse_known_args(argv)

    try:
        table = build_patient_table(args.nsclc_cubes, args.nsclc_cohort, args.lung_dx_cubes, args.metadata, splits=args.splits,
                                    tasks=("histology",), exclude={x for x in args.exclude.split(",") if x},
                                    only_with_pet=args.only_with_pet, subset=args.subset)
    except ValueError as exc:
        raise SystemExit(str(exc))
    cube_dirs = [args.nsclc_cubes] + ([args.lung_dx_cubes] if args.lung_dx_cubes else [])
    features = BASELINES[args.features]
    table = baseline_features(table, cube_dirs)
    oof = cross_validate_baseline(table, features)
    if oof.empty:
        raise SystemExit(f"no patient has a histology label and all of {features}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(out / "oof.csv", index=False)
    metrics = summarise(oof, n_boot=args.bootstrap)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "config.json").write_text(json.dumps({"args": vars(args), "features": features, "ignored_options": ignored,
                                                 "patients": int(oof["patient_id"].nunique()),
                                                 "dropped_for_missing_values": int(table["histology"].notna().sum() - oof["patient_id"].nunique())},
                                                indent=2), encoding="utf-8")
    m = metrics["histology"]
    lo, hi = m["auc_ci95"]
    print(f"baseline {args.features} ({', '.join(features)}): AUC {m['auc']:.3f} (95% CI {lo:.3f}-{hi:.3f}); "
          f"{m['patients']} patients / {m['positives']} positive", flush=True)


if __name__ == "__main__":
    main()
