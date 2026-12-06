"""Train the 3D U-Net that finds the tumour in a whole CT (Stage 1 of the pipeline).

Data: the volumes written by `scripts/build_seg_dataset.py` (CT resampled to 1.5 mm + tumour mask, one .npz per patient).

Steps
-----
1. (optional) pre-train on LIDC-IDRI nodules (`--lidc-volumes`), once; saved as <out>/unet_lidc.pt and reused
   (`--pretrained`) so a restart does not repeat it.
2. cross-validation on NSCLC-Radiogenomics with the same patient folds as the classifier: for each fold, fine-tune
   a copy of the pre-trained network on the other folds, evaluate on the whole CT of every held-out patient
   (Dice, tumour found within max(10 mm, half the tumour extent), centre error).
3. `--final`: train on every patient and save the model with the cross-validation summary inside, which is what
   the app shows next to the localisation.

The number of iterations is fixed in advance and the last weights are kept: nothing is selected on held-out data.

Example (repository root, GPU machine)
    python scripts/train_unet.py --nsclc-volumes ~/pulmognosis_data/seg/nsclc --lidc-volumes ~/pulmognosis_data/seg/lidc \\
        --out runs/unet --final
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pulmognosis.evaluation.splits import load_splits
from pulmognosis.segmentation.trainer import (SegConfig, evaluate_unet, load_unet, save_unet, summarise_segmentation,
                                              train_unet)
from pulmognosis.segmentation.unet import Volume


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = SegConfig()
    p.add_argument("--nsclc-volumes", required=True, help="folder of NSCLC-Radiogenomics volumes (.npz)")
    p.add_argument("--lidc-volumes", default="", help="folder of LIDC-IDRI volumes for pre-training (optional)")
    p.add_argument("--lidc-max", type=int, default=250, help="how many LIDC volumes to load into memory (about 33 MB each)")
    p.add_argument("--pretrained", default="", help="an existing pre-trained checkpoint (skips the LIDC step)")
    p.add_argument("--splits", default="configs/splits/nsclc_radiogenomics_5fold.csv")
    p.add_argument("--exclude", default="", help="comma-separated patient IDs kept out of everything (held-out demo cases)")
    p.add_argument("--subset", type=int, default=0, help="use only the first N NSCLC patients (smoke tests)")
    p.add_argument("--folds", default="", help="comma-separated folds to run (default all); for a quick check")
    p.add_argument("--no-cv", action="store_true", help="skip the cross-validation (then the saved model has no summary)")
    p.add_argument("--final", action="store_true", help="train on every patient and save the checkpoint")
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint", default="", help="where to save the final model (default <out>/unet.pt)")
    p.add_argument("--iterations", type=int, default=d.iterations, help="fine-tuning iterations on NSCLC")
    p.add_argument("--pretrain-iterations", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--positive-fraction", type=float, default=d.positive_fraction)
    p.add_argument("--patch", type=int, default=d.patch[0], help="edge of the cubic training patch in voxels (smaller = less GPU memory)")
    p.add_argument("--channels", default=",".join(map(str, d.channels)), help="U-Net width per level, comma-separated")
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default=d.amp)
    p.add_argument("--seed", type=int, default=d.seed)
    return p.parse_args(argv)


def load_volumes(folder: str | Path, patients: list[str] | None = None, limit: int = 0) -> dict[str, Volume]:
    folder = Path(folder).expanduser()
    paths = sorted(folder.glob("*.npz"))
    if patients is not None:
        wanted = set(patients)
        paths = [p for p in paths if p.stem in wanted]
    if limit:
        paths = paths[:limit]
    volumes = {}
    for path in paths:
        volume = Volume.load(path)
        if volume.mask is None or not volume.mask.any():
            print(f"  skipping {path.stem}: no tumour mask", flush=True)
            continue
        volumes[path.stem] = volume
    return volumes


def main(argv=None) -> None:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = SegConfig(iterations=args.iterations, batch_size=args.batch_size, lr=args.lr, patch=(args.patch,) * 3,
                    channels=tuple(int(c) for c in args.channels.split(",")),
                    positive_fraction=args.positive_fraction, amp=args.amp, seed=args.seed)
    excluded = {p for p in args.exclude.split(",") if p}

    t0 = time.time()
    volumes = {k: v for k, v in load_volumes(args.nsclc_volumes).items() if k not in excluded}
    if args.subset:
        volumes = dict(list(volumes.items())[:args.subset])
    if not volumes:
        raise SystemExit(f"no usable volumes in {args.nsclc_volumes}; run scripts/build_seg_dataset.py first")
    print(f"{len(volumes)} NSCLC volumes loaded ({time.time() - t0:.0f}s); device {device}; config {json.dumps(cfg.as_dict())}", flush=True)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "train": cfg.as_dict(), "device": str(device),
                                                 "torch": torch.__version__, "patients": sorted(volumes)}, indent=2), encoding="utf-8")

    # 1. pre-training
    pretrained = None
    if args.pretrained:
        pretrained, _ = load_unet(args.pretrained, "cpu")
        print(f"pre-trained weights from {args.pretrained}", flush=True)
    elif args.lidc_volumes:
        lidc = load_volumes(args.lidc_volumes, limit=args.lidc_max)
        print(f"pre-training on {len(lidc)} LIDC-IDRI volumes, {args.pretrain_iterations} iterations", flush=True)
        pre_cfg = SegConfig(**{**cfg.__dict__, "iterations": args.pretrain_iterations})
        pretrained, history = train_unet(list(lidc.values()), pre_cfg, device)
        save_unet(out / "unet_lidc.pt", pretrained, pre_cfg, {"stage": "LIDC-IDRI pre-training", "volumes": sorted(lidc)})
        (out / "pretrain_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        del lidc
        pretrained = pretrained.cpu()
    else:
        print("no pre-training: training from random initialisation", flush=True)

    def fresh():
        return copy.deepcopy(pretrained) if pretrained is not None else None

    # 2. cross-validation on the shared folds
    summary = None
    if not args.no_cv:
        folds = load_splits(args.splits)
        folds = folds[folds["patient_id"].isin(volumes)]
        missing = sorted(set(volumes) - set(folds["patient_id"]))
        if missing:
            raise SystemExit(f"{len(missing)} patients have no fold in {args.splits}: {missing[:5]} ...")
        wanted = {int(f) for f in args.folds.split(",") if f} or set(folds["fold"].unique())
        results = []
        for fold in sorted(wanted):
            test_ids = sorted(folds.loc[folds["fold"] == fold, "patient_id"])
            train_ids = sorted(set(volumes) - set(test_ids))
            print(f"fold {fold}: {len(train_ids)} train / {len(test_ids)} test patients", flush=True)
            model, history = train_unet([volumes[i] for i in train_ids], cfg, device, init=fresh())
            held_out = evaluate_unet(model, {i: volumes[i] for i in test_ids}, device, patch=cfg.patch)
            held_out["fold"] = fold
            results.append(held_out)
            (out / f"history_fold{fold}.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            pd.concat(results).to_csv(out / "segmentation.csv", index=False)  # saved after every fold
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        all_results = pd.concat(results, ignore_index=True)
        summary = summarise_segmentation(all_results)
        summary["folds"] = sorted(int(f) for f in wanted)
        (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("cross-validation: " + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()}), flush=True)

    # 3. final model
    if args.final:
        print(f"final model on all {len(volumes)} patients, {cfg.iterations} iterations", flush=True)
        model, history = train_unet(list(volumes.values()), cfg, device, init=fresh())
        path = save_unet(args.checkpoint or out / "unet.pt", model, cfg,
                         {"cv": summary, "training_patients": sorted(volumes),
                          "pretrained_on": "LIDC-IDRI" if pretrained is not None else None})
        (out / "history_final.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
