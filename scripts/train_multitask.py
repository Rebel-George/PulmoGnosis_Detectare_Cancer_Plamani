"""Train the multi-task classifier (histology, EGFR, KRAS) on the cubes: cross-validation, external validation, final model.

Everything is configured here, then written next to the results (`config.json`), so a run can be repeated exactly.

Modes
-----
cv        patient-level cross-validation on the shared folds; writes oof.csv + metrics.json, and with --final
          also trains on every patient and saves final_model.pt (weights, clinical scaling, calibration, CV result).
external  train on one source (--train-source), predict the other (--test-source): histology across hospitals.

Examples (repository root, on a GPU machine)
    python scripts/train_multitask.py --name ct_hist --tasks histology --out runs/ct_hist
    python scripts/train_multitask.py --name full --tasks histology,egfr,kras --pet --clinical --final --out runs/full
    python scripts/train_multitask.py --mode external --train-source LungDx --test-source NSCLC-R --out runs/ext_lungdx_to_nsclc
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pulmognosis.classification.data import LUNG_DX, NSCLC, build_patient_table, load_cubes
from pulmognosis.classification.trainer import (AUGMENT_LEVELS, TrainConfig, cross_validate, displaced_evaluation,
                                                external_validation, fit_calibrators, save_checkpoint, summarise,
                                                train_model)
from pulmognosis.pipeline import MODEL_SPACING_MM


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = TrainConfig()
    data = p.add_argument_group("data")
    data.add_argument("--nsclc-cubes", default="~/pulmognosis_data/processed/nsclc_radiogenomics")
    data.add_argument("--lung-dx-cubes", default="", help="cubes of Lung-PET-CT-Dx; leave empty to use NSCLC-Radiogenomics only")
    data.add_argument("--nsclc-cohort", default="data/cohort/nsclc_radiogenomics.csv")
    data.add_argument("--metadata", default="data/metadata", help="folder with the TCIA clinical files")
    data.add_argument("--splits", default="configs/splits/combined_5fold.csv",
                      help="patient -> fold table (configs/splits/nsclc_radiogenomics_5fold.csv for NSCLC alone)")
    data.add_argument("--only-with-pet", action="store_true", help="keep only patients whose cube has a PET channel")
    data.add_argument("--exclude", default="", help="comma-separated patient IDs kept out of everything (held-out demo cases)")
    data.add_argument("--subset", type=int, default=0, help="stratified subset of N patients (small-data experiments)")
    run = p.add_argument_group("run")
    run.add_argument("--mode", choices=["cv", "external"], default="cv")
    run.add_argument("--train-source", default=LUNG_DX)
    run.add_argument("--test-source", default=NSCLC)
    run.add_argument("--seeds", default="42,43,44", help="comma-separated training seeds (results are averaged)")
    run.add_argument("--final", action="store_true", help="after CV, train on every patient and save final_model.pt")
    run.add_argument("--bootstrap", type=int, default=2000)
    run.add_argument("--shift-mm", default="", help="comma-separated distances (mm): also evaluate the held-out patients with the cube "
                     "displaced by that much in a random direction, as when the U-Net picks the centre (cv mode; no retraining)")
    run.add_argument("--name", default="")
    run.add_argument("--out", required=True)
    run.add_argument("--checkpoint", default="", help="where to save the final model (default <out>/final_model.pt)")
    model = p.add_argument_group("model")
    model.add_argument("--tasks", default="histology", help="comma-separated from histology,egfr,kras")
    model.add_argument("--pet", action="store_true", help="two input channels (CT, PET)")
    model.add_argument("--clinical", action="store_true", help="add the age / sex / smoking branch")
    model.add_argument("--pretrained", default=d.pretrained, choices=["medicalnet", "none"])
    model.add_argument("--epochs", type=int, default=d.epochs)
    model.add_argument("--warmup-epochs", type=int, default=d.warmup_epochs, help="epochs with the encoder frozen")
    model.add_argument("--lr-head", type=float, default=d.lr_head)
    model.add_argument("--lr-encoder", type=float, default=d.lr_encoder)
    model.add_argument("--weight-decay", type=float, default=d.weight_decay)
    model.add_argument("--batch-size", type=int, default=d.batch_size)
    model.add_argument("--accum", type=int, default=d.accum)
    model.add_argument("--bn", choices=["eval", "recal", "train"], default=d.bn)
    model.add_argument("--loss", choices=["bce", "focal"], default=d.loss)
    model.add_argument("--no-class-weights", action="store_true")
    model.add_argument("--augment", choices=list(AUGMENT_LEVELS), default=d.augment)
    model.add_argument("--pet-dropout", type=float, default=d.pet_dropout)
    model.add_argument("--dropout", type=float, default=d.dropout)
    model.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default=d.amp)
    return p.parse_args(argv)


def config_from(args) -> TrainConfig:
    return TrainConfig(
        tasks=tuple(t for t in args.tasks.split(",") if t), use_pet=args.pet, clinical=args.clinical,
        pretrained=args.pretrained, epochs=args.epochs, warmup_epochs=args.warmup_epochs, lr_head=args.lr_head,
        lr_encoder=args.lr_encoder, weight_decay=args.weight_decay, batch_size=args.batch_size, accum=args.accum,
        bn=args.bn, loss=args.loss, class_weights=not args.no_class_weights, augment=args.augment,
        pet_dropout=args.pet_dropout, dropout=args.dropout, amp=args.amp)


def build_table(args, cfg: TrainConfig) -> pd.DataFrame:
    """Patients with a cube and a label for at least one requested task, with their fold."""
    try:
        return build_patient_table(
            args.nsclc_cubes, args.nsclc_cohort, args.lung_dx_cubes, args.metadata,
            splits=args.splits if args.mode == "cv" else None, tasks=cfg.tasks,
            exclude={p for p in args.exclude.split(",") if p}, only_with_pet=args.only_with_pet, subset=args.subset)
    except ValueError as exc:
        raise SystemExit(str(exc))


def describe(table: pd.DataFrame, cfg: TrainConfig) -> str:
    lines = [f"{len(table)} patients ({table['source'].value_counts().to_dict()}), PET in {int(table['has_pet'].sum())}"]
    for task in cfg.tasks:
        known = table[task].dropna()
        lines.append(f"  {task}: {len(known)} labelled, {int(known.sum())} positive")
    return "\n".join(lines)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = config_from(args)
    cfg.validate()
    seeds = [int(s) for s in args.seeds.split(",") if s]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    table = build_table(args, cfg)
    print(describe(table, cfg), f"\ndevice {device}; seeds {seeds}; config {json.dumps(cfg.as_dict())}", flush=True)
    t0 = time.time()
    X = load_cubes(table, cfg.use_pet)
    print(f"{len(table)} cubes loaded: {tuple(X.shape)} {X.dtype}, {X.numel() * 2 / 1e9:.1f} GB in RAM ({time.time() - t0:.0f}s)", flush=True)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "train": cfg.as_dict(), "device": str(device),
                                                 "torch": torch.__version__, "patients": len(table)}, indent=2), encoding="utf-8")

    histories = {}
    if args.mode == "external":
        train_mask, test_mask = (table["source"] == args.train_source).to_numpy(), (table["source"] == args.test_source).to_numpy()
        if not train_mask.any() or not test_mask.any():
            raise SystemExit(f"need patients from both sources; have {table['source'].value_counts().to_dict()}")
        oof = external_validation(cfg, table[train_mask].reset_index(drop=True), X[train_mask],
                                  table[test_mask].reset_index(drop=True), X[test_mask], seeds, device)
    else:
        shifts = sorted({float(s) for s in args.shift_mm.split(",") if s})
        displaced: dict = {}
        after_fold = displaced_evaluation(cfg, shifts, device, MODEL_SPACING_MM, displaced) if shifts else None
        oof, histories = cross_validate(cfg, table, X, seeds, device, after_fold=after_fold)
        robustness = {}
        for shift, parts in displaced.items():
            shifted = pd.concat(parts, ignore_index=True)
            shifted.to_csv(out / f"oof_shift{shift:g}mm.csv", index=False)
            robustness[f"{shift:g}"] = summarise(shifted, n_boot=args.bootstrap)
        if robustness:
            (out / "robustness.json").write_text(json.dumps(robustness, indent=2), encoding="utf-8")
            for shift, result in robustness.items():
                for task, m in result.items():
                    if "auc" in m:
                        print(f"{task} with the cube displaced by {shift} mm: AUC {m['auc']:.3f}", flush=True)
    oof.to_csv(out / "oof.csv", index=False)
    metrics = summarise(oof, n_boot=args.bootstrap)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if histories:
        (out / "history.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")
    for task, m in metrics.items():
        if "auc" in m:
            lo, hi = m["auc_ci95"]
            print(f"{task}: AUC {m['auc']:.3f} (95% CI {lo:.3f}-{hi:.3f}); per seed {m['auc_seed_mean']:.3f} +/- {m['auc_seed_sd']:.3f}; "
                  f"{m['patients']} patients / {m['positives']} positive", flush=True)

    if args.final and args.mode == "cv":
        print(f"final model on all {len(table)} patients ({cfg.epochs} epochs)", flush=True)
        model, scaler, _ = train_model(cfg, table, X, device, None)
        path = save_checkpoint(args.checkpoint or out / "final_model.pt", model, scaler, cfg, fit_calibrators(oof), metrics, table)
        print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
