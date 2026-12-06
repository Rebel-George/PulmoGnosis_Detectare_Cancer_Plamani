"""Baselines for the histology task, evaluated exactly like the networks (same folds, same output files).

A network's AUC means little without something simple to compare it with, and the comparison can expose
shortcuts. Four baselines:

- clinical          age, sex, smoking only (what a clinician knew before the scan)
- size              tumour extent only (largest dimension and volume of the box / mask)
- size_clinical     both
- acquisition       how the scan was made (slice thickness, pixel size, number of slices) and which hospital's
                    data it is. If this beats chance by a lot, an image model could be learning the scanner,
                    not the tumour: the check that matters most for a small multi-source dataset.

Fixed in advance: L2-regularised logistic regression, C = 1, balanced class weights, features standardised
on the training folds only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASELINES = {
    "clinical": ["age", "sex_female", "smoking_ever"],
    "size": ["extent_max_mm", "log_volume_ml"],
    "size_clinical": ["extent_max_mm", "log_volume_ml", "age", "sex_female", "smoking_ever"],
    "acquisition": ["slice_thickness_mm", "pixel_spacing_mm", "ct_slices", "source_lung_dx"],
}


def tumour_size_features(paths: pd.Series) -> pd.DataFrame:
    """Extent (mm, three axes) of the tumour as stored in each cube -> largest dimension and a box volume."""
    rows = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            extent = np.asarray(z["extent_mm"], dtype=float) if "extent_mm" in z.files else np.full(3, np.nan)
        rows.append({"extent_max_mm": float(np.nanmax(extent)) if np.isfinite(extent).any() else np.nan,
                     "log_volume_ml": float(np.log10(max(np.prod(extent) / 1000.0, 1e-3))) if np.isfinite(extent).all() else np.nan})
    return pd.DataFrame(rows, index=paths.index)


def acquisition_features(table: pd.DataFrame, cube_dirs: list[str | Path]) -> pd.DataFrame:
    """Scan parameters from the build logs written next to the cubes (columns ct_spacing_mm 'x.xxxy.yyz.zz', ct_slices)."""
    logs = []
    for folder in cube_dirs:
        path = Path(folder).expanduser() / "build_log.csv"
        if path.exists():
            logs.append(pd.read_csv(path, dtype={"patient_id": str}))
    log = pd.concat(logs, ignore_index=True).drop_duplicates("patient_id") if logs else pd.DataFrame(columns=["patient_id"])
    spacing = log["ct_spacing_mm"].astype(str).str.split("x", expand=True).astype(float) if "ct_spacing_mm" in log and len(log) else pd.DataFrame()
    parsed = pd.DataFrame({"patient_id": log["patient_id"]})
    if len(spacing.columns) == 3:
        parsed["pixel_spacing_mm"] = spacing[0].to_numpy()
        parsed["slice_thickness_mm"] = spacing[2].to_numpy()
    if "ct_slices" in log:
        parsed["ct_slices"] = log["ct_slices"].to_numpy()
    merged = table[["patient_id"]].merge(parsed, on="patient_id", how="left")
    merged["source_lung_dx"] = (table["source"].to_numpy() == "LungDx").astype(float)
    return merged.drop(columns="patient_id").set_index(table.index)


def baseline_features(table: pd.DataFrame, cube_dirs: list[str | Path] | None = None) -> pd.DataFrame:
    """`table` (from classification.data) plus every baseline feature; missing ones are NaN."""
    out = table.copy()
    out["sex_female"] = (table["sex"].astype(str).str.upper().str[:1] == "F").astype(float).where(table["sex"].notna())
    out = pd.concat([out, tumour_size_features(table["path"]), acquisition_features(table, cube_dirs or [])], axis=1)
    return out


def cross_validate_baseline(rows: pd.DataFrame, features: list[str], task: str = "histology") -> pd.DataFrame:
    """Out-of-fold logits in the format the networks use (patient_id, fold, seed, task, y, logit).

    Only patients with a known label and every feature take part; `rows` needs a `fold` column.
    """
    data = rows.dropna(subset=[task, *features]).reset_index(drop=True)
    parts = []
    for fold in sorted(data["fold"].unique()):
        test = data["fold"] == fold
        train = data[~test]
        if train[task].nunique() < 2:
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
        model.fit(train[features].to_numpy(float), train[task].to_numpy(int))
        logits = model.decision_function(data.loc[test, features].to_numpy(float))
        parts.append(pd.DataFrame({"patient_id": data.loc[test, "patient_id"].to_numpy(), "fold": int(fold), "seed": 0, "task": task,
                                   "y": data.loc[test, task].to_numpy(float), "logit": logits}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["patient_id", "fold", "seed", "task", "y", "logit"])
