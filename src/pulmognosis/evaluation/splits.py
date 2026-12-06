"""Patient-level, stratified cross-validation folds shared by every model.

The folds are generated once (fixed seed), saved as a small CSV under
configs/splits/ and reused, so all models are compared on exactly the same
patients. Stratification combines EGFR and KRAS status (including "unknown"),
so mutants of both kinds are spread evenly across folds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

DEFAULT_SPLITS = Path("configs/splits/nsclc_radiogenomics_5fold.csv")


def _status(value: float) -> str:
    return "?" if np.isnan(value) else ("M" if value == 1 else "W")


def stratification_key(cohort: pd.DataFrame, n_splits: int) -> pd.Series:
    """EGFR×KRAS status per patient; strata too small to spread over the folds are merged."""
    key = cohort["egfr"].map(_status) + cohort["kras"].map(_status)
    counts = key.value_counts()
    key = key.where(~key.isin(counts[counts < n_splits].index), "rare")
    if (key == "rare").sum() < n_splits:  # still too small: join the largest stratum
        key = key.replace("rare", key[key != "rare"].value_counts().idxmax())
    return key


def make_splits(cohort: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """One row per patient with its fold number (0 … n_splits-1)."""
    key = stratification_key(cohort, n_splits)
    folds = np.empty(len(cohort), dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, test_idx) in enumerate(skf.split(np.zeros(len(cohort)), key)):
        folds[test_idx] = fold
    return pd.DataFrame({"patient_id": cohort["patient_id"].values, "fold": folds})


def extend_splits(existing: pd.DataFrame, new_patients: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Add patients of another dataset to existing folds without moving anyone already assigned.

    `new_patients` needs `patient_id`, `histology` and `source`. They are spread over the folds stratified by
    histology: each histology is dealt out starting from the fold that has the fewest patients of it so far
    (ties: the fold with the fewest patients overall). Existing patients keep their fold, so results on the
    original cohort stay comparable with earlier runs.
    """
    rng = np.random.default_rng(seed)
    out = existing[["patient_id", "fold"]].assign(source=existing["source"] if "source" in existing else "NSCLC-R")
    new = new_patients.drop_duplicates("patient_id")
    new = new[~new["patient_id"].isin(out["patient_id"])]
    counts = np.zeros(n_splits, dtype=int)
    rows = []
    for _, group in new.groupby(new["histology"].fillna("unknown"), sort=True):
        ids = group["patient_id"].to_numpy().copy()
        rng.shuffle(ids)
        per_fold = np.zeros(n_splits, dtype=int)
        source = dict(zip(group["patient_id"], group["source"]))
        for patient in ids:
            fold = int(min(range(n_splits), key=lambda f: (per_fold[f], counts[f], f)))
            per_fold[fold] += 1
            counts[fold] += 1
            rows.append((patient, fold, source[patient]))
    added = pd.DataFrame(rows, columns=["patient_id", "fold", "source"])
    return pd.concat([out, added], ignore_index=True)


def save_splits(splits: pd.DataFrame, path: str | Path = DEFAULT_SPLITS) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(path, index=False)
    return path


def load_splits(path: str | Path = DEFAULT_SPLITS) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"patient_id": str})


def fold_summary(cohort: pd.DataFrame, splits: pd.DataFrame, target: str) -> pd.DataFrame:
    """Patients with a known label and positives per fold, as the report must show."""
    df = cohort.merge(splits, on="patient_id")
    df = df[df[target].notna()]
    return df.groupby("fold")[target].agg(patients="count", positives="sum").astype(int)
