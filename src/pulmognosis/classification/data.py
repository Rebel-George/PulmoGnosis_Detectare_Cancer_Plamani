"""Training tables and in-memory cubes for the multi-task classifier.

One row per patient with a cube: labels (histology: 0 adenocarcinoma / 1 squamous, EGFR and KRAS: 1 mutant /
0 wild type, NaN = unknown), the clinical inputs and the cube path. The two datasets are harmonised:

- smoking is `smoking_ever` (never = 0, former / current = 1), the only form Lung-PET-CT-Dx records;
- Lung-PET-CT-Dx has no EGFR / KRAS labels (NaN), and only some patients have a PET.

Normalisation statistics (age) are fitted on the training patients of each fold only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pulmognosis.classification.multitask import CLINICAL_FEATURES, PET_SUV_CAP, TASKS
from pulmognosis.data.lung_pet_ct_dx import read_clinical
from pulmognosis.preprocessing.intensity import normalize_ct

HISTOLOGY_LABEL = {"adenocarcinoma": 0.0, "squamous": 1.0}  # NOS, small cell and large cell are left out
SMOKING_EVER = {"never": 0.0, "former": 1.0, "current": 1.0}
NSCLC, LUNG_DX = "NSCLC-R", "LungDx"


def _cube_has_pet(path: Path) -> bool:
    with np.load(path) as z:
        return bool(z["has_pet"]) if "has_pet" in z.files else "pet" in z.files


def _with_cubes(df: pd.DataFrame, cubes: Path) -> pd.DataFrame:
    df = df.copy()
    df["path"] = [Path(cubes) / f"{p}.npz" for p in df["patient_id"]]
    df = df[df["path"].map(Path.exists)].reset_index(drop=True)
    df["has_pet"] = [_cube_has_pet(p) for p in df["path"]]
    return df


def nsclc_table(cohort_csv: str | Path, cubes: str | Path) -> pd.DataFrame:
    """NSCLC-Radiogenomics patients that have a cube (cohort table from `scripts/build_cohort.py`)."""
    cohort = pd.read_csv(cohort_csv, dtype={"patient_id": str})
    df = pd.DataFrame({
        "patient_id": cohort["patient_id"],
        "source": NSCLC,
        "histology": cohort["histology"].map(HISTOLOGY_LABEL),
        "egfr": cohort["egfr"],
        "kras": cohort["kras"],
        "age": cohort["age"],
        "sex": cohort["sex"],
        "smoking_ever": cohort["smoking"].map(SMOKING_EVER),
    })
    return _with_cubes(df, Path(cubes))


def lung_dx_table(metadata_dir: str | Path, cubes: str | Path) -> pd.DataFrame:
    """Lung-PET-CT-Dx patients that have a cube (clinical spreadsheet from TCIA)."""
    clinical = read_clinical(metadata_dir)
    df = pd.DataFrame({
        "patient_id": clinical["patient_id"],
        "source": LUNG_DX,
        "histology": clinical["histology"].map(HISTOLOGY_LABEL),
        "egfr": np.nan,
        "kras": np.nan,
        "age": clinical["age"],
        "sex": clinical["sex"],
        "smoking_ever": clinical["smoking_ever"],
    })
    return _with_cubes(df, Path(cubes))


def combine_tables(*tables: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([t for t in tables if len(t)], ignore_index=True)


def build_patient_table(nsclc_cubes: str | Path, nsclc_cohort: str | Path, lung_dx_cubes: str | Path = "",
                        metadata: str | Path = "data/metadata", splits: str | Path | None = None,
                        tasks: tuple[str, ...] = ("histology",), exclude: tuple[str, ...] | set[str] = (),
                        only_with_pet: bool = False, subset: int = 0) -> pd.DataFrame:
    """The patients a run uses: one row each, with labels, clinical inputs, cube path and (if `splits`) the fold.

    Shared by the network and baseline scripts, so both always see the same patients and the same folds.
    Patients without a label for any of `tasks`, in `exclude`, or (with `only_with_pet`) without a PET are dropped.
    """
    from pulmognosis.evaluation.splits import load_splits

    tables = [nsclc_table(nsclc_cohort, Path(nsclc_cubes).expanduser())]
    if lung_dx_cubes:
        tables.append(lung_dx_table(metadata, Path(lung_dx_cubes).expanduser()))
    table = combine_tables(*tables)
    table = table[~table["patient_id"].isin(set(exclude))]
    if only_with_pet:
        table = table[table["has_pet"]]
    table = table[table[list(tasks)].notna().any(axis=1)].reset_index(drop=True)
    if splits is not None:
        table = table.merge(load_splits(splits)[["patient_id", "fold"]], on="patient_id", how="left")
        missing = table["fold"].isna()
        if missing.any():
            raise ValueError(f"{int(missing.sum())} patients have no fold in {splits}: {list(table.loc[missing, 'patient_id'][:5])} ...")
        table["fold"] = table["fold"].astype(int)
    if subset and subset < len(table):
        from sklearn.model_selection import train_test_split

        key = table["histology"].fillna(-1).astype(str) + table["source"]
        table, _ = train_test_split(table, train_size=subset, stratify=key, random_state=42)
        table = table.reset_index(drop=True)
    return table


@dataclass
class ClinicalScaler:
    """Age standardisation (fitted on training patients) plus the 0/1 codes for sex and smoking."""

    age_mean: float
    age_std: float

    @classmethod
    def fit(cls, rows: pd.DataFrame) -> "ClinicalScaler":
        age = rows["age"].dropna()
        return cls(float(age.mean()), float(max(age.std(), 1e-6)))

    def transform(self, rows: pd.DataFrame) -> np.ndarray:
        """(n, 3) in CLINICAL_FEATURES order; a missing value becomes the training mean (0 after scaling)."""
        age_z = ((rows["age"] - self.age_mean) / self.age_std).fillna(0.0)
        sex = (rows["sex"] == "F").astype(float).where(rows["sex"].isin(["M", "F"]), 0.5)
        smoking = rows["smoking_ever"].fillna(0.5)
        out = np.column_stack([age_z, sex, smoking]).astype(np.float32)
        assert out.shape[1] == len(CLINICAL_FEATURES)
        return out


def task_arrays(rows: pd.DataFrame, tasks: tuple[str, ...] = TASKS) -> tuple[dict, dict]:
    """Per task: float labels (0 where unknown) and a 0/1 mask of known labels, as tensors."""
    labels, masks = {}, {}
    for task in tasks:
        y = rows[task].to_numpy(dtype=float)
        known = ~np.isnan(y)
        labels[task] = torch.tensor(np.where(known, y, 0.0), dtype=torch.float32)
        masks[task] = torch.tensor(known.astype(np.float32))
    return labels, masks


def load_cube(path: str | Path, use_pet: bool) -> np.ndarray:
    """(C, D, H, W) float16: CT as [0, 1] (-1000..400 HU), PET as SUV / cap (zeros when the cube has no PET)."""
    with np.load(path) as z:
        channels = [normalize_ct(z["ct"].astype(np.float32))]
        if use_pet:
            has_pet = ("pet" in z.files) and (bool(z["has_pet"]) if "has_pet" in z.files else True)
            channels.append(np.clip(z["pet"].astype(np.float32), 0.0, PET_SUV_CAP) / PET_SUV_CAP if has_pet
                            else np.zeros_like(channels[0]))
    return np.stack(channels).astype(np.float16)


def load_cubes(rows: pd.DataFrame, use_pet: bool) -> torch.Tensor:
    """All cubes of `rows` in one float16 tensor (N, C, D, H, W): about 4 MB per CT channel at 128^3."""
    first = load_cube(rows["path"].iloc[0], use_pet)
    out = torch.empty((len(rows), *first.shape), dtype=torch.float16)
    out[0] = torch.from_numpy(first)
    for i, path in enumerate(rows["path"].iloc[1:], start=1):
        out[i] = torch.from_numpy(load_cube(path, use_pet))
    return out
