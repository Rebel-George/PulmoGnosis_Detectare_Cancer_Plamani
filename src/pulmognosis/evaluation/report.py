"""LaTeX tables and comparison statistics from the training runs (runs/<name>/metrics.json, oof.csv).

Nothing here makes up a number: every cell is read from a run's own output, and a run that has not been
made yet shows as '--'. Romanian labels, because the report is in Romanian.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pulmognosis.evaluation.delong import delong_test

DASH = "--"


def fmt_auc(metrics: dict | None) -> str:
    """'0,64 (0,53--0,74)' or '--'; the decimal comma is the Romanian convention."""
    if not metrics or "auc" not in metrics:
        return DASH
    lo, hi = metrics["auc_ci95"]
    return f"{metrics['auc']:.2f} ({lo:.2f}--{hi:.2f})".replace(".", ",")


def fmt_counts(metrics: dict | None) -> str:
    return DASH if not metrics or "patients" not in metrics else f"{metrics['patients']} / {metrics['positives']}"


def fmt_number(value, digits: int = 2) -> str:
    return DASH if value is None or (isinstance(value, float) and not np.isfinite(value)) else f"{value:.{digits}f}".replace(".", ",")


def load_run(runs: str | Path, name: str) -> dict | None:
    """The metrics of a run, or None when it has not been made."""
    path = Path(runs) / name / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_oof(runs: str | Path, name: str) -> pd.DataFrame | None:
    path = Path(runs) / name / "oof.csv"
    return pd.read_csv(path, dtype={"patient_id": str}) if path.exists() else None


def mean_probability(oof: pd.DataFrame, task: str) -> pd.DataFrame:
    """One row per patient: label and the seed-averaged probability for `task`."""
    group = oof[(oof["task"] == task) & oof["y"].notna()].copy()
    group["prob"] = 1.0 / (1.0 + np.exp(-group["logit"]))
    return group.groupby("patient_id").agg(y=("y", "first"), prob=("prob", "mean")).reset_index()


def compare_runs(oof_a: pd.DataFrame, oof_b: pd.DataFrame, task: str) -> dict | None:
    """DeLong test between two runs on the patients they both scored; None when they share too few of them."""
    a, b = mean_probability(oof_a, task), mean_probability(oof_b, task)
    both = a.merge(b, on="patient_id", suffixes=("_a", "_b"))
    if len(both) < 10 or both["y_a"].nunique() < 2:
        return None
    result = delong_test(both["y_a"], both["prob_a"], both["prob_b"])
    return {**result, "patients": int(len(both)), "positives": int(both["y_a"].sum())}


def ablation_table(runs: str | Path, variants: list[tuple[str, str, str]], reference: str, task: str = "histology",
                   caption: str = "", label: str = "tab:ablatie") -> str:
    """Rows = (run name, short name, what changed). Columns: patients / positives, AUC (CI), AUC change, DeLong p
    against the reference run (only when both runs scored the same patients)."""
    ref_oof = load_oof(runs, reference)
    lines = [r"\begin{table}[h]", r"\centering", r"\small", r"\begin{tabular}{@{}p{5.4cm}cccc@{}}", r"\toprule",
             r"\textbf{Variantă} & \textbf{Pacienți / pozitivi} & \textbf{AUC (IÎ 95\%)} & \textbf{$\Delta$AUC} & \textbf{$p$ (DeLong)} \\ \midrule"]
    for name, short, _ in variants:
        metrics = (load_run(runs, name) or {}).get(task)
        delta, p = DASH, DASH
        oof = load_oof(runs, name)
        if name != reference and oof is not None and ref_oof is not None:
            cmp = compare_runs(oof, ref_oof, task)
            if cmp:
                delta, p = fmt_number(cmp["difference"], 2), fmt_number(cmp["p"], 3)
        lines.append(f"{short} & {fmt_counts(metrics)} & {fmt_auc(metrics)} & {delta} & {p} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)


def auc_table(runs: str | Path, rows: list[tuple[str, str]], task: str, caption: str, label: str) -> str:
    """Rows = (run name, label). Patients / positives and AUC (CI) for runs that are independent of each other
    (different test populations), where a paired comparison would not be meaningful."""
    lines = [r"\begin{table}[h]", r"\centering", r"\small", r"\begin{tabular}{@{}p{7.4cm}cc@{}}", r"\toprule",
             r"\textbf{Experiment} & \textbf{Pacienți / pozitivi} & \textbf{AUC (IÎ 95\%)} \\ \midrule"]
    for name, text in rows:
        metrics = (load_run(runs, name) or {}).get(task)
        lines.append(f"{text} & {fmt_counts(metrics)} & {fmt_auc(metrics)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)


def roc_points(oof: pd.DataFrame, task: str) -> tuple[np.ndarray, np.ndarray, float]:
    from sklearn.metrics import roc_auc_score, roc_curve

    mean = mean_probability(oof, task)
    fpr, tpr, _ = roc_curve(mean["y"], mean["prob"])
    return fpr, tpr, float(roc_auc_score(mean["y"], mean["prob"]))


def confusion_matrix(oof: pd.DataFrame, task: str, threshold: float = 0.5) -> np.ndarray:
    """[[TN, FP], [FN, TP]] at `threshold` on the seed-averaged probability."""
    mean = mean_probability(oof, task)
    pred = (mean["prob"] >= threshold).astype(int)
    y = mean["y"].astype(int)
    return np.array([[((y == 0) & (pred == 0)).sum(), ((y == 0) & (pred == 1)).sum()],
                     [((y == 1) & (pred == 0)).sum(), ((y == 1) & (pred == 1)).sum()]])


def save_roc_figure(runs: str | Path, names: dict[str, str], task: str, path: str | Path) -> Path | None:
    """ROC curves of several runs in one picture; runs that were not made are skipped. None if none exist."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    drawn = 0
    for name, label in names.items():
        oof = load_oof(runs, name)
        if oof is None or task not in set(oof["task"]):
            continue
        fpr, tpr, auc = roc_points(oof, task)
        ax.plot(fpr, tpr, label=f"{label} (AUC {auc:.2f})".replace(".", ","))
        drawn += 1
    if not drawn:
        plt.close(fig)
        return None
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
    ax.set_xlabel("Rata fals-pozitivă")
    ax.set_ylabel("Rata adevărat-pozitivă")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def robustness_table(runs: str | Path, name: str, task: str, caption: str, label: str) -> str:
    """AUC of one run as the classifier's cube is displaced from the annotated centre (robustness.json).

    The first row is the normal evaluation (centre = the radiologist's annotation). The others are the same held-out
    patients with the cube displaced by the stated distance in a random direction: what the app's U-Net centre costs.
    """
    run = load_run(runs, name) or {}
    path = Path(runs) / name / "robustness.json"
    shifted = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    lines = [r"\begin{table}[h]", r"\centering", r"\small", r"\begin{tabular}{@{}p{8.2cm}c@{}}", r"\toprule",
             r"\textbf{Deplasarea cubului față de centrul adnotat} & \textbf{AUC (IÎ 95\%)} \\ \midrule",
             f"0 mm (centrul adnotat) & {fmt_auc(run.get(task))} \\\\"]
    for shift in sorted(shifted, key=float):
        lines.append(f"{shift.replace('.', ',')} mm & {fmt_auc(shifted[shift].get(task))} \\\\")
    if not shifted:
        lines.append(f"-- & {DASH} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)


def segmentation_table(rows: list[tuple[str, dict | None]], caption: str, label: str = "tab:segmentare") -> str:
    """Rows = (name, summary from `summarise_segmentation` or None)."""
    lines = [r"\begin{table}[h]", r"\centering", r"\small", r"\begin{tabular}{@{}p{4.6cm}cccc@{}}", r"\toprule",
             r"\textbf{Model} & \textbf{Pacienți} & \textbf{Dice (medie)} & \textbf{Sensibilitate detecție} & \textbf{Eroare centru (mediană, mm)} \\ \midrule"]
    for name, s in rows:
        if not s:
            lines.append(f"{name} & {DASH} & {DASH} & {DASH} & {DASH} \\\\")
        else:
            lines.append(f"{name} & {s['patients']} & {fmt_number(s['dice_mean'])} & {fmt_number(s['detection_sensitivity'])} & "
                         f"{fmt_number(s['centre_error_mm_median'], 1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)
