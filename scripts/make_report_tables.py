"""Turn the results in runs/ into LaTeX tables and figures for the report.

Every number comes from a run's own output files (runs/<name>/metrics.json, oof.csv); a run that has not been
made shows as '--'. The tables are described in configs/experiments/ablation.json. Output goes to
`--out` (default report_generated/); include a table in the report with \\input{report_generated/<name>.tex}.

    python scripts/make_report_tables.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from pulmognosis.evaluation.report import (ablation_table, auc_table, load_run, robustness_table, save_roc_figure,  # noqa: E402
                                           segmentation_table)
from run_ablation import load_experiments  # noqa: E402

EXTERNAL = [("ext_lungdx_to_nsclc", "Antrenare Lung-PET-CT-Dx, test NSCLC-Radiogenomics"),
            ("ext_nsclc_to_lungdx", "Antrenare NSCLC-Radiogenomics, test Lung-PET-CT-Dx")]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--config", default=str(ROOT / "configs" / "experiments" / "ablation.json"))
    p.add_argument("--out", default="report_generated")
    args = p.parse_args(argv)

    config = load_experiments(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def write(name: str, text: str) -> None:
        (out / f"{name}.tex").write_text(text + "\n", encoding="utf-8")
        written.append(name)

    for name, spec in config["tables"].items():
        variants = [(r, config["runs"][r]["short"], config["runs"][r]["change"]) for r in spec["runs"]]
        write(name, ablation_table(args.runs, variants, spec["reference"], spec["task"], spec["caption"], spec["label"]))

    write("extern", auc_table(args.runs, EXTERNAL, "histology",
                              "Validare externă a clasificării histologice: antrenare într-un spital, test în celălalt.",
                              "tab:extern"))
    unet = load_run(args.runs, "unet")
    lung = {"patients": unet["patients"], **unet["lung_filter"]} if unet and "lung_filter" in unet else None
    write("segmentare", segmentation_table(
        [("3D U-Net (validare încrucișată, 5 pliuri)", unet),
         ("3D U-Net + filtru: doar în plămâni, fără componente sub 0,2 ml", lung)],
        "Localizarea tumorii cu 3D U-Net, evaluată pe CT-ul întreg al pacienților neutilizați la antrenare. "
        "Dice: media pe pacienți; detecție: proporția pacienților la care tumora este găsită; eroarea centrului: mediana. "
        "Detecție reușită: centrul găsit este la mai puțin de max(10 mm, jumătate din extinderea tumorii) de cel real."))

    write("robustete", robustness_table(
        args.runs, "ct_hist", "histology",
        "Robustețea clasificării histologice la localizarea automată: aceiași pacienți nevăzuți, cubul deplasat față de centrul adnotat "
        "într-o direcție aleatoare (modelele nu sunt antrenate din nou). Eroarea de centru a U-Net-ului este în tabelul de segmentare.",
        "tab:robustete"))
    figures = []
    roc = save_roc_figure(args.runs, {r: config["runs"][r]["short"] for r in config["roc"]["histology"]},
                          "histology", out / "roc_histologie.png")
    if roc:
        figures.append(roc.name)
    print(f"{len(written)} tables written to {out}/: {', '.join(written)}" + (f"; figures: {', '.join(figures)}" if figures else "; no ROC figure (no runs yet)"))
    missing = [r for r in config["runs"] if load_run(args.runs, r) is None]
    if missing:
        print(f"not run yet (shown as '--'): {', '.join(missing)}")


if __name__ == "__main__":
    main()
