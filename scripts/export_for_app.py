"""Put the trained models where the app looks for them, and say what the app will do with them.

    python scripts/export_for_app.py --classifier runs/full/final_model.pt --unet runs/unet/unet.pt --zip ~/pulmognosis_modele.zip

Both files are checked first (readable with the safe loader, produced by this project, carrying their cross-validation
results). They are copied to checkpoints/pulmonet.pt and checkpoints/unet.pt of the repository; `--zip` also packs them
for download to the laptop, where they go into the same folder of the repository. The files are not committed: this repository has
no .gitignore, the folder checkpoints/ is covered by the local rules in .git/info/exclude (PLAN.md section 4.1; the notebooks add them).

Run with no options to only print what the app would do with the files that are already in place.
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_classifier(path: Path) -> list[str]:
    from pulmognosis.classification.trainer import load_checkpoint

    _, blob = load_checkpoint(path)
    problems = [f"missing '{key}'" for key in ("cv", "clinical_scaler", "architecture") if not blob.get(key)]
    if not any("auc" in v for v in (blob.get("cv") or {}).values() if isinstance(v, dict)):
        problems.append("no cross-validation AUC inside: the app could not tell whether to trust it (use `train_multitask.py --final`)")
    return problems


def check_unet(path: Path) -> list[str]:
    from pulmognosis.segmentation.trainer import load_unet

    _, blob = load_unet(path)
    return [] if blob.get("cv") else ["no cross-validation summary inside (the app will not show how well it localises; run without --no-cv)"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--classifier", default="", help="final_model.pt written by train_multitask.py --final")
    p.add_argument("--unet", default="", help="unet.pt written by train_unet.py --final")
    p.add_argument("--out", default=str(ROOT / "checkpoints"))
    p.add_argument("--zip", default="", help="also write a zip with the checkpoints and the description")
    args = p.parse_args(argv)

    from pulmognosis.inference_trained import describe_models

    out = Path(args.out)
    copied = []
    for label, source, target, check in (("classifier", args.classifier, "pulmonet.pt", check_classifier),
                                         ("U-Net", args.unet, "unet.pt", check_unet)):
        if not source:
            continue
        source = Path(source).expanduser()
        if not source.is_file():
            raise SystemExit(f"{label}: {source} does not exist")
        try:
            problems = check(source)
        except Exception as exc:
            raise SystemExit(f"{label}: {source} cannot be used by the app: {type(exc).__name__}: {exc}")
        for problem in problems:
            print(f"WARNING ({label}): {problem}")
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out / target)
        copied.append(out / target)
        print(f"{label}: {source} -> {out / target} ({(out / target).stat().st_size / 1e6:.0f} MB)")

    root = out.parent if out.name == "checkpoints" else ROOT
    report = describe_models(root)
    print("\nWhat the app will do with these files:\n  " + "\n  ".join(report))
    if args.zip and copied:
        zip_path = Path(args.zip).expanduser()
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for file in copied:
                z.write(file, f"checkpoints/{file.name}")
            z.writestr("MODELE.txt", "Copy the checkpoints/ folder into the repository root, then: streamlit run app/streamlit_app.py\n\n"
                       + "\n".join(report) + "\n")
        print(f"\nwrote {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB): download it and unpack it in the repository root on the laptop")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
