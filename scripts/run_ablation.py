"""Run the Stage 5 experiments listed in configs/experiments/ablation.json, one training run per entry.

Each run is `scripts/train_multitask.py` in its own process (so a crash or an out-of-memory in one does not
lose the others) with its own folder `runs/<name>/` and a `train.log`. Runs that already have results are
skipped, so the script can be started again after an interruption and carries on where it stopped.

Options not known to this script are passed on to every training run, e.g. the data locations and the seeds:

    python scripts/run_ablation.py --nsclc-cubes ~/pulmognosis_data/processed/nsclc_radiogenomics \\
        --lung-dx-cubes ~/pulmognosis_data/processed/lung_dx --seeds 42,43,44

    python scripts/run_ablation.py --only ct_hist,ct_random --dry-run ...   # list the commands without running
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRIPT = "train_multitask.py"


def load_experiments(path: str | Path) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    for name, run in config["runs"].items():
        if not isinstance(run.get("args"), list) or not all(isinstance(a, str) for a in run["args"]):
            raise ValueError(f"run {name!r}: 'args' must be a list of strings")
        script = run.get("script", DEFAULT_SCRIPT)
        if not (ROOT / "scripts" / script).is_file():
            raise ValueError(f"run {name!r}: scripts/{script} does not exist")
    for table, spec in config["tables"].items():
        unknown = [r for r in spec["runs"] + [spec["reference"]] if r not in config["runs"]]
        if unknown:
            raise ValueError(f"table {table!r} refers to runs that are not defined: {unknown}")
    return config


def is_done(out: Path, args: list[str]) -> bool:
    """A run is finished when its metrics exist and, if it should save a final model, the model too."""
    if not (out / "metrics.json").exists():
        return False
    return "--final" not in args or (out / "final_model.pt").exists()


def command(name: str, args: list[str], runs_dir: Path, extra: list[str], script: str = DEFAULT_SCRIPT) -> list[str]:
    return [sys.executable, str(ROOT / "scripts" / script), *args, *extra,
            "--name", name, "--out", str(runs_dir / name)]


def run_logged(cmd: list[str], log_path: Path) -> int:
    """Run `cmd`, copying its output to the console and to `log_path` as it appears."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        process = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", bufsize=1)
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        return process.wait()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiments" / "ablation.json"))
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--only", default="", help="comma-separated run names (default: all)")
    parser.add_argument("--force", action="store_true", help="run again even when results exist")
    parser.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    args, extra = parser.parse_known_args(argv)

    config = load_experiments(args.config)
    names = [n for n in args.only.split(",") if n] or list(config["runs"])
    unknown = [n for n in names if n not in config["runs"]]
    if unknown:
        raise SystemExit(f"unknown runs {unknown}; defined: {list(config['runs'])}")
    runs_dir = Path(args.runs_dir)

    done, failed = [], []
    for i, name in enumerate(names, 1):
        run_args = config["runs"][name]["args"]
        out = runs_dir / name
        cmd = command(name, run_args, runs_dir, extra, config["runs"][name].get("script", DEFAULT_SCRIPT))
        if args.dry_run:
            print(" ".join(cmd))
            continue
        if not args.force and is_done(out, run_args):
            print(f"[{i}/{len(names)}] {name}: results exist, skipped", flush=True)
            continue
        print(f"\n[{i}/{len(names)}] {name}: {config['runs'][name]['change']}", flush=True)
        t0 = time.time()
        code = run_logged(cmd, out / "train.log")
        (failed if code else done).append(name)
        print(f"[{i}/{len(names)}] {name}: {'FAILED (exit code %d)' % code if code else 'done'} in {(time.time() - t0) / 60:.1f} min", flush=True)

    if not args.dry_run:
        print(f"\nfinished: {len(done)} run, {len(failed)} failed" + (f" ({', '.join(failed)}; see runs/<name>/train.log)" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
