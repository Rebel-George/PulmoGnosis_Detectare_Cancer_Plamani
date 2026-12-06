"""The experiment runner and the report-table generator (no training involved)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_run(runs: Path, name: str, auc=0.7, rng=None, task="histology", n=40):
    """A finished run: metrics.json and oof.csv in the layout train_multitask.py writes."""
    rng = rng or np.random.default_rng(0)
    folder = runs / name
    folder.mkdir(parents=True)
    y = (np.arange(n) % 3 == 0).astype(float)
    logit = rng.normal(0, 1, n) + (y * 2 - 1) * 0.8
    pd.DataFrame({"patient_id": [f"P{i:02d}" for i in range(n)], "task": task, "seed": 0, "y": y, "logit": logit}).to_csv(
        folder / "oof.csv", index=False)
    (folder / "metrics.json").write_text(json.dumps({task: {"auc": auc, "auc_ci95": [auc - 0.1, auc + 0.1], "patients": n,
                                                            "positives": int(y.sum())}}), encoding="utf-8")


def test_experiment_file_is_consistent_and_every_table_run_is_defined():
    runner = _load_script("run_ablation")
    config = runner.load_experiments(ROOT / "configs" / "experiments" / "ablation.json")
    for table in config["tables"].values():
        assert table["reference"] in table["runs"]  # the reference is a row of its own table
    for name in config["roc"]["histology"]:
        assert name in config["runs"]
    # one thing changes at a time: the PET comparison has a CT-only reference on the same PET-only patients
    assert "--only-with-pet" in config["runs"]["pet_ct"]["args"] and "--only-with-pet" in config["runs"]["pet_ctpet"]["args"]
    assert "--pet" in config["runs"]["pet_ctpet"]["args"] and "--pet" not in config["runs"]["pet_ct"]["args"]


def test_every_run_is_accepted_by_its_own_script_parser():
    runner = _load_script("run_ablation")
    train = _load_script("train_multitask")
    config = runner.load_experiments(ROOT / "configs" / "experiments" / "ablation.json")
    for name, run in config["runs"].items():
        if run.get("script", "train_multitask.py") == "run_baselines.py":
            from pulmognosis.evaluation.baselines import BASELINES

            assert run["args"][0] == "--features" and run["args"][1] in BASELINES, name
            continue
        args = train.parse_args([*run["args"], "--out", "x"])  # exits on an unknown option
        if "--mode" not in run["args"]:
            train.config_from(args).validate()  # and the resulting configuration is valid


def test_baseline_runs_get_their_own_script_and_the_shared_options(tmp_path, capsys):
    runner = _load_script("run_ablation")
    runner.main(["--only", "baseline_clinical,ct_hist", "--dry-run", "--runs-dir", str(tmp_path), "--seeds", "1,2"])
    first, second = capsys.readouterr().out.strip().splitlines()
    assert "run_baselines.py" in first and "--features clinical" in first and "--seeds 1,2" in first
    assert "train_multitask.py" in second and "run_baselines.py" not in second


def test_baselines_find_the_planted_signal_and_only_there(tmp_path):
    from pulmognosis.evaluation.baselines import (BASELINES, baseline_features, cross_validate_baseline)
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    n = 100
    y = (np.arange(n) % 2).astype(float)
    cubes = tmp_path / "cubes"
    cubes.mkdir()
    ids = [f"P{i:03d}" for i in range(n)]
    for i, pid in enumerate(ids):
        extent = np.array([20.0, 20.0, 20.0]) * (1.6 if y[i] else 1.0) * rng.uniform(0.9, 1.1)  # squamous: bigger tumours
        np.savez(cubes / f"{pid}.npz", ct=np.zeros((2, 2, 2), np.float16), extent_mm=extent, has_pet=False)
    pd.DataFrame({"patient_id": ids, "ct_spacing_mm": "0.98x0.98x2.50", "ct_slices": rng.integers(100, 140, n)}).to_csv(cubes / "build_log.csv", index=False)
    table = pd.DataFrame({"patient_id": ids, "source": "NSCLC-R", "histology": y, "age": rng.normal(65, 8, n),  # age: pure noise
                          "sex": rng.choice(["M", "F"], n), "smoking_ever": rng.integers(0, 2, n).astype(float),
                          "path": [cubes / f"{p}.npz" for p in ids], "fold": np.arange(n) % 5})

    features = baseline_features(table, [cubes])
    assert {"extent_max_mm", "log_volume_ml", "sex_female", "slice_thickness_mm", "pixel_spacing_mm", "ct_slices", "source_lung_dx"} <= set(features.columns)
    assert features["slice_thickness_mm"].eq(2.5).all() and features["pixel_spacing_mm"].eq(0.98).all()

    def auc(name):
        oof = cross_validate_baseline(features, BASELINES[name])
        assert sorted(oof["patient_id"]) == sorted(ids) and set(oof.columns) >= {"patient_id", "fold", "seed", "task", "y", "logit"}
        return roc_auc_score(oof["y"], oof["logit"])

    assert auc("size") > 0.9  # the planted signal is found
    assert auc("clinical") < 0.7  # noise stays near chance
    assert auc("acquisition") < 0.7  # a constant spacing and random slice counts carry nothing


def test_baseline_script_end_to_end_writes_the_same_files_as_a_network_run(tmp_path):
    script = _load_script("run_baselines")
    rng = np.random.default_rng(1)
    n = 40
    cubes = tmp_path / "cubes"
    cubes.mkdir()
    ids = [f"R01-{i:03d}" for i in range(n)]
    y = np.arange(n) % 2
    for pid in ids:
        np.savez(cubes / f"{pid}.npz", ct=np.zeros((2, 2, 2), np.float16), extent_mm=np.array([25.0, 22.0, 20.0]), has_pet=False)
    pd.DataFrame({"patient_id": ids, "histology": np.where(y, "squamous", "adenocarcinoma"), "egfr": np.nan, "kras": np.nan,
                  "age": rng.normal(65, 8, n), "sex": rng.choice(["M", "F"], n), "smoking": rng.choice(["never", "former", "current"], n)}
                 ).to_csv(tmp_path / "cohort.csv", index=False)
    pd.DataFrame({"patient_id": ids, "fold": np.arange(n) % 4}).to_csv(tmp_path / "splits.csv", index=False)
    out = tmp_path / "run"
    script.main(["--features", "clinical", "--nsclc-cubes", str(cubes), "--nsclc-cohort", str(tmp_path / "cohort.csv"),
                 "--splits", str(tmp_path / "splits.csv"), "--out", str(out), "--bootstrap", "50", "--seeds", "1,2"])
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["histology"]["patients"] == n and (out / "oof.csv").exists() and (out / "config.json").exists()
    assert json.loads((out / "config.json").read_text())["ignored_options"] == ["--seeds", "1,2"]  # accepted, and said to be ignored



def test_dry_run_prints_one_command_per_run_with_the_shared_options(tmp_path, capsys):
    runner = _load_script("run_ablation")
    code = runner.main(["--only", "ct_hist,ct_random", "--dry-run", "--runs-dir", str(tmp_path), "--seeds", "1,2",
                        "--nsclc-cubes", "/data/cubes"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert code == 0 and len(lines) == 2
    assert "--seeds 1,2" in lines[0] and "--nsclc-cubes /data/cubes" in lines[0] and "--name ct_hist" in lines[0]
    assert "--pretrained none" in lines[1] and "--name ct_random" in lines[1]
    assert not (tmp_path / "ct_hist").exists()  # a dry run creates nothing


def test_a_finished_run_is_skipped_but_a_final_model_that_is_missing_is_not(tmp_path, capsys):
    runner = _load_script("run_ablation")
    _fake_run(tmp_path, "ct_hist")
    assert runner.is_done(tmp_path / "ct_hist", ["--tasks", "histology"])
    assert not runner.is_done(tmp_path / "ct_hist", ["--tasks", "histology", "--final"])  # --final wants final_model.pt too
    (tmp_path / "ct_hist" / "final_model.pt").write_bytes(b"x")
    assert runner.is_done(tmp_path / "ct_hist", ["--final"])
    assert not runner.is_done(tmp_path / "never_run", [])
    runner.main(["--only", "ct_hist", "--runs-dir", str(tmp_path)])  # nothing to do, and no training process is started
    assert "skipped" in capsys.readouterr().out


def test_unknown_run_names_are_refused():
    runner = _load_script("run_ablation")
    with pytest.raises(SystemExit, match="unknown runs"):
        runner.main(["--only", "nope", "--dry-run"])


def test_tables_contain_only_what_the_runs_contain_and_dashes_for_the_rest(tmp_path):
    maker = _load_script("make_report_tables")
    runs = tmp_path / "runs"
    _fake_run(runs, "ct_hist", auc=0.70, rng=np.random.default_rng(1))
    _fake_run(runs, "ct_random", auc=0.62, rng=np.random.default_rng(2))
    out = tmp_path / "out"
    maker.main(["--runs", str(runs), "--out", str(out)])

    text = (out / "ablatie_histologie.tex").read_text(encoding="utf-8")
    assert "0,70 (0,60--0,80)" in text and "0,62 (0,52--0,72)" in text  # decimal commas, CI from the run
    assert text.count(r"\begin{table}") == 1 and text.count(r"\end{table}") == 1
    rows = {line.split(" & ")[0]: line for line in text.splitlines() if " & " in line and "textbf" not in line}
    assert rows["CT + PET + date clinice, multi-sarcină"].count("--") == 4  # not run: counts, AUC, change and p are all dashes
    assert "--" in (out / "extern.tex").read_text(encoding="utf-8") and (out / "segmentare.tex").exists()
    assert (out / "roc_histologie.png").exists()


def test_the_paired_comparison_only_appears_when_both_runs_exist(tmp_path):
    maker = _load_script("make_report_tables")
    runs = tmp_path / "runs"
    _fake_run(runs, "ct_hist", auc=0.70, rng=np.random.default_rng(1))
    _fake_run(runs, "ct_random", auc=0.62, rng=np.random.default_rng(2))
    maker.main(["--runs", str(runs), "--out", str(tmp_path / "out")])
    text = (tmp_path / "out" / "ablatie_histologie.tex").read_text(encoding="utf-8")
    random_row = next(line for line in text.splitlines() if line.startswith("CT, inițializare aleatoare"))
    reference_row = next(line for line in text.splitlines() if line.startswith("CT, MedicalNet"))
    cells = random_row.rstrip(" \\").split(" & ")
    assert cells[2] == "0,62 (0,52--0,72)" and cells[3] != "--" and cells[4] != "--"  # change in AUC and p-value were computed
    assert reference_row.split(" & ")[3] == "--"  # the reference is not compared with itself
