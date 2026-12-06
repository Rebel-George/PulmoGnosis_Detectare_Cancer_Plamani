"""Exporting trained models for the app, and the pre-demo report of what the app will use."""

import importlib.util
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from pulmognosis.classification.data import ClinicalScaler
from pulmognosis.classification.multitask import PulmoNet
from pulmognosis.classification.trainer import TrainConfig, save_checkpoint
from pulmognosis.inference_trained import describe_models
from pulmognosis.segmentation.trainer import SegConfig, save_unet
from pulmognosis.segmentation.unet import build_unet

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("export_for_app", ROOT / "scripts" / "export_for_app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _classifier(path, auc=0.8, lower=0.7, with_cv=True):
    cfg = TrainConfig(pretrained="none", tasks=("histology", "egfr"), epochs=2, warmup_epochs=0)
    rows = pd.DataFrame({"histology": [0.0, 1.0], "egfr": [0.0, 1.0], "source": ["NSCLC-R"] * 2})
    cv = {"histology": {"auc": auc, "auc_ci95": [lower, 0.9]}, "egfr": {"auc": 0.6, "auc_ci95": [0.45, 0.75]}} if with_cv else {}
    return save_checkpoint(path, PulmoNet(1, "none", tasks=("histology", "egfr")), ClinicalScaler(60.0, 8.0), cfg, {}, cv, rows)


def _unet(path, with_cv=True):
    return save_unet(path, build_unet((8, 16, 32)), SegConfig(patch=(32, 32, 32), channels=(8, 16, 32)),
                     {"cv": {"dice_mean": 0.6, "detection_sensitivity": 0.8, "patients": 138}} if with_cv else {})


@pytest.fixture
def repo(tmp_path):
    """A fake repository root that has the real clinical model, so the report can compare against model A."""
    (tmp_path / "models").mkdir()
    shutil.copyfile(ROOT / "models" / "clinical_lr.json", tmp_path / "models" / "clinical_lr.json")
    return tmp_path


def test_report_says_which_outputs_use_the_image_model_and_why_not(repo):
    _classifier(repo / "checkpoints" / "pulmonet.pt")
    _unet(repo / "checkpoints" / "unet.pt")
    text = "\n".join(describe_models(repo))
    assert "histology: USED" in text and "0.80" in text
    assert "egfr: NOT used" in text and "lower CI end <= 0.5" in text  # the EGFR interval includes chance
    assert "3D U-Net" in text and "Dice 0.60" in text


def test_report_without_checkpoints_names_the_fallbacks(repo):
    text = "\n".join(describe_models(repo))
    assert "clinical model A" in text and "PET hotspot / manual" in text and "placeholder" in text
    assert describe_models(repo.parent / "empty")[0].startswith("models/clinical_lr.json is missing")


def test_export_copies_checks_reports_and_zips(repo, tmp_path_factory):
    work = tmp_path_factory.mktemp("runs")
    clf, unet = _classifier(work / "final_model.pt"), _unet(work / "unet.pt")
    out, archive = repo / "checkpoints", work / "modele.zip"
    assert _script().main(["--classifier", str(clf), "--unet", str(unet), "--out", str(out), "--zip", str(archive)]) == 0
    assert (out / "pulmonet.pt").exists() and (out / "unet.pt").exists()
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist()) == ["MODELE.txt", "checkpoints/pulmonet.pt", "checkpoints/unet.pt"]
        assert "histology: USED" in z.read("MODELE.txt").decode()


def test_export_warns_about_a_checkpoint_without_cv_and_refuses_a_file_that_is_not_one(repo, tmp_path_factory, capsys):
    work = tmp_path_factory.mktemp("runs")
    no_cv = _classifier(work / "m.pt", with_cv=False)
    _script().main(["--classifier", str(no_cv), "--out", str(repo / "checkpoints")])
    assert "no cross-validation AUC inside" in capsys.readouterr().out

    junk = work / "junk.pt"
    junk.write_bytes(b"not a checkpoint")
    with pytest.raises(SystemExit, match="cannot be used by the app"):
        _script().main(["--unet", str(junk), "--out", str(repo / "checkpoints")])
    with pytest.raises(SystemExit, match="does not exist"):
        _script().main(["--unet", str(work / "missing.pt"), "--out", str(repo / "checkpoints")])
