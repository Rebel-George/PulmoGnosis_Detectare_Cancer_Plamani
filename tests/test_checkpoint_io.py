"""Checkpoints: plain data in, safe reading out."""

import pathlib

import numpy as np
import pandas as pd
import pytest
import torch

from pulmognosis.checkpoint_io import load_checkpoint_file, plain
from pulmognosis.classification.data import ClinicalScaler
from pulmognosis.classification.multitask import PulmoNet
from pulmognosis.classification.trainer import TrainConfig, load_checkpoint, save_checkpoint
from pulmognosis.segmentation.trainer import SegConfig, load_unet, save_unet
from pulmognosis.segmentation.unet import build_unet


class _Payload:
    """Unpickling this writes a marker file: it stands for code hidden in a tampered checkpoint."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (pathlib.Path.write_text, (self.marker, "executed"))


def test_plain_turns_numpy_values_into_python_ones():
    value = plain({"auc": np.float64(0.7), "n": np.int64(5), "ci": np.array([0.6, 0.8]), "folds": {1: np.float32(0.5)}, "tasks": ("a", "b")})
    assert value == {"auc": 0.7, "n": 5, "ci": [0.6, 0.8], "folds": {"1": 0.5}, "tasks": ["a", "b"]}
    assert type(value["auc"]) is float and type(value["n"]) is int


def test_a_checkpoint_with_numpy_metadata_round_trips_through_the_safe_reader(tmp_path):
    cfg = TrainConfig(pretrained="none", tasks=("histology",), epochs=2, warmup_epochs=0)
    cv = {"histology": {"auc": np.float64(0.71), "auc_ci95": [np.float64(0.6), np.float64(0.8)], "patients": np.int64(100),
                        "auc_per_seed": {42: np.float64(0.7)}, "per_fold_counts": [{"fold": 0, "patients": 20}]}}
    rows = pd.DataFrame({"histology": [0.0, 1.0, 1.0], "source": ["NSCLC-R"] * 3})
    path = save_checkpoint(tmp_path / "m.pt", PulmoNet(1, "none", tasks=("histology",)), ClinicalScaler(60.0, 8.0), cfg, {}, cv, rows)
    model, blob = load_checkpoint(path)
    assert blob["cv"]["histology"]["auc"] == pytest.approx(0.71) and blob["patients"]["histology"] == {"patients": 3, "positives": 2}
    assert isinstance(model, PulmoNet) and not model.training


def test_segmentation_checkpoint_round_trip_with_numpy_summary(tmp_path):
    path = save_unet(tmp_path / "u.pt", build_unet((8, 16, 32)), SegConfig(patch=(32, 32, 32), channels=(8, 16, 32)),
                     {"cv": {"dice_mean": np.float64(0.6), "patients": np.int64(138), "folds": [0, 1]}, "pretrained_on": None})
    _, blob = load_unet(path)
    assert blob["cv"]["dice_mean"] == pytest.approx(0.6) and blob["pretrained_on"] is None and blob["config"]["patch"] == [32, 32, 32]


@pytest.mark.parametrize("loader", [load_checkpoint, load_unet])
def test_a_tampered_checkpoint_is_refused_and_its_code_never_runs(tmp_path, loader):
    marker = tmp_path / "marker.txt"
    evil = tmp_path / "evil.pt"
    torch.save({"state_dict": {}, "config": {"channels": [8, 16, 32]}, "architecture": {}, "boom": _Payload(marker)}, evil)
    with pytest.raises(ValueError, match="not a checkpoint written by this project"):
        loader(evil)
    assert not marker.exists()
    with pytest.raises(ValueError):
        load_checkpoint_file(evil)
    assert not marker.exists()
