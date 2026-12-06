"""Evaluating with displaced cubes: how the classifier copes when the U-Net, not the radiologist, picks the centre."""

import numpy as np
import pandas as pd
import pytest
import torch

from pulmognosis.classification.augment import shift_cubes
from pulmognosis.classification.trainer import (TrainConfig, cross_validate, displaced_evaluation, predict_logits,
                                                summarise)

CPU = torch.device("cpu")


def _generator(seed=0):
    return torch.Generator().manual_seed(seed)


def _blob(size=33, c=16, radius=2):
    """One cube with a small bright ball at the centre (odd size so the centre is a voxel)."""
    zz, yy, xx = torch.meshgrid(*[torch.arange(size)] * 3, indexing="ij")
    ball = (((zz - c) ** 2 + (yy - c) ** 2 + (xx - c) ** 2) <= radius**2).float()
    return ball[None, None]


def _centroid(x):
    idx = torch.nonzero(x[0, 0] > 0.5 * x.max()).float()
    return idx.mean(0)  # (z, y, x)


def test_zero_shift_is_the_identity_and_nothing_is_changed_in_place():
    x = torch.rand(2, 2, 12, 12, 12)
    before = x.clone()
    assert shift_cubes(x, 0.0, 0.75, _generator()) is x
    assert torch.equal(x, before)
    shift_cubes(x, 3.0, 0.75, _generator())
    assert torch.equal(x, before)


@pytest.mark.parametrize("shift_mm,spacing", [(3.0, 0.75), (6.0, 0.75), (7.5, 1.5)])
def test_the_content_moves_by_exactly_the_requested_distance(shift_mm, spacing):
    x = _blob().repeat(6, 1, 1, 1, 1)
    out = shift_cubes(x, shift_mm, spacing, _generator(1))
    for i in range(len(x)):
        moved = (_centroid(out[i:i + 1]) - _centroid(x[i:i + 1])).norm() * spacing  # voxels -> mm
        assert float(moved) == pytest.approx(shift_mm, abs=0.35 * spacing)  # sub-voxel interpolation error only


def test_directions_are_random_cover_all_axes_and_are_reproducible():
    x = _blob().repeat(40, 1, 1, 1, 1)
    out = shift_cubes(x, 4.5, 0.75, _generator(7))
    moves = torch.stack([_centroid(out[i:i + 1]) - _centroid(x[i:i + 1]) for i in range(len(x))])
    assert (moves.abs().max(0).values > 3).all()  # every axis is used
    assert 8 < int((moves[:, 2] > 0).sum()) < 32  # and both senses
    assert torch.equal(shift_cubes(x, 4.5, 0.75, _generator(7)), out)
    assert not torch.equal(shift_cubes(x, 4.5, 0.75, _generator(8)), out)


def test_what_enters_is_air_and_all_channels_move_together():
    ball = _blob(radius=4)
    x = torch.cat([ball, ball + 0.0], 1)  # two channels with the same structure (CT and PET share their geometry)
    out = shift_cubes(x.repeat(4, 1, 1, 1, 1), 6.0, 0.75, _generator(2))
    for i in range(4):
        assert torch.allclose(out[i, 0], out[i, 1])  # the same translation for every channel
        assert float(out[i, 0].max()) > 0.9  # the ball is still in view
    tissue = torch.cat([torch.ones(1, 1, 33, 33, 33)] * 2, 1)  # nonzero everywhere
    moved = shift_cubes(tissue.repeat(4, 1, 1, 1, 1), 12.0, 0.75, _generator(3))  # 16 voxels
    assert (moved == 0).any() and moved.min() == 0  # the vacated side is zero-padded (air / no uptake), as in training
    assert (moved > 0.99).any()  # and the rest of the cube is untouched


def _planted_study(n=36, size=24, seed=0):
    """Cubes whose class is carried only by a bright block at the centre (no global brightness cue, which would survive a
    displacement and defeat the purpose); the rest is noise."""
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 4 == 0).astype(float)
    X = rng.normal(0.3, 0.05, (n, 1, size, size, size)).astype(np.float32)
    c = size // 2
    X[y == 1, 0, c - 4:c + 4, c - 4:c + 4, c - 4:c + 4] += 1.5
    table = pd.DataFrame({
        "patient_id": [f"P{i:02d}" for i in range(n)], "source": "NSCLC-R", "histology": y, "egfr": np.nan, "kras": np.nan,
        "age": rng.normal(65, 8, n), "sex": rng.choice(["M", "F"], n), "smoking_ever": rng.integers(0, 2, n).astype(float),
        "has_pet": False, "fold": np.arange(n) % 3})
    return table, torch.tensor(X)


def test_displaced_evaluation_fills_same_format_tables_for_the_same_patients_and_hurts_when_far():
    table, X = _planted_study()
    cfg = TrainConfig(pretrained="none", epochs=10, warmup_epochs=1, batch_size=6, augment="flip", pet_dropout=0.0)
    collected: dict = {}
    cb = displaced_evaluation(cfg, [0.0, 4.0, 60.0], CPU, 0.75, collected)
    oof, _ = cross_validate(cfg, table, X, seeds=[0], device=CPU, log=lambda *_: None, after_fold=cb)

    assert sorted(collected) == [0.0, 4.0, 60.0]
    for shift, parts in collected.items():
        shifted = pd.concat(parts, ignore_index=True)
        assert list(shifted.columns) == list(oof.columns)
        assert sorted(shifted["patient_id"]) == sorted(oof["patient_id"])  # every patient once, with the same label
        assert (shifted.sort_values("patient_id")["y"].to_numpy() == oof.sort_values("patient_id")["y"].to_numpy()).all()
    base = pd.concat(collected[0.0], ignore_index=True).sort_values("patient_id")
    assert np.allclose(base["logit"].to_numpy(), oof.sort_values("patient_id")["logit"].to_numpy(), atol=1e-4)  # shift 0 = the normal prediction

    auc = {s: summarise(pd.concat(p, ignore_index=True), n_boot=50)["histology"]["auc"] for s, p in collected.items()}
    assert auc[0.0] > 0.8  # the signal is learnable
    assert auc[60.0] < auc[0.0] - 0.15  # 60 mm (80 voxels) moves the signal completely out of the cube: AUC falls towards chance


def test_cross_validate_without_a_callback_is_unchanged():
    table, X = _planted_study(n=12)
    cfg = TrainConfig(pretrained="none", epochs=2, warmup_epochs=0, batch_size=6, augment="none", pet_dropout=0.0)
    oof, _ = cross_validate(cfg, table, X, seeds=[0], device=CPU, log=lambda *_: None)
    assert len(oof) == 12 and set(oof["task"]) == {"histology"}
