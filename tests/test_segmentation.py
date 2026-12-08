"""U-Net localiser: volumes, patch sampling, tumour location, metrics, and a tiny training run (CPU, no downloads)."""

import json

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import torch

from pulmognosis.data.dicom import load_series, pick_series, scan_folder
from pulmognosis.data.lidc import NODULE_NUMBER, consensus_mask, nodule_groups
from pulmognosis.data.seg import find_seg_files, rasterise_seg
from pulmognosis.data.synthetic import TEST, TUMOUR_CENTER_MM, write_demo_case
from pulmognosis.segmentation.trainer import (SegConfig, evaluate_unet, load_unet, save_unet, summarise_segmentation, train_unet)
from pulmognosis.segmentation.unet import (Volume, augment_patch, build_unet, centre_error_mm, dice, locate_tumour, lung_region,
                                           predict_probability, resample_volume, sample_patch, to_network_input)

CPU = torch.device("cpu")
SMALL = (32, 32, 32)
TINY = (8, 16, 32)  # two downsamplings: patches must be divisible by 4
BIG = (64, 112, 112)  # several times the patch edge, so most random patches contain no tumour


def _volume(seed=0, size=(48, 56, 56), radius=6, centre=None) -> Volume:
    """Noisy 'lung' (-800 HU) with a soft-tissue sphere (+40 HU) and its mask."""
    rng = np.random.default_rng(seed)
    ct = rng.normal(-800, 30, size)
    zz, yy, xx = np.indices(size)
    c = np.array(centre if centre is not None else [rng.integers(14, size[0] - 14), rng.integers(14, size[1] - 14), rng.integers(14, size[2] - 14)])
    mask = ((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) <= radius**2
    ct[mask] = rng.normal(40, 30, mask.sum())
    return Volume(ct.astype(np.int16), mask, np.array([-100.0, -80.0, -60.0]), 1.5)


def test_volume_round_trip_and_index_to_mm(tmp_path):
    v = _volume()
    v.save(tmp_path / "v.npz")
    loaded = Volume.load(tmp_path / "v.npz")
    assert np.array_equal(loaded.ct, v.ct) and np.array_equal(loaded.mask, v.mask) and loaded.spacing == 1.5
    assert np.allclose(loaded.index_to_mm((2, 4, 6)), [-100 + 6 * 1.5, -80 + 4 * 1.5, -60 + 2 * 1.5])  # (z, y, x) -> (x, y, z) mm
    Volume(v.ct, None, v.origin, 1.5).save(tmp_path / "no_mask.npz")
    assert Volume.load(tmp_path / "no_mask.npz").mask is None


def test_resampling_keeps_the_physical_position_of_the_tumour(tmp_path):
    root = write_demo_case(tmp_path, TEST)
    ct = load_series(pick_series(scan_folder(root), "CT"))
    mask = rasterise_seg(find_seg_files(root)[0], ct)
    volume = resample_volume(ct, mask, 1.5)
    assert volume.ct.dtype == np.int16 and volume.mask.dtype == bool
    zyx = np.argwhere(volume.mask).mean(axis=0)
    assert np.allclose(volume.index_to_mm(zyx), TUMOUR_CENTER_MM, atol=1.5)  # the phantom tumour's true centre
    expected_ml = 4 / 3 * np.pi * 14.0**3 / 1000
    assert abs(volume.mask.sum() * 1.5**3 / 1000 - expected_ml) / expected_ml < 0.25


def test_oblique_grids_are_refused():
    image = sitk.Image(8, 8, 8, sitk.sitkInt16)
    image.SetDirection((0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="oblique"):
        resample_volume(image, None)


def test_patches_are_the_requested_size_and_mostly_contain_tumour_when_asked():
    v, rng = _volume(size=BIG), np.random.default_rng(0)  # much larger than the patch, as real CTs are
    with_tumour = [sample_patch(v, rng, SMALL, positive_fraction=1.0)[1].sum() > 0 for _ in range(30)]
    assert all(with_tumour)
    ct, mask = sample_patch(v, rng, SMALL, positive_fraction=0.0)
    assert ct.shape == mask.shape == SMALL and ct.dtype == np.float32 and 0.0 <= ct.min() and ct.max() <= 1.0
    background = np.mean([sample_patch(v, rng, SMALL, positive_fraction=0.0)[1].sum() > 0 for _ in range(60)])
    assert background < 0.9  # uniform patches are mostly background


def test_a_volume_smaller_than_the_patch_is_padded():
    v = _volume(size=(20, 20, 20), radius=3, centre=(10, 10, 10))
    ct, mask = sample_patch(v, np.random.default_rng(0), SMALL)
    assert ct.shape == mask.shape == SMALL


def test_augmentation_keeps_ct_and_mask_aligned():
    rng = np.random.default_rng(1)
    ct = np.zeros(SMALL, np.float32)
    ct[10:14, 10:14, 4:8] = 1.0
    mask = ct.copy()
    for _ in range(12):
        a_ct, a_mask = augment_patch(ct, mask, rng)
        assert np.array_equal(np.argwhere(a_mask > 0).mean(axis=0).round(1), np.argwhere(a_ct > 0.5).mean(axis=0).round(1))


def test_locate_tumour_picks_the_heaviest_component_and_reports_a_guess_when_nothing_is_confident():
    p = np.zeros((20, 20, 20))
    p[2:4, 2:4, 2:4] = 0.9  # small blob
    p[10:16, 10:16, 10:16] = 0.8  # larger blob: more total probability
    origin, spacing = np.array([100.0, 200.0, 300.0]), 2.0
    d = locate_tumour(p, origin, spacing)
    assert d.n_components == 2 and np.allclose(d.center_mm, origin + np.array([12.5, 12.5, 12.5]) * spacing)
    assert d.volume_ml == pytest.approx(6**3 * 8 / 1000)

    weak = np.zeros((10, 10, 10))
    weak[3, 4, 5] = 0.2
    guess = locate_tumour(weak, origin, spacing)
    assert guess.n_components == 0 and guess.peak_probability == 0.2  # below threshold: flagged by the low peak
    assert np.allclose(guess.center_mm, origin + np.array([5, 4, 3]) * spacing)


def test_dice_and_centre_error():
    a = np.zeros((10, 10, 40), bool)  # wide enough that shifting along x never wraps around
    a[2:6, 2:6, 2:6] = True
    assert dice(a, a) == 1.0 and dice(np.zeros_like(a), a) == 0.0 and dice(np.zeros_like(a), np.zeros_like(a)) == 1.0
    assert dice(a, np.roll(a, 2, axis=0)) == pytest.approx(0.5)

    origin, spacing = np.zeros(3), 1.0
    detect = lambda shift: locate_tumour(np.where(np.roll(a, shift, axis=2), 0.9, 0.0), origin, spacing)
    error, hit = centre_error_mm(detect(0), a, origin, spacing)
    assert error == pytest.approx(0.0) and hit
    error, hit = centre_error_mm(detect(8), a, origin, spacing)  # 8 mm off a 4 mm tumour: inside the 10 mm minimum radius
    assert error == pytest.approx(8.0) and hit
    error, hit = centre_error_mm(detect(14), a, origin, spacing)
    assert error == pytest.approx(14.0) and not hit


def test_tiny_unet_learns_to_find_a_planted_tumour_on_held_out_volumes():
    cfg = SegConfig(iterations=250, batch_size=2, lr=2e-3, patch=SMALL, channels=TINY, seed=0)
    train = [_volume(seed=i, size=BIG) for i in range(6)]
    model, history = train_unet(train, cfg, CPU, log=lambda *_: None, log_every=50)
    assert history[-1]["loss"] < history[0]["loss"]

    held_out = {f"V{i}": _volume(seed=100 + i, size=BIG) for i in range(3)}
    results = evaluate_unet(model, held_out, CPU, patch=SMALL, log=lambda *_: None)
    summary = summarise_segmentation(results)
    assert summary["detection_sensitivity"] >= 2 / 3 and summary["dice_mean"] > 0.3, results.to_string()
    assert set(results.columns) >= {"dice", "centre_error_mm", "hit", "peak_probability", "true_volume_ml"}


def test_checkpoint_round_trip(tmp_path):
    cfg = SegConfig(iterations=2, patch=SMALL, channels=TINY)
    model = build_unet(TINY)
    path = save_unet(tmp_path / "unet.pt", model, cfg, {"cv": {"dice_mean": 0.5}})
    loaded, blob = load_unet(path)
    v = _volume()
    a = predict_probability(model, v.ct, CPU, patch=SMALL)
    b = predict_probability(loaded, v.ct, CPU, patch=SMALL)
    assert np.allclose(a, b, atol=1e-5) and a.shape == v.ct.shape and blob["cv"]["dice_mean"] == 0.5
    assert blob["config"]["channels"] == list(TINY) and blob["spacing"] == 1.5


def test_summary_counts_hits_and_ignores_infinite_errors():
    r = pd.DataFrame({"dice": [0.8, 0.4, 0.0], "centre_error_mm": [3.0, 9.0, np.inf], "hit": [True, True, False],
                      "confident": [True, True, False]})
    s = summarise_segmentation(r)
    assert s["patients"] == 3 and s["detection_sensitivity"] == pytest.approx(2 / 3) and s["centre_error_mm_median"] == 6.0


# ------------------------------------------------------------------------------------------ LIDC

def test_nodule_number_is_read_from_the_series_description():
    assert int(NODULE_NUMBER.search("Segmentation of Nodule 12 - Annotation 98347").group(1)) == 12
    assert NODULE_NUMBER.search("Heart") is None


def test_lidc_groups_by_nodule_and_consensus_takes_the_majority(tmp_path):
    """Three readers outline nodule 1 (two agree on a core, one adds a halo); consensus keeps what >= half marked."""
    root = write_demo_case(tmp_path, TEST)
    ct = load_series(pick_series(scan_folder(root), "CT"))
    seg = find_seg_files(root)[0]
    index = pd.DataFrame({"patient_id": ["P"] * 4, "modality": ["SEG"] * 4,
                          "description": ["Segmentation of Nodule 1 - Annotation 1", "Segmentation of Nodule 1 - Annotation 2",
                                          "Segmentation of Nodule 2 - Annotation 3", "AIMI something"],
                          "path": [str(seg)] * 4})
    groups = nodule_groups(index, "P")
    assert sorted(groups) == [1, 2] and len(groups[1]) == 2 and len(groups[2]) == 1  # no number -> ignored

    mask, counts = consensus_mask({1: [seg, seg, seg]}, ct)  # three identical readers: consensus == each outline
    assert counts == {"nodules": 1, "annotations_skipped": 0}
    assert np.array_equal(mask, rasterise_seg(seg, ct))

    half, _ = consensus_mask({1: [seg, seg]}, ct, agreement=0.5)  # two readers, 50%: either reader suffices
    assert np.array_equal(half, rasterise_seg(seg, ct))
    full, _ = consensus_mask({1: [seg, seg]}, ct, agreement=1.0)
    assert np.array_equal(full, rasterise_seg(seg, ct))

    other_ct = sitk.Image(ct.GetSize(), sitk.sitkFloat32)  # a different grid: the annotation is skipped, not misplaced
    other_ct.SetSpacing((ct.GetSpacing()[0] * 2, ct.GetSpacing()[1] * 2, ct.GetSpacing()[2]))
    empty, skip_counts = consensus_mask({1: [seg]}, other_ct)
    assert not empty.any() and skip_counts == {"nodules": 0, "annotations_skipped": 1}


# ------------------------------------------------------------------------------------------ the training script

def _load_script(name):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_unet_script_runs_cv_pretraining_and_saves_a_checkpoint_the_app_can_load(tmp_path):
    script = _load_script("train_unet")
    nsclc, lidc = tmp_path / "nsclc", tmp_path / "lidc"
    nsclc.mkdir()
    lidc.mkdir()
    ids = [f"R01-{i:03d}" for i in range(6)]
    for i, patient in enumerate(ids):
        _volume(seed=i).save(nsclc / f"{patient}.npz")
    for i in range(3):
        _volume(seed=50 + i).save(lidc / f"LIDC-IDRI-{i:04d}.npz")
    Volume(_volume(seed=9).ct, None, np.zeros(3), 1.5).save(nsclc / "R01-999.npz")  # no mask: must be skipped, not crash
    splits = tmp_path / "splits.csv"
    pd.DataFrame({"patient_id": ids, "fold": [0, 1, 2, 0, 1, 2]}).to_csv(splits, index=False)

    out = tmp_path / "run"
    script.main(["--nsclc-volumes", str(nsclc), "--lidc-volumes", str(lidc), "--splits", str(splits), "--out", str(out),
                 "--iterations", "30", "--pretrain-iterations", "20", "--batch-size", "2", "--patch", "32",
                 "--channels", "8,16,32", "--lr", "2e-3", "--amp", "off", "--final"])

    assert (out / "unet_lidc.pt").exists() and (out / "unet.pt").exists() and (out / "config.json").exists()
    results = pd.read_csv(out / "segmentation.csv")
    assert sorted(results["patient_id"]) == sorted(ids)  # every patient evaluated exactly once, by a model that never saw it
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["patients"] == 6 and metrics["folds"] == [0, 1, 2]
    model, blob = load_unet(out / "unet.pt")
    assert blob["cv"]["patients"] == 6 and blob["pretrained_on"] == "LIDC-IDRI" and "R01-999" not in blob["training_patients"]
    assert tuple(blob["config"]["patch"]) == (32, 32, 32)  # evaluation and the app must use the training window


def test_train_unet_script_refuses_patients_without_a_fold(tmp_path):
    script = _load_script("train_unet")
    nsclc = tmp_path / "nsclc"
    nsclc.mkdir()
    for i in range(2):
        _volume(seed=i).save(nsclc / f"R01-{i:03d}.npz")
    splits = tmp_path / "splits.csv"
    pd.DataFrame({"patient_id": ["R01-000"], "fold": [0]}).to_csv(splits, index=False)
    with pytest.raises(SystemExit, match="no fold"):
        script.main(["--nsclc-volumes", str(nsclc), "--splits", str(splits), "--out", str(tmp_path / "run"),
                     "--iterations", "2", "--patch", "32", "--channels", "8,16,32", "--amp", "off"])


def test_unet_can_become_confident_on_a_small_tumour():
    """The output must not pass through a normalisation layer: with one output channel, MONAI's UNet
    (num_res_units > 0) normalises the logits themselves, which capped the tumour probability below 0.5."""
    torch.manual_seed(0)
    model = build_unet(TINY)
    x = torch.rand(1, 1, *SMALL)
    y = torch.zeros(1, 1, *SMALL)
    y[..., 14:18, 14:18, 14:18] = 1.0  # 64 of 32768 voxels, the share of a small tumour in a patch
    x = x * 0.2 + y * 0.6
    optimiser = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(150):
        optimiser.zero_grad()
        loss_fn(model(x), y).backward()
        optimiser.step()
    with torch.no_grad():
        p = torch.sigmoid(model.eval()(x))
    assert p[y > 0].min() > 0.5 and p[y == 0].max() < 0.5


def _chest(spacing=3.0):
    """Air outside a soft-tissue body, two lungs (-850 HU), a tumour in the right lung, a bowel gas pocket."""
    shape = (40, 96, 96)
    zz, yy, xx = np.indices(shape)
    ct = np.full(shape, -1000.0)
    ct[((yy - 48) / 40) ** 2 + ((xx - 48) / 44) ** 2 <= 1] = 30.0  # body, the full height of the scan
    for cx in (28, 68):
        ct[((zz - 20) / 14) ** 2 + ((yy - 46) / 22) ** 2 + ((xx - cx) / 13) ** 2 <= 1] = -850.0
    tumour = (zz - 20) ** 2 + (yy - 46) ** 2 + (xx - 24) ** 2 <= 4**2
    ct[tumour] = 40.0
    ct[(zz - 20) ** 2 + (yy - 80) ** 2 + (xx - 48) ** 2 <= 3**2] = -900.0  # gas below the lungs: too small to be a lung
    return ct, tumour, spacing


def test_lung_region_holds_the_lungs_and_their_tumour_but_not_the_air_outside_or_gas():
    ct, tumour, spacing = _chest()
    region = lung_region(ct, spacing)
    assert region is not None
    assert region[tumour].all()  # holes filled: the tumour inside the lung is part of the region
    assert not region[0:40, 0:4, :].any()  # air outside the body
    assert not region[20, 80, 48]  # the gas pocket is more than the margin away from both lungs
    assert lung_region(np.full((20, 30, 30), -800.0), spacing) is None  # air everywhere: no lung, no filtering


def test_lung_filter_skips_a_stronger_false_alarm_outside_the_lungs_and_specks():
    ct, tumour, spacing = _chest()
    origin = np.zeros(3)
    probability = np.zeros(ct.shape, np.float32)
    probability[tumour] = 0.8
    probability[16:26, 84:92, 40:56] = 0.95  # larger, more confident blob in the abdominal wall, outside the lungs
    probability[20, 46, 70] = 0.99  # a one-voxel speck inside the left lung
    plain = locate_tumour(probability, origin, spacing)
    filtered = locate_tumour(probability, origin, spacing, region=lung_region(ct, spacing), min_ml=0.2)
    true_centre = np.array([24, 46, 20], float) * spacing  # (x, y, z) mm
    assert np.linalg.norm(plain.center_mm - true_centre) > 50  # without the filter the false alarm wins
    assert np.linalg.norm(filtered.center_mm - true_centre) < spacing and filtered.n_components == 1
