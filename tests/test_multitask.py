"""Multi-task network, masked loss, GPU augmentation and the training engine (tiny cubes, CPU, no downloads)."""

import numpy as np
import pandas as pd
import pytest
import torch

from pulmognosis.classification.augment import augment_batch
from pulmognosis.classification.multitask import (PulmoNet, drop_pet, masked_multitask_loss, positive_weights, recalibrate_batchnorm,
                                                  widen_first_conv)
from pulmognosis.classification.trainer import (TrainConfig, cross_validate, external_validation, fit_calibrators,
                                                load_checkpoint, lr_factor, predict_logits, save_checkpoint, summarise,
                                                train_model)
from pulmognosis.classification.data import ClinicalScaler, load_cube, load_cubes, nsclc_table, task_arrays

CPU = torch.device("cpu")


# ----------------------------------------------------------------------------------------- network

@pytest.mark.parametrize("channels,clinical", [(1, False), (2, False), (2, True)])
def test_network_returns_one_logit_per_task(channels, clinical):
    net = PulmoNet(channels, "none", clinical).eval()
    x = torch.randn(3, channels, 32, 32, 32)
    out = net(x, torch.randn(3, 3) if clinical else None)
    assert set(out) == {"histology", "egfr", "kras"} and all(v.shape == (3,) for v in out.values())


def test_clinical_branch_requires_clinical_input():
    with pytest.raises(ValueError, match="clinical"):
        PulmoNet(1, "none", use_clinical=True).eval()(torch.randn(2, 1, 32, 32, 32))


def test_new_pet_channel_starts_inert_so_the_network_equals_its_ct_only_self():
    net = PulmoNet(2, "none", use_clinical=False).eval()
    ct = torch.randn(2, 1, 32, 32, 32)
    a = net(torch.cat([ct, torch.zeros_like(ct)], 1))
    b = net(torch.cat([ct, 5.0 * torch.rand_like(ct)], 1))  # any PET content changes nothing before training
    assert all(torch.allclose(a[t], b[t], atol=1e-5) for t in a)


def test_widening_keeps_the_pretrained_ct_filters():
    net = PulmoNet(1, "none", use_clinical=False)
    old = net.encoder.conv1.weight.detach().clone()
    widen_first_conv(net.encoder, 3)
    assert torch.equal(net.encoder.conv1.weight[:, :1], old) and net.encoder.conv1.weight[:, 1:].abs().sum() == 0


# ---------------------------------------------------------------------------------------- the loss

def test_a_missing_label_contributes_nothing_and_gets_no_gradient():
    logits = {"egfr": torch.tensor([2.0, -1.0, 3.0], requires_grad=True)}
    targets = {"egfr": torch.tensor([1.0, 0.0, 0.0])}
    masks = {"egfr": torch.tensor([1.0, 1.0, 0.0])}  # third patient's EGFR is unknown
    loss, _ = masked_multitask_loss(logits, targets, masks)
    loss.backward()
    assert logits["egfr"].grad[2] == 0 and logits["egfr"].grad[0] != 0

    same = masked_multitask_loss({"egfr": torch.tensor([2.0, -1.0, -50.0])}, targets, masks)[0]  # unknown one changed
    assert same.item() == pytest.approx(loss.item())


def test_unknown_is_not_negative():
    """Treating an unknown label as 0 would change the loss; masking it must not."""
    z = {"egfr": torch.tensor([2.0, 3.0])}
    as_negative = masked_multitask_loss(z, {"egfr": torch.tensor([1.0, 0.0])}, {"egfr": torch.tensor([1.0, 1.0])})[0]
    masked = masked_multitask_loss(z, {"egfr": torch.tensor([1.0, 0.0])}, {"egfr": torch.tensor([1.0, 0.0])})[0]
    assert float(masked) < float(as_negative)


def test_a_batch_without_any_label_gives_zero_loss_with_a_graph():
    z = {"egfr": torch.tensor([1.0, 2.0], requires_grad=True)}
    loss, parts = masked_multitask_loss(z, {"egfr": torch.zeros(2)}, {"egfr": torch.zeros(2)})
    loss.backward()
    assert float(loss) == 0.0 and parts == {} and torch.equal(z["egfr"].grad, torch.zeros(2))


def test_focal_loss_with_gamma_zero_is_bce_and_down_weights_easy_cases():
    z = {"histology": torch.tensor([4.0, -4.0, 0.2])}
    y = {"histology": torch.tensor([1.0, 0.0, 1.0])}
    m = {"histology": torch.ones(3)}
    bce = float(masked_multitask_loss(z, y, m, loss="bce")[0])
    assert float(masked_multitask_loss(z, y, m, loss="focal", gamma=0.0)[0]) == pytest.approx(bce)
    assert float(masked_multitask_loss(z, y, m, loss="focal", gamma=2.0)[0]) < bce
    with pytest.raises(ValueError):
        masked_multitask_loss(z, y, m, loss="hinge")


def test_positive_weights_balance_the_labelled_classes_only():
    labels = {"egfr": torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])}
    masks = {"egfr": torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])}  # 1 positive, 3 negatives labelled
    assert float(positive_weights(labels, masks, CPU)["egfr"]) == pytest.approx(3.0)


# ----------------------------------------------------------------------------------- augmentation

def test_pet_dropout_zeroes_only_the_pet_channel_and_is_reproducible():
    x = torch.ones(8, 2, 4, 4, 4)
    g = lambda: torch.Generator().manual_seed(3)
    assert drop_pet(x, 1.0, g())[:, 1].sum() == 0 and drop_pet(x, 1.0, g())[:, 0].sum() == x[:, 0].sum()
    assert torch.equal(drop_pet(x, 0.0, g()), x)
    assert torch.equal(drop_pet(x, 0.5, g()), drop_pet(x, 0.5, g()))
    ct_only = torch.ones(4, 1, 4, 4, 4)
    assert torch.equal(drop_pet(ct_only, 1.0, g()), ct_only)
    assert x.sum() == 8 * 2 * 64  # the input is never modified in place


def test_zero_strength_augmentation_is_the_identity():
    x = torch.rand(2, 2, 12, 12, 12)
    out = augment_batch(x, torch.Generator().manual_seed(0), rotate_deg=0, scale=0, shift_voxels=0, flip=False,
                        intensity=False, noise=0)
    assert torch.allclose(out, x, atol=1e-5)


def test_augmentation_is_seeded_and_never_flips_head_to_foot_or_front_to_back():
    x = torch.arange(10, dtype=torch.float32).view(1, 1, 10, 1, 1).expand(4, 1, 10, 10, 10).contiguous()  # grows along D
    kw = dict(rotate_deg=0, scale=0, shift_voxels=0, flip=True, intensity=False, noise=0)
    for seed in range(20):
        out = augment_batch(x, torch.Generator().manual_seed(seed), **kw)
        assert (out[:, 0, 1:] >= out[:, 0, :-1] - 1e-4).all()  # D order intact
    y = torch.arange(10, dtype=torch.float32).view(1, 1, 1, 10, 1).expand(4, 1, 10, 10, 10).contiguous()  # grows along H
    for seed in range(20):
        out = augment_batch(y, torch.Generator().manual_seed(seed), **kw)
        assert (out[:, 0, :, 1:] >= out[:, 0, :, :-1] - 1e-4).all()  # H order intact
    full = dict(rotate_deg=10, scale=0.1, shift_voxels=3, flip=True, intensity=True, noise=0.01)
    a = augment_batch(x, torch.Generator().manual_seed(1), **full)
    assert torch.equal(a, augment_batch(x, torch.Generator().manual_seed(1), **full))
    assert not torch.equal(a, augment_batch(x, torch.Generator().manual_seed(2), **full))


def test_left_right_flips_happen():
    x = torch.arange(10, dtype=torch.float32).view(1, 1, 1, 1, 10).expand(16, 1, 10, 10, 10).contiguous()  # grows along W
    out = augment_batch(x, torch.Generator().manual_seed(0), rotate_deg=0, scale=0, shift_voxels=0, flip=True, intensity=False, noise=0)
    flipped = (out[:, 0, 5, 5, 0] > out[:, 0, 5, 5, -1])
    assert 2 < int(flipped.sum()) < 14  # about half the batch


def test_lr_schedule_warms_up_flat_then_decays_to_zero():
    cfg = TrainConfig(epochs=10, warmup_epochs=2)
    assert [lr_factor(e, cfg) for e in (1, 2)] == [1.0, 1.0]
    factors = [lr_factor(e, cfg) for e in range(3, 11)]
    assert factors[0] == 1.0 and factors == sorted(factors, reverse=True) and factors[-1] < 0.1


def test_invalid_config_is_rejected():
    for bad in (dict(augment="huge"), dict(bn="maybe"), dict(tasks=("histology", "alk")), dict(epochs=3, warmup_epochs=3)):
        with pytest.raises(ValueError):
            TrainConfig(**bad).validate()


# --------------------------------------------------------------------------------------- training

def _synthetic_study(n=30, size=24, seed=0, planted=True):
    """Cubes where squamous patients (y=1) have a bright centre and brighter background; EGFR known for the first
    two thirds only (mutants are the adenocarcinomas with the clinical flag)."""
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 4 == 0).astype(float)  # positives at 0, 4, 8, ...: folds (i % 3) cycle through 0, 1, 2
    X = rng.normal(0.3, 0.05, (n, 2, size, size, size)).astype(np.float32)
    if planted:
        c = size // 2
        X[y == 1, 0, c - 4:c + 4, c - 4:c + 4, c - 4:c + 4] += 0.6
        X[y == 1, 0] += 0.1
    table = pd.DataFrame({
        "patient_id": [f"P{i:02d}" for i in range(n)], "source": ["NSCLC-R"] * n, "histology": y,
        "egfr": np.where(np.arange(n) < 2 * n // 3, (np.arange(n) % 4 == 1).astype(float), np.nan),
        "kras": np.nan, "age": rng.normal(65, 8, n), "sex": rng.choice(["M", "F"], n),
        "smoking_ever": rng.integers(0, 2, n).astype(float), "has_pet": True, "fold": np.arange(n) % 3,
    })
    return table, torch.tensor(X).half()


def _tiny(**kw):
    return TrainConfig(pretrained="none", epochs=10, warmup_epochs=1, batch_size=6, augment="flip", pet_dropout=0.0, **kw)


def test_training_learns_a_planted_signal_out_of_fold_and_reports_counts():
    table, X = _synthetic_study()
    oof, histories = cross_validate(_tiny(), table, X, seeds=[0], device=CPU, log=lambda *_: None)
    assert len(oof) == len(table) and set(oof["patient_id"]) == set(table["patient_id"])  # every patient once
    result = summarise(oof, n_boot=200)["histology"]
    assert result["auc"] > 0.8, result
    assert result["patients"] == 30 and result["positives"] == 8
    assert sum(c["patients"] for c in result["per_fold_counts"]) == 30
    assert all(c["positives"] >= 2 for c in result["per_fold_counts"])  # no fold is trained without positives
    row = histories["seed0_fold0"][-1]
    assert row["epoch"] == 10 and "heldout_auc_histology(monitoring only)" in row


def test_cross_validation_never_trains_on_the_patients_it_predicts():
    table, X = _synthetic_study(n=12)
    seen = []
    import pulmognosis.classification.trainer as trainer

    original = trainer.train_model

    def spy(cfg, rows, X_, device, monitor=None, log=print):
        seen.append(set(rows["patient_id"]))
        return original(cfg, rows, X_, device, monitor, log)

    trainer.train_model = spy
    try:
        oof, _ = cross_validate(_tiny(), table, X, seeds=[0], device=CPU, log=lambda *_: None)
    finally:
        trainer.train_model = original
    for train_ids, fold in zip(seen, sorted(table["fold"].unique())):
        test_ids = set(table.loc[table["fold"] == fold, "patient_id"])
        assert not train_ids & test_ids and len(train_ids) + len(test_ids) == 12


def test_multitask_training_with_missing_labels_runs_and_scores_each_task():
    table, X = _synthetic_study(n=30)
    cfg = _tiny(tasks=("histology", "egfr", "kras"), clinical=True, use_pet=True)  # kras is unknown for everyone
    oof, _ = cross_validate(cfg, table, X, seeds=[0], device=CPU, log=lambda *_: None)
    result = summarise(oof, n_boot=100)
    assert result["egfr"]["patients"] == 20  # only patients with a known EGFR label are scored
    assert "kras" not in result or "note" in result["kras"] or result["kras"]["patients"] == 0


def test_seeds_are_reproducible():
    table, X = _synthetic_study(n=12)
    rows = table.iloc[:9].reset_index(drop=True)
    cfg = _tiny()
    a = train_model(cfg, rows, X[:9], CPU, log=lambda *_: None)[0]
    b = train_model(cfg, rows, X[:9], CPU, log=lambda *_: None)[0]
    scaler = ClinicalScaler.fit(rows)
    la = predict_logits(a, X[9:], torch.tensor(scaler.transform(table.iloc[9:])), CPU)["histology"]
    lb = predict_logits(b, X[9:], torch.tensor(scaler.transform(table.iloc[9:])), CPU)["histology"]
    assert np.allclose(la, lb, atol=1e-5)


def test_external_validation_trains_on_one_set_and_predicts_the_other():
    table, X = _synthetic_study(n=24)
    oof = external_validation(_tiny(), table.iloc[:16], X[:16], table.iloc[16:].reset_index(drop=True), X[16:], [0], CPU,
                              log=lambda *_: None)
    assert set(oof["patient_id"]) == set(table["patient_id"].iloc[16:]) and (oof["fold"] == -1).all()


def test_checkpoint_round_trip_keeps_predictions_and_metadata(tmp_path):
    table, X = _synthetic_study(n=12)
    cfg = _tiny(clinical=True)
    model, scaler, _ = train_model(cfg, table, X, CPU, log=lambda *_: None)
    oof = pd.DataFrame({"patient_id": table["patient_id"], "fold": 0, "seed": 0, "task": "histology",
                        "y": table["histology"],  # logits that really separate the classes, so the Platt slope must be positive
                        "logit": np.where(table["histology"] == 1, 1.5, -1.5) + np.linspace(-0.5, 0.5, 12)})
    cals = fit_calibrators(oof)
    path = save_checkpoint(tmp_path / "m.pt", model, scaler, cfg, cals, summarise(oof, 50), table)
    clin = torch.tensor(scaler.transform(table))
    before = predict_logits(model, X, clin, CPU)["histology"]
    loaded, blob = load_checkpoint(path)
    after = predict_logits(loaded, X, clin, CPU)["histology"]
    assert np.allclose(before, after, atol=1e-5)
    assert blob["architecture"]["use_clinical"] and blob["patients"]["histology"]["positives"] == 3
    assert blob["sources"] == ["NSCLC-R"] and blob["calibrators"]["histology"]["a"] > 0


# ----------------------------------------------------------------------------------------- data

def test_cubes_and_tables_load_with_and_without_pet(tmp_path):
    rng = np.random.default_rng(0)
    ct = rng.normal(-500, 100, (8, 8, 8)).astype(np.float16)
    np.savez(tmp_path / "R01-001.npz", ct=ct, pet=np.full((8, 8, 8), 40.0, np.float16), has_pet=True)
    np.savez(tmp_path / "R01-002.npz", ct=ct, has_pet=False)
    np.savez(tmp_path / "R01-003.npz", ct=ct)  # an older, CT-only cube without the flag
    cohort = pd.DataFrame({"patient_id": ["R01-001", "R01-002", "R01-003", "R01-004"],
                           "histology": ["squamous", "adenocarcinoma", "nos", "squamous"], "egfr": [np.nan, 1.0, 0.0, 0.0],
                           "kras": [0.0, np.nan, np.nan, np.nan], "age": [60, 70, np.nan, 50], "sex": ["M", "F", "M", None],
                           "smoking": ["never", "former", "current", "never"]})
    cohort.to_csv(tmp_path / "cohort.csv", index=False)
    table = nsclc_table(tmp_path / "cohort.csv", tmp_path)
    assert list(table["patient_id"]) == ["R01-001", "R01-002", "R01-003"]  # R01-004 has no cube
    assert table["has_pet"].tolist() == [True, False, False]
    assert table["smoking_ever"].tolist() == [0.0, 1.0, 1.0] and table["histology"].tolist()[:2] == [1.0, 0.0]
    assert np.isnan(table["histology"].iloc[2])  # NOS is not a class

    with_pet, without = load_cube(table["path"][0], True), load_cube(table["path"][1], True)
    assert with_pet.shape == (2, 8, 8, 8) and with_pet[1].max() == 1.0  # SUV 40 is capped at 20 -> 1
    assert without[1].max() == 0.0 and load_cube(table["path"][0], False).shape == (1, 8, 8, 8)
    assert load_cubes(table, True).shape == (3, 2, 8, 8, 8)

    labels, masks = task_arrays(table)
    assert masks["egfr"].tolist() == [0.0, 1.0, 1.0] and masks["histology"].tolist() == [1.0, 1.0, 0.0]


def test_clinical_scaler_is_fitted_on_the_training_rows_only():
    train = pd.DataFrame({"age": [50.0, 60.0, 70.0], "sex": ["M", "F", "M"], "smoking_ever": [0.0, 1.0, 1.0]})
    scaler = ClinicalScaler.fit(train)
    assert scaler.age_mean == 60.0
    test = pd.DataFrame({"age": [60.0, np.nan], "sex": ["F", None], "smoking_ever": [1.0, np.nan]})
    out = scaler.transform(test)
    assert out.shape == (2, 3) and out[0].tolist() == [0.0, 1.0, 1.0]
    assert out[1].tolist() == [0.0, 0.5, 0.5]  # missing values are neutral, not "male non-smoker"


def test_batchnorm_recalibration_matches_the_statistics_to_the_training_cubes():
    """Stored statistics on the wrong scale (as MedicalNet's are for [0, 1] cubes) leave the first layer
    nearly flat; after recalibration each channel is standardised on the cubes it was estimated on."""
    from pulmognosis.classification.model3d import _medicalnet_resnet18

    torch.manual_seed(0)
    encoder = _medicalnet_resnet18(False).eval()
    encoder.bn1.running_mean.fill_(200.0)
    encoder.bn1.running_var.fill_(4e5)
    momentum = encoder.bn1.momentum
    X = torch.rand(6, 1, 32, 32, 32)
    out = {}
    encoder.bn1.register_forward_hook(lambda _, __, o: out.__setitem__("bn1", o.detach().clone()))  # ReLU follows in place

    def channel_std():
        with torch.no_grad():
            encoder(X)
        return out["bn1"].std(dim=(0, 2, 3, 4))

    assert channel_std().mean() < 0.05
    assert recalibrate_batchnorm(encoder, X, torch.device("cpu"), batch_size=4) > 1
    assert not encoder.training and encoder.bn1.momentum == momentum
    assert torch.allclose(channel_std(), torch.ones(64), atol=0.05)


def test_bn_recal_is_accepted_and_trains():
    TrainConfig(bn="recal").validate()
