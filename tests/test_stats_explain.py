"""DeLong test, Grad-CAM and the report tables."""

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from pulmognosis.classification.multitask import PulmoNet
from pulmognosis.evaluation.delong import auc_variance, delong_test
from pulmognosis.explain import grad_cam


# ----------------------------------------------------------------------------------------- DeLong

def _psi(a, b):
    return (a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])


def _brute_force(y, s1, s2):
    """The same statistic from its definition: Mann-Whitney kernels, no ranks."""
    pos = np.asarray(y) == 1
    m, n = int(pos.sum()), int((~pos).sum())
    v10 = np.array([_psi(s[pos], s[~pos]).mean(axis=1) for s in (s1, s2)])
    v01 = np.array([_psi(s[pos], s[~pos]).mean(axis=0) for s in (s1, s2)])
    cov = np.cov(v10) / m + np.cov(v01) / n
    aucs = v10.mean(axis=1)
    se = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    return aucs, se


def _data(seed=0, n=120, d1=1.0, d2=0.4, ties=False):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    s1, s2 = rng.normal(size=n) + d1 * y, rng.normal(size=n) + d2 * y
    if ties:
        s1, s2 = np.round(s1), np.round(s2)
    return y, s1, s2


@pytest.mark.parametrize("seed,ties", [(0, False), (1, False), (2, True), (3, True)])
def test_delong_matches_the_direct_computation(seed, ties):
    y, s1, s2 = _data(seed, ties=ties)
    aucs, se = _brute_force(y, s1, s2)
    result = delong_test(y, s1, s2)
    assert result["auc_a"] == pytest.approx(aucs[0]) and result["auc_b"] == pytest.approx(aucs[1])
    assert result["auc_a"] == pytest.approx(roc_auc_score(y, s1))  # and equals the usual AUC, ties included
    assert result["se"] == pytest.approx(se)
    assert result["z"] == pytest.approx((aucs[0] - aucs[1]) / se)


def test_delong_variance_of_a_single_model_matches_the_direct_computation():
    y, s1, _ = _data(5)
    pos = y == 1
    m, n = int(pos.sum()), int((~pos).sum())
    psi = _psi(s1[pos], s1[~pos])
    expected = psi.mean(axis=1).var(ddof=1) / m + psi.mean(axis=0).var(ddof=1) / n
    auc, variance = auc_variance(y, s1)
    assert auc == pytest.approx(psi.mean()) and variance == pytest.approx(expected)


def test_delong_properties():
    y, s1, s2 = _data(7)
    a, b = delong_test(y, s1, s2), delong_test(y, s2, s1)
    assert a["z"] == pytest.approx(-b["z"]) and a["p"] == pytest.approx(b["p"])  # swapping the models flips the sign only
    assert delong_test(y, s1, 3.0 * s1 + 5.0)["p"] == 1.0  # a monotone transform is the same ranking
    assert delong_test(y, s1, s1)["difference"] == 0.0
    assert delong_test(y, s1, np.exp(s2))["p"] == pytest.approx(delong_test(y, s1, s2)["p"])  # ranks only
    assert 0.0 <= a["p"] <= 1.0


def test_delong_detects_a_large_difference_and_rarely_a_null_one():
    y, strong, weak = _data(0, n=300, d1=2.0, d2=0.2)
    assert delong_test(y, strong, weak)["p"] < 0.001

    rng = np.random.default_rng(0)
    rejections = 0
    trials = 400
    for _ in range(trials):
        y = (rng.random(150) < 0.3).astype(int)
        common = rng.normal(size=150)  # correlated models of equal quality: the null hypothesis is true
        s1 = common + 0.7 * y + rng.normal(0, 0.5, 150)
        s2 = common + 0.7 * y + rng.normal(0, 0.5, 150)
        rejections += delong_test(y, s1, s2)["p"] < 0.05
    assert 0.02 <= rejections / trials <= 0.09  # close to the nominal 5%


def test_delong_refuses_a_single_class_and_mismatched_lengths():
    with pytest.raises(ValueError, match="both classes"):
        delong_test([1, 1, 1], [0.1, 0.2, 0.3], [0.3, 0.2, 0.1])
    with pytest.raises(ValueError, match="length"):
        delong_test([0, 1, 1, 0], [0.1, 0.2, 0.3], [0.3, 0.2, 0.1])
    with pytest.raises(ValueError, match="NaN"):  # ranks of NaN are meaningless: refuse instead of returning a number
        delong_test([0, 1, 1, 0], [0.1, np.nan, 0.3, 0.2], [0.3, 0.2, 0.1, 0.4])


# ---------------------------------------------------------------------------------------- Grad-CAM

class _Toy(nn.Module):
    """Output = sum of a positive conv layer's activations, weighted by `sign`: the evidence is wherever the input is bright."""

    def __init__(self, sign=1.0):
        super().__init__()
        self.tasks, self.use_clinical = ("histology",), False
        self.encoder = nn.Module()
        self.encoder.layer4 = nn.Conv3d(1, 2, 3, padding=1, bias=False)
        with torch.no_grad():
            self.encoder.layer4.weight.fill_(0.1)
        self.sign = sign

    def forward(self, x, clinical=None):
        return {"histology": self.sign * self.encoder.layer4(x).sum(dim=(1, 2, 3, 4))}


def test_gradcam_peaks_where_the_evidence_is():
    x = torch.zeros(1, 1, 16, 16, 16)
    x[0, 0, 3:6, 10:13, 2:5] = 1.0
    cam = grad_cam(_Toy(), x, None)
    assert cam.shape == (16, 16, 16) and cam.min() >= 0 and cam.max() == pytest.approx(1.0)
    peak = np.unravel_index(int(cam.argmax()), cam.shape)
    assert 3 <= peak[0] < 6 and 10 <= peak[1] < 13 and 2 <= peak[2] < 5


def test_gradcam_shows_nothing_for_evidence_against_the_output():
    x = torch.zeros(1, 1, 16, 16, 16)
    x[0, 0, 3:6, 10:13, 2:5] = 1.0
    assert grad_cam(_Toy(sign=-1.0), x, None).max() == 0.0  # ReLU: only what raises the output is shown


def test_gradcam_on_the_real_network_leaves_it_untouched():
    net = PulmoNet(2, "none", use_clinical=True)
    net.train()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    x = torch.randn(1, 2, 32, 32, 32)
    cam = grad_cam(net, x, torch.randn(1, 3), task="egfr")
    assert cam.shape == (32, 32, 32) and 0.0 <= cam.min() and cam.max() <= 1.0
    assert net.training  # mode restored
    assert all(torch.equal(before[k], v) for k, v in net.state_dict().items())  # BatchNorm statistics untouched
    assert all(p.grad is None for p in net.parameters())  # no gradients left behind
    assert not x.requires_grad


def test_gradcam_validates_its_inputs():
    net = PulmoNet(1, "none", use_clinical=False, tasks=("histology",))
    with pytest.raises(ValueError, match="one cube"):
        grad_cam(net, torch.randn(2, 1, 32, 32, 32), None)
    with pytest.raises(ValueError, match="no output"):
        grad_cam(net, torch.randn(1, 1, 32, 32, 32), None, task="egfr")
