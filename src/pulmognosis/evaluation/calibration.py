"""Calibration of model scores into probabilities (Platt scaling)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass
class PlattCalibrator:
    """p = sigmoid(a * score + b), fitted on out-of-fold scores.

    Class-weighted training pushes the raw probabilities towards 0.5, so they are not real probabilities;
    this maps them back. It is fitted on the out-of-fold predictions of the cross-validation, which the
    final model did not see, and applied to the final model (a standard, slightly optimistic shortcut).
    """

    a: float = 1.0
    b: float = 0.0

    @classmethod
    def fit(cls, scores, y) -> "PlattCalibrator":
        scores, y = np.asarray(scores, float).reshape(-1, 1), np.asarray(y).astype(int)
        if y.min() == y.max():
            return cls()  # one class only: nothing to calibrate
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(scores, y)
        return cls(float(lr.coef_[0, 0]), float(lr.intercept_[0]))

    def predict(self, scores) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.a * np.asarray(scores, float) + self.b)))

    def to_dict(self) -> dict:
        return asdict(self)
