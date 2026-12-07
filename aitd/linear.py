"""Tiny JSON-serialisable models (standardised logistic regression + isotonic/Platt calibration).

Weights are stored as plain JSON so that the repository contains text files only and the
runtime needs neither pickle nor scikit-learn.
"""
from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class Calibrator:
    """Isotonic (piecewise-linear interpolation of the fitted step function) or Platt."""

    kind: str = "identity"            # identity | isotonic | platt
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    a: float = 1.0
    b: float = 0.0

    def __call__(self, p: float) -> float:
        if self.kind == "platt":
            return _sigmoid(self.a * p + self.b)
        if self.kind == "isotonic" and self.x:
            if p <= self.x[0]:
                return self.y[0]
            if p >= self.x[-1]:
                return self.y[-1]
            i = bisect.bisect_right(self.x, p)
            x0, x1, y0, y1 = self.x[i - 1], self.x[i], self.y[i - 1], self.y[i]
            return y0 if x1 == x0 else y0 + (y1 - y0) * (p - x0) / (x1 - x0)
        return p

    def to_dict(self) -> dict:
        return {"kind": self.kind, "x": self.x, "y": self.y, "a": self.a, "b": self.b}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Calibrator":
        return cls(**d) if d else cls()


@dataclass
class LinearModel:
    features: list[str]
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float
    calibrator: Calibrator = field(default_factory=Calibrator)
    meta: dict = field(default_factory=dict)

    def decision(self, x: Sequence[float]) -> float:
        z = self.intercept
        for xi, m, s, c in zip(x, self.mean, self.scale, self.coef):
            if xi is None or (isinstance(xi, float) and math.isnan(xi)):
                xi = m
            z += c * (xi - m) / (s or 1.0)
        return z

    def predict_proba(self, x: Sequence[float] | dict) -> float:
        if isinstance(x, dict):
            x = [x.get(f, float("nan")) for f in self.features]
        return self.calibrator(_sigmoid(self.decision(x)))

    def to_dict(self) -> dict:
        return {"type": "standardized_logreg", "features": self.features, "mean": self.mean, "scale": self.scale,
                "coef": self.coef, "intercept": self.intercept, "calibrator": self.calibrator.to_dict(),
                "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> "LinearModel":
        return cls(features=d["features"], mean=d["mean"], scale=d["scale"], coef=d["coef"],
                   intercept=d["intercept"], calibrator=Calibrator.from_dict(d.get("calibrator")),
                   meta=d.get("meta", {}))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LinearModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def fit_linear(X, y, features: list[str], C: float = 1.0, meta: dict | None = None) -> LinearModel:
    """Fit a standardised L2 logistic regression with scikit-learn (training time only)."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    X = np.asarray(X, dtype=float)
    col_mean = np.nanmean(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(col_mean, inds[1])
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    clf = LogisticRegression(C=C, max_iter=5000).fit((X - mu) / sd, y)
    return LinearModel(features=list(features), mean=mu.tolist(), scale=sd.tolist(), coef=clf.coef_[0].tolist(),
                       intercept=float(clf.intercept_[0]), meta=meta or {})


def fit_calibrator(p, y, kind: str = "isotonic") -> Calibrator:
    import numpy as np

    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    if kind == "platt":
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(C=1e6, max_iter=5000).fit(p.reshape(-1, 1), y)
        return Calibrator(kind="platt", a=float(lr.coef_[0][0]), b=float(lr.intercept_[0]))
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    xs = [float(v) for v in iso.X_thresholds_]
    ys = [float(v) for v in iso.y_thresholds_]
    # keep probabilities away from exact 0/1 (finite-sample calibration set)
    n = len(p)
    ys = [min(max(v, 1.0 / (n + 2)), 1 - 1.0 / (n + 2)) for v in ys]
    return Calibrator(kind="isotonic", x=xs, y=ys)
