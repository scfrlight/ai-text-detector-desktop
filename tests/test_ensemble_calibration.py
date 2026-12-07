import json

import numpy as np

from aitd.ensemble import Ensemble, verdict
from aitd.linear import Calibrator, LinearModel, fit_calibrator, fit_linear
from research.metrics import ece, metrics_with_ci, point_metrics, reliability_svg


def _synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = np.c_[y * 1.5 + rng.normal(size=n), y * 0.8 + rng.normal(size=n), rng.normal(size=n)]
    return X, y


def test_linear_roundtrip_matches_sklearn():
    from sklearn.linear_model import LogisticRegression

    X, y = _synthetic()
    m = fit_linear(X, y, ["a", "b", "c"], C=1.0)
    mu, sd = X.mean(0), X.std(0)
    sk = LogisticRegression(C=1.0, max_iter=5000).fit((X - mu) / sd, y)
    p_sk = sk.predict_proba((X - mu) / sd)[:, 1]
    m2 = LinearModel.from_dict(json.loads(json.dumps(m.to_dict())))
    p = np.array([m2.predict_proba(list(x)) for x in X])
    assert np.allclose(p, p_sk, atol=1e-6)
    assert m2.predict_proba({"a": 1.0, "b": 0.0, "c": 0.0}) == m2.predict_proba([1.0, 0.0, 0.0])


def test_nan_is_mean_imputed():
    X, y = _synthetic()
    m = fit_linear(X, y, ["a", "b", "c"])
    assert m.predict_proba([float("nan")] * 3) == m.predict_proba(m.mean)


def test_isotonic_calibration_reduces_ece():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 4000)
    true_p = np.clip(0.5 + (y - 0.5) * 0.4 + rng.normal(0, 0.15, len(y)), 0.01, 0.99)
    over = true_p ** 3 / (true_p ** 3 + (1 - true_p) ** 3)  # over-confident scores
    cal = fit_calibrator(over[:2000], y[:2000], "isotonic")
    after = np.array([cal(v) for v in over[2000:]])
    assert ece(y[2000:], after) < ece(y[2000:], over[2000:])
    xs = np.linspace(0, 1, 50)
    vals = [cal(v) for v in xs]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))  # monotone


def test_platt_calibrator():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 1000)
    s = y + rng.normal(0, 1, 1000)
    cal = fit_calibrator(s, y, "platt")
    assert cal.kind == "platt" and cal(3.0) > cal(-3.0)
    assert Calibrator.from_dict(cal.to_dict())(0.3) == cal(0.3)


def test_ensemble_combine_and_missing_detector():
    X, y = _synthetic()
    m = fit_linear(X[:, :2], y, ["d1", "d2"])
    ens = Ensemble(m, ["d1", "d2"])
    p_full = ens.combine({"d1": 0.9, "d2": 0.8})
    p_missing = ens.combine({"d1": 0.9})
    assert 0 <= p_missing <= 1 and 0 <= p_full <= 1
    assert Ensemble(None, []).combine({"a": 0.2, "b": 0.4}) == 0.30000000000000004 or abs(Ensemble(None, []).combine({"a": 0.2, "b": 0.4}) - 0.3) < 1e-9


def test_verdict_uncertain_zone():
    assert verdict(0.2) == "human"
    assert verdict(0.35) == "human"
    assert verdict(0.5) == "uncertain"
    assert verdict(0.64) == "uncertain"
    assert verdict(0.65) == "ai"


def test_metrics_and_bootstrap():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.3 + rng.uniform(0, 0.7, 300), 0, 1)
    m = point_metrics(y, p)
    assert 0.5 < m["auroc"] <= 1.0
    mc = metrics_with_ci(y, p, n_boot=200)
    lo, hi = mc["ci95"]["auroc"]
    assert lo <= m["auroc"] <= hi
    svg = reliability_svg(y, p, "t")
    assert svg.startswith("<svg") and "ECE" in svg
