"""Probability calibration for the MLB predictor.

The deterministic model is overconfident: in backtests, low predictions land
too low and high predictions too high (the reliability table fans out from the
diagonal). Platt scaling fixes this with a 2-parameter logistic map in
log-odds space:

    logit(p_cal) = A * logit(p_raw) + B

A < 1 shrinks predictions toward the base rate (kills overconfidence); B shifts
the whole curve to match the marginal home-win rate. Identity is A=1, B=0.

Parameters are fit by minimizing log-loss over backtest rows (see
`backtest.py --fit-calibration`) and persisted to calibration.json next to this
file. `apply()` loads them lazily; with no file present it is the identity, so
the predictor runs uncalibrated until you fit.
"""
import json
import math
import os

import numpy as np
from scipy import optimize

CALIBRATION_PATH = os.path.join(os.path.dirname(__file__), "calibration.json")

_EPS = 1e-6
_cache = None  # lazily loaded (A, B) or False if no file / failed load


def _logit(p):
    p = min(1.0 - _EPS, max(_EPS, p))
    return math.log(p / (1.0 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def fit(probs, outcomes):
    """Fit Platt scaling (A, B) minimizing log-loss. Returns (A, B).

    probs:    iterable of raw model home-win probabilities
    outcomes: iterable of 0/1 actuals (aligned with probs)
    """
    x = np.array([_logit(float(p)) for p in probs])
    y = np.array([float(o) for o in outcomes])
    if x.size == 0 or len(np.unique(y)) < 2:
        raise ValueError("need >=1 row of each outcome to fit calibration")

    def neg_log_likelihood(params):
        a, b = params
        z = a * x + b
        # log(1+exp(-z)) stable form; loss = -[y*logp + (1-y)*log(1-p)]
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    def grad(params):
        a, b = params
        z = a * x + b
        p = 1.0 / (1.0 + np.exp(-z))
        d = p - y
        return np.array([float(np.sum(d * x)), float(np.sum(d))])

    res = optimize.minimize(
        neg_log_likelihood, x0=np.array([1.0, 0.0]),
        jac=grad, method="L-BFGS-B",
    )
    a, b = float(res.x[0]), float(res.x[1])
    return a, b


def save(a, b, meta=None):
    payload = {"A": a, "B": b}
    if meta:
        payload["meta"] = meta
    with open(CALIBRATION_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    _invalidate()


def load():
    """Return (A, B) from disk, or None if absent/unreadable."""
    try:
        with open(CALIBRATION_PATH) as f:
            d = json.load(f)
        return float(d["A"]), float(d["B"])
    except (OSError, KeyError, ValueError, TypeError):
        return None


def _invalidate():
    global _cache
    _cache = None


def is_active():
    return _get() is not None


def _get():
    global _cache
    if _cache is None:
        _cache = load() or False
    return _cache or None


def apply(p):
    """Map a raw probability through the fitted calibrator (identity if none)."""
    if p is None:
        return None
    params = _get()
    if params is None:
        return p
    a, b = params
    return _sigmoid(a * _logit(p) + b)
