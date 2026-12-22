"""Warnings for regressions on data too ill-conditioned for double
precision.

Along a chain of strongly persistent processes the variances multiply, so
that the data span many orders of magnitude. Regressions on such data are
rounding noise: scores and p-values change with the last digits of the data.
ParCorr (and the tests sharing its residuals), ParCorrWLS and TS-BOSS
detect this (eps * condition number >= 1e-2) and the methods warn once per
run.
"""
import warnings

import numpy as np

from tigramite import data_processing as pp
from tigramite._too_few_samples import (
    PrecisionWarning,
    ill_conditioned,
    ill_conditioned_regression,
)
from tigramite.further_methods.tsboss import TSBOSS
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmciplus import PCMCIplus


def _chain(T, N, phi, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((T + 1000, N))
    for t in range(1, T + 1000):
        x[t, 0] = phi * x[t - 1, 0] + rng.standard_normal()
        for j in range(1, N):
            x[t, j] = phi * x[t - 1, j] + x[t - 1, j - 1] + rng.standard_normal()
    return x[1000:]


def _precision_warnings(run):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        results = run()
    return results, [x for x in w if x.category is PrecisionWarning]


def test_ill_conditioned_regression():
    rng = np.random.default_rng(0)
    w = rng.standard_normal(200)
    # Z with a condition number of about 1e15: ill-conditioned
    z = np.c_[w, w + 1e-15 * rng.standard_normal(200)]
    beta, _, _, sing = np.linalg.lstsq(z, w, rcond=None)
    assert ill_conditioned(sing)
    # well-conditioned Z, but y almost in its span: [y, Z] is ill-conditioned
    z = rng.standard_normal((200, 2))
    for noise, flagged in ((1e-16, True), (1e-6, False), (1., False)):
        y = z @ [1., 2.] + noise * rng.standard_normal(200)
        beta, _, _, sing = np.linalg.lstsq(z, y, rcond=None)
        assert not ill_conditioned(sing)
        assert ill_conditioned_regression(sing, y, beta, y - z @ beta,
                                          z.shape) == flagged
    # exactly collinear regressors (one-hot dummies plus a constant): lstsq
    # drops the null direction, the regression is fine
    dummies = np.eye(4)[rng.integers(0, 4, 200)]
    z = np.c_[dummies, np.ones(200), rng.standard_normal(200)]
    y = z[:, 5] + rng.standard_normal(200)
    beta, _, _, sing = np.linalg.lstsq(z, y, rcond=None)
    assert ill_conditioned(sing) and not ill_conditioned(sing, z.shape)
    assert not ill_conditioned_regression(sing, y, beta, y - z @ beta,
                                          z.shape)


def test_methods_warn_on_ill_conditioned_data():
    data = _chain(600, 8, 0.995)
    assert data.std(axis=0).max() / data.std(axis=0).min() > 1e12
    _, w = _precision_warnings(
        lambda: TSBOSS(pp.DataFrame(data)).run_tsboss(tau_max=2))
    assert len(w) == 1 and 'TS-BOSS' in str(w[0].message)
    # near-unit-root data as in test_tsboss (lag-1 chain, a = 0.999) are fine
    rng = np.random.default_rng(100)
    X = np.zeros((10000, 5))
    e = rng.standard_normal(X.shape)
    for t in range(1, len(X)):
        X[t] = 0.999 * X[t - 1] + e[t]
        X[t, 1:] += 0.4 * X[t - 1, :-1]
    _, w = _precision_warnings(lambda: TSBOSS(pp.DataFrame(
        X[2000:])).run_tsboss(tau_max=3, seed=0))
    assert not w
    _, w = _precision_warnings(
        lambda: PCMCIplus(pp.DataFrame(data), ParCorr()
                          ).run_pcmciplus(tau_max=2))
    assert len(w) == 1          # once per run, not once per test


def test_no_warning_on_ordinary_data():
    data = _chain(600, 4, 0.9)
    for run in (lambda: TSBOSS(pp.DataFrame(data)).run_tsboss(tau_max=2),
                lambda: PCMCIplus(pp.DataFrame(data), ParCorr()
                                  ).run_pcmciplus(tau_max=2)):
        _, w = _precision_warnings(run)
        assert not w


def test_direct_test_call_warns():
    # X equals a condition up to 1e-14: the regression of X on Z is
    # ill-conditioned, the test warns when called directly
    rng = np.random.default_rng(1)
    v = rng.standard_normal(300)
    data = np.c_[v + 1e-14 * rng.standard_normal(300),
                 rng.standard_normal(300), v, rng.standard_normal(300)]
    test = ParCorr()
    test.set_dataframe(pp.DataFrame(data))
    _, w = _precision_warnings(
        lambda: test.run_test([(0, 0)], [(1, 0)], [(2, 0), (3, 0)]))
    assert len(w) >= 1
    # ordinary data: no warning
    data[:, 0] = v + rng.standard_normal(300)
    test.set_dataframe(pp.DataFrame(data))
    _, w = _precision_warnings(
        lambda: test.run_test([(0, 0)], [(1, 0)], [(2, 0), (3, 0)]))
    assert not w
