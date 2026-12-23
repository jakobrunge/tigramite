"""Shuffle null of CMIknn and CMIknnMixed: method-of-moments gamma fit and the
plain permutation (or explicit block shuffle) for an empty conditioning set."""

import numpy as np
import pytest
from scipy import stats

from tigramite import data_processing as pp
from tigramite.independence_tests.independence_tests_base import _gamma_mom_pvalue

# Real null distribution (100 block-shuffle surrogates, empty Z) for which
# the three-parameter maximum-likelihood gamma fit gave p = 0.27 although the
# statistic 0.263 lies far above every surrogate.
VAL = 0.263422
NULL = np.array([
    0.003661, 0.004118, 0.004274, 0.008098, 0.008617, 0.008977, 0.009395,
    0.009785, 0.010111, 0.010604, 0.011692, 0.012256, 0.013660, 0.014084,
    0.015059, 0.015420, 0.016218, 0.016448, 0.016539, 0.016797, 0.016821,
    0.017152, 0.017919, 0.018961, 0.018985, 0.019264, 0.019387, 0.020287,
    0.020730, 0.021159, 0.021581, 0.022280, 0.022422, 0.022681, 0.022698,
    0.022766, 0.022878, 0.022945, 0.023245, 0.023254, 0.023260, 0.023435,
    0.024184, 0.024832, 0.025317, 0.026490, 0.026788, 0.027059, 0.027278,
    0.028028, 0.029380, 0.029461, 0.030359, 0.030918, 0.031009, 0.031097,
    0.031655, 0.032678, 0.032838, 0.033016, 0.033160, 0.033340, 0.033392,
    0.033628, 0.035563, 0.036729, 0.036952, 0.037117, 0.037844, 0.037887,
    0.039245, 0.039716, 0.040160, 0.040422, 0.040553, 0.041317, 0.041668,
    0.042953, 0.042980, 0.043269, 0.044427, 0.044523, 0.044717, 0.045159,
    0.045652, 0.047077, 0.048303, 0.048577, 0.048990, 0.049138, 0.053528,
    0.053949, 0.054827, 0.061398, 0.061749, 0.065956, 0.066249, 0.084976,
    0.111668, 0.140692])


def test_gamma_mom_on_failing_null():
    assert _gamma_mom_pvalue(VAL, NULL) < 1. / 101
    # a value inside the null gets a moderate p-value
    assert 0.2 < _gamma_mom_pvalue(np.median(NULL), NULL) < 0.8


def test_gamma_mom_matches_moments():
    rng = np.random.default_rng(0)
    sample = stats.gamma.rvs(3., loc=1., scale=0.5, size=20000,
                             random_state=rng)
    for q in (0.5, 0.9, 0.99):
        x = stats.gamma.ppf(q, 3., loc=1., scale=0.5)
        assert _gamma_mom_pvalue(x, sample) == pytest.approx(1 - q, abs=0.01)


def test_gamma_mom_degenerate_cases():
    assert _gamma_mom_pvalue(1., [0.5, 0.5, 0.5, 0.5]) == pytest.approx(1. / 5)
    assert _gamma_mom_pvalue(1., [0.1, 0.2]) == pytest.approx(1. / 3)
    sym = np.linspace(-1, 1, 101)       # no right skew -> normal fit
    assert _gamma_mom_pvalue(0., sym) == pytest.approx(0.5)


def _ar(n, a, rng):
    x = np.zeros(n + 100)
    e = rng.standard_normal(n + 100)
    for t in range(1, n + 100):
        x[t] = a * x[t - 1] + e[t]
    return x[100:]


def _empty_z_rejections(make_test, n=6, a=0.95):
    rejections = 0
    for k in range(n):
        rng = np.random.default_rng(50 + k)
        df = pp.DataFrame(np.c_[_ar(300, a, rng), _ar(300, a, rng)])
        ci = make_test(k)
        ci.set_dataframe(df)
        rejections += ci.run_test(X=[(0, -1)], Y=[(1, 0)], Z=[],
                                  tau_max=1)[1] <= 0.05
    return rejections


def test_cmiknn_empty_z_plain_permutation_and_blocks():
    # Independent, strongly autocorrelated pairs: the default plain
    # permutation null misses the upward bias of the kNN estimate from
    # temporal neighbours and rejects too often (documented); an explicit
    # sig_blocklength shuffles blocks and keeps the level.
    from tigramite.independence_tests.cmiknn import CMIknn
    plain = _empty_z_rejections(lambda k: CMIknn(
        knn=0.1, significance='shuffle_test', sig_samples=100, seed=k,
        workers=1))
    blocks = _empty_z_rejections(lambda k: CMIknn(
        knn=0.1, significance='shuffle_test', sig_samples=100, seed=k,
        workers=1, sig_blocklength=20))
    assert plain >= 4
    assert blocks <= 2


def test_cmiknn_empty_z_iid_level():
    from tigramite.independence_tests.cmiknn import CMIknn
    rejections = 0
    for k in range(20):
        data = np.random.default_rng(300 + k).standard_normal((300, 2))
        ci = CMIknn(knn=0.1, significance='shuffle_test', sig_samples=100,
                    seed=k, workers=1)
        ci.set_dataframe(pp.DataFrame(data))
        rejections += ci.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[],
                                  tau_max=0)[1] <= 0.05
    assert rejections <= 4


def test_cmiknn_mixed_empty_z_plain_permutation_and_blocks():
    pytest.importorskip("sklearn")
    from tigramite.independence_tests.cmiknn_mixed import CMIknnMixed

    def run(make_test):
        rejections = 0
        for k in range(6):
            rng = np.random.default_rng(80 + k)
            d = np.c_[_ar(300, 0.95, rng), _ar(300, 0.95, rng)]
            df = pp.DataFrame(d, data_type=np.zeros_like(d, dtype=int))
            ci = make_test(k)
            ci.set_dataframe(df)
            rejections += ci.run_test(X=[(0, -1)], Y=[(1, 0)], Z=[],
                                      tau_max=1)[1] <= 0.05
        return rejections

    plain = run(lambda k: CMIknnMixed(knn=0.1, sig_samples=100, seed=k))
    blocks = run(lambda k: CMIknnMixed(knn=0.1, sig_samples=100, seed=k,
                                       sig_blocklength=20))
    assert plain >= 4
    assert blocks <= 2


@pytest.mark.parametrize("null_fit", [None, 'normal', 'gamma'])
def test_cmiknn_null_fits(null_fit):
    from tigramite.independence_tests.cmiknn import CMIknn
    rng = np.random.default_rng(1)
    x = _ar(400, 0.5, rng)
    y = 0.6 * np.r_[0., x[:-1]] + rng.standard_normal(400)
    z = rng.standard_normal(400)
    ci = CMIknn(knn=0.1, significance='shuffle_test', sig_samples=100,
                null_fit=null_fit, seed=0, workers=1)
    ci.set_dataframe(pp.DataFrame(np.c_[x, y, z]))
    for Z in ([], [(2, 0)]):
        assert ci.run_test(X=[(0, -1)], Y=[(1, 0)], Z=Z, tau_max=1)[1] < 0.02
        assert ci.run_test(X=[(2, -1)], Y=[(1, 0)], Z=Z, tau_max=1)[1] > 0.01


@pytest.mark.parametrize("null_fit", [None, 'normal', 'gamma'])
def test_cmiknn_mixed_null_fits(null_fit):
    pytest.importorskip("sklearn")
    from tigramite.independence_tests.cmiknn_mixed import CMIknnMixed
    rng = np.random.default_rng(0)
    T = 300
    d = np.zeros((T, 3))
    d[:, 0] = rng.standard_normal(T)
    d[:, 1] = rng.integers(0, 2, T)
    d[:, 2] = rng.standard_normal(T)
    for t in range(1, T):
        d[t, 2] += 0.8 * d[t - 1, 0]
    data_type = np.zeros_like(d, dtype=int)
    data_type[:, 1] = 1
    ci = CMIknnMixed(knn=0.1, sig_samples=50, seed=0, null_fit=null_fit)
    ci.set_dataframe(pp.DataFrame(d, data_type=data_type))
    for Z in ([], [(1, -1)]):
        assert ci.run_test(X=[(0, -1)], Y=[(2, 0)], Z=Z, tau_max=1)[1] < 0.05
    assert ci.run_test(X=[(1, -1)], Y=[(2, 0)], Z=[], tau_max=1)[1] > 0.05


def test_cmiknn_mixed_rejects_unknown_null_fit():
    pytest.importorskip("sklearn")
    from tigramite.independence_tests.cmiknn_mixed import CMIknnMixed
    with pytest.raises(ValueError):
        CMIknnMixed(null_fit='lognormal')
