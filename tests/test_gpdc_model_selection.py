"""GPDC / GPDCtorch model selection: finite score for an empty parent set and
the log marginal likelihood (not a posterior fit) as score."""
import numpy as np
import pytest

from tigramite import data_processing as pp
from tigramite.independence_tests.independence_tests_base import _white_noise_log_likelihood


def _data(T=200, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.standard_normal((T, 3))
    for t in range(1, T):
        d[t, 0] += np.sin(d[t - 1, 1])
    return d


def test_white_noise_log_likelihood():
    y = np.random.default_rng(1).standard_normal(100) * 3. + 2.
    T = len(y)
    assert _white_noise_log_likelihood(y) == pytest.approx(-0.5 * T * (np.log(2 * np.pi) + 1))
    s2 = np.mean(y**2)
    assert _white_noise_log_likelihood(y, standardize=False) == pytest.approx(
        -0.5 * T * (np.log(2 * np.pi * s2) + 1))


def _scores(test):
    test.set_dataframe(pp.DataFrame(_data()))
    return {name: test.get_model_selection_criterion(0, parents, tau_max=1)
            for name, parents in [('empty', []), ('true', [(1, -1)]),
                                  ('true+noise', [(1, -1), (2, -1)]),
                                  ('noise', [(2, -1)])]}


def _check(s):
    assert all(np.isfinite(v) for v in s.values())
    assert s['true'] < s['empty'] < s['noise']
    assert s['true'] < s['true+noise']


def test_gpdc_scores():
    pytest.importorskip("sklearn")
    from tigramite.independence_tests.gpdc import GPDC
    _check(_scores(GPDC()))


def test_gpdc_torch_scores_match_gpdc():
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    pytest.importorskip("gpytorch")
    from tigramite.independence_tests.gpdc import GPDC
    from tigramite.independence_tests.gpdc_torch import GPDCtorch
    s_torch = _scores(GPDCtorch())
    _check(s_torch)
    s_sk = _scores(GPDC())
    for k in s_sk:
        assert s_torch[k] == pytest.approx(s_sk[k], rel=0.03)
