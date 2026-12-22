"""Tests and fits with too few samples (fewer than one degree of freedom).

A conditional independence test on T samples of dimension dim (X, Y and Z)
has T - dim degrees of freedom. Below one, every test returns the p-value
nan, the methods count it as independence, return the affected links in
results['untestable_links'] and warn once. Model selection scores of
saturated models are inf (TS-BOSS: -inf, higher is better there), and
regressions with more regressors than samples warn.
"""

import inspect
import warnings

import numpy as np
import pytest

from tigramite import data_processing as pp
from tigramite._too_few_samples import TooFewSamplesWarning, _links_of_tests
from tigramite.independence_tests.cmiknn import CMIknn
from tigramite.independence_tests.gsquared import Gsquared
from tigramite.independence_tests.independence_tests_base import _information_criterion
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.regressionCI import RegressionCI
from tigramite.pcalg import PCalg
from tigramite.pcmci import PCMCI, FullCI

T = 12


def _test_data(discrete=False):
    rng = np.random.default_rng(0)
    if discrete:
        return rng.integers(0, 2, (T, 16)).astype(float)
    return rng.standard_normal((T, 16))


@pytest.mark.parametrize('name, make, discrete, data_type', [
    ('ParCorr', lambda: ParCorr(), False, None),
    ('ParCorr shuffle', lambda: ParCorr(significance='shuffle_test',
                                        sig_samples=20), False, None),
    ('CMIknn', lambda: CMIknn(sig_samples=20), False, None),
    ('Gsquared', lambda: Gsquared(), True, None),
    ('RegressionCI', lambda: RegressionCI(), False, 0),
])
def test_tests_return_nan_below_one_degree_of_freedom(name, make, discrete,
                                                      data_type):
    data = _test_data(discrete)
    dtype = None if data_type is None else np.full(data.shape, data_type)
    for k, testable in ((T - 3, True), (T - 2, False), (T - 1, False)):
        test = make()
        test.set_dataframe(pp.DataFrame(data, data_type=dtype))
        Z = [(j, 0) for j in range(2, 2 + k)]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            _, pval, dependent = test.run_test(
                X=[(0, 0)], Y=[(1, 0)], Z=Z, tau_max=0, alpha_or_thres=0.05)
        too_few = [x for x in w if x.category is TooFewSamplesWarning]
        if testable:
            assert np.isfinite(pval) and not too_few
        else:
            assert np.isnan(pval) and dependent is False
            assert len(too_few) == 1


def test_run_test_raw_below_one_degree_of_freedom():
    rng = np.random.default_rng(1)
    x, y, z = (rng.standard_normal((5, d)) for d in (1, 1, 3))
    with pytest.warns(TooFewSamplesWarning):
        _, pval, dependent = ParCorr().run_test_raw(x, y, z,
                                                    alpha_or_thres=0.05)
    assert np.isnan(pval) and dependent is False
    _, pval = ParCorr().run_test_raw(x, y, z[:, :2])
    assert np.isfinite(pval)


def test_links_of_tests():
    tests = [([(0, -2)], [(1, 0)], []),     # 0 at lag 2 -> 1
             ([(1, 0)], [(0, -1)], []),     # 0 at lag 1 -> 1, given reversed
             ([(2, 0)], [(1, 0)], [(0, -1)]),   # contemporaneous 1 - 2
             ([(1, 0)], [(2, 0)], [])]
    assert _links_of_tests(tests) == [(0, 1, 1), (0, 1, 2), (1, 2, 0)]


def _short_series(T=10, N=4):
    return np.random.default_rng(1).standard_normal((T, N))


def test_methods_report_untestable_links():
    # FullCI conditions on all lagged variables: 4 * 3 + 2 > 10 - 6 samples
    data = _short_series()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        results = FullCI(pp.DataFrame(data), ParCorr()).run_fullci(tau_max=3)
    too_few = [x for x in w if x.category is TooFewSamplesWarning]
    assert len(too_few) == 1                  # one warning per run
    assert np.isnan(results['p_matrix']).sum() == 60
    assert (results['graph'] == '').all()
    links = results['untestable_links']
    assert len(links) == 4 * 4 * 3 + 6        # lagged links + contemp. pairs
    assert all(i < j for i, j, tau in links if tau == 0)

    # PCMCI: run_pc1_phase and run_mci are nested in run_pcmci
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        results = PCMCI(pp.DataFrame(data), ParCorr()).run_pcmci(tau_max=3)
    assert len([x for x in w if x.category is TooFewSamplesWarning]) == 1
    assert len(results['untestable_links']) > 0
    for i, j, tau in results['untestable_links']:
        assert results['graph'][i, j, tau] == ''


def test_enough_samples_no_warning():
    data = np.random.default_rng(2).standard_normal((200, 3))
    with warnings.catch_warnings():
        warnings.simplefilter('error', TooFewSamplesWarning)
        results = PCMCI(pp.DataFrame(data), ParCorr()).run_pcmci(tau_max=2)
        assert results['untestable_links'] == []
        results = PCalg(pp.DataFrame(data), ParCorr()
                        ).run_non_timeseries_version_of('run_pcalg', {})
        assert results['untestable_links'] == []


def test_decorated_methods_keep_their_signature():
    params = inspect.signature(PCMCI.run_pcmci).parameters
    assert 'tau_max' in params and 'pc_alpha' in params


def test_bootstrap_warns_once():
    data = _short_series(T=12)
    model = FullCI(pp.DataFrame(data), ParCorr())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        results = model.run_bootstrap_of('run_fullci', {'tau_max': 3},
                                         boot_samples=3, seed=0)
    assert len([x for x in w if x.category is TooFewSamplesWarning]) == 1
    boot = results['boot_results']['untestable_links']
    assert len(boot) == 3 and all(len(links) > 0 for links in boot.values())


def test_saturated_model_scores_are_inf():
    for criterion in ('aic', 'bic', 'corrected_aic'):
        assert _information_criterion(-5., 10, 11, criterion) == np.inf
        assert np.isfinite(_information_criterion(-5., 9, 11, criterion))
    with pytest.raises(ValueError):
        _information_criterion(-5., 10, 11, 'xic')
    data = _test_data()
    test = ParCorr()
    test.set_dataframe(pp.DataFrame(data))
    scores = [test.get_model_selection_criterion(
        0, [(j, 0) for j in range(1, 1 + k)], tau_max=0) for k in (8, 9, 10)]
    # k parents plus the mean: saturated for T - (k + 1) - 1 <= 0
    assert np.isfinite(scores[0]) and np.isfinite(scores[1])
    assert scores[2] == np.inf


def test_tsboss_saturated_scores():
    from tigramite.further_methods.tsboss import _BIC, _QRBIC
    data = np.random.default_rng(3).standard_normal((6, 8))
    for scorer in (_BIC(data), _QRBIC(data)):
        assert np.isfinite(scorer.score(0, [1, 2, 3]))
        assert scorer.score(0, [1, 2, 3, 4]) == -np.inf


def test_regression_with_too_few_samples_warns():
    from sklearn.linear_model import LinearRegression, Ridge

    from tigramite.causal_effects import CausalEffects
    N = 6
    graph = np.full((N, N, 2), '', dtype='<U3')
    for i in range(1, N - 1):     # confounders of X = 0 and Y = N - 1
        graph[i, 0, 0] = graph[i, N - 1, 0] = '-->'
        graph[0, i, 0] = graph[N - 1, i, 0] = '<--'
    graph[0, N - 1, 0], graph[N - 1, 0, 0] = '-->', '<--'
    # One sample is cut off for the lag window: X and 4 confounders need
    # T - 1 - 5 - 1 >= 1
    for T_here, warns in ((6, True), (7, True), (8, False)):
        data = np.random.default_rng(4).standard_normal((T_here, N))
        for estimator in (LinearRegression(), Ridge(alpha=1.)):
            ce = CausalEffects(graph, graph_type='stationary_dag', X=[(0, 0)],
                               Y=[(N - 1, 0)])
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                ce.fit_total_effect(pp.DataFrame(data), estimator=estimator,
                                    adjustment_set='optimal')
            too_few = [x for x in w if x.category is TooFewSamplesWarning]
            assert bool(too_few) == warns
            # A warning, not an error: the fit is there
            ce.predict_total_effect(intervention_data=np.ones((1, 1)))


def test_regressionci_f_test_continuous():
    """For a continuous dependent variable RegressionCI uses the F-test: with
    continuous X and Y it equals the t-test of the partial correlation."""
    rng = np.random.default_rng(5)
    for T_here, k in ((12, 9), (40, 5)):     # df = T - dim = 1 and 33
        data = rng.standard_normal((T_here, 2 + k))
        Z = [(j, 0) for j in range(2, 2 + k)]
        reg = RegressionCI()
        reg.set_dataframe(pp.DataFrame(data,
                                       data_type=np.zeros(data.shape, int)))
        par = ParCorr()
        par.set_dataframe(pp.DataFrame(data))
        p_reg = reg.run_test([(0, 0)], [(1, 0)], Z, tau_max=0)[1]
        p_par = par.run_test([(0, 0)], [(1, 0)], Z, tau_max=0)[1]
        assert p_reg == pytest.approx(p_par, abs=1e-8)


def test_regressionci_level_with_few_samples():
    """The likelihood ratio test with the chi-square distribution rejected
    true independences far too often for few samples; the F-test keeps the
    level, also with a categorical X (two added parameters)."""
    rng = np.random.default_rng(6)
    T_here, k, n_rep = 15, 8, 200
    for categorical_x in (False, True):
        rejections = 0
        for _ in range(n_rep):
            data = rng.standard_normal((T_here, 2 + k))
            data_type = np.zeros(data.shape, int)
            if categorical_x:
                data[:, 0] = rng.integers(0, 3, T_here)
                data_type[:, 0] = 1
            test = RegressionCI()
            test.set_dataframe(pp.DataFrame(data, data_type=data_type))
            pval = test.run_test([(0, 0)], [(1, 0)],
                                 [(j, 0) for j in range(2, 2 + k)],
                                 tau_max=0)[1]
            rejections += pval <= 0.05
        # binomial(200, 0.05): P(more than 20 rejections) is about 0.1%
        assert rejections <= 20
