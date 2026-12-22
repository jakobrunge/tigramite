"""Model selection criteria of the conditional independence tests and their
use in pc_alpha optimisation (BIC in run_optimize_alpha_of, AIC in PC1)."""
import inspect

import numpy as np
import pytest

from tigramite import data_processing as pp
from tigramite.independence_tests.independence_tests_base import (
    _information_criterion, _discrete_minus_two_loglik)
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.parcorr_mult import ParCorrMult
from tigramite.independence_tests.robust_parcorr import RobustParCorr
from tigramite.independence_tests.gsquared import Gsquared
from tigramite.independence_tests.cmisymb import CMIsymb
from tigramite.independence_tests.pairwise_CI import PairwiseMultCI
from tigramite.independence_tests.oracle_conditional_independence import OracleCI

CANDIDATES = {'empty': [], 'true': [(1, -1)], 'true+noise': [(1, -1), (2, -1)],
              'noise': [(2, -1)]}


def _continuous(T=500, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.standard_normal((T, 3))
    for t in range(1, T):
        d[t, 0] += 0.6 * d[t - 1, 1]
    return d


def _scores(test, dataframe, j=0, **kwargs):
    test.set_dataframe(dataframe)
    return {k: test.get_model_selection_criterion(j, p, tau_max=1, **kwargs)
            for k, p in CANDIDATES.items()}


def _true_is_best(s):
    assert s['true'] == min(s.values()), s


def test_information_criterion():
    assert _information_criterion(10., 3, 100, 'aic') == pytest.approx(16.)
    assert _information_criterion(10., 3, 100, 'bic') == pytest.approx(10. + 3 * np.log(100))
    assert _information_criterion(10., 3, 100, 'corrected_aic') == pytest.approx(16. + 24. / 96.)
    assert _information_criterion(10., 99, 100, 'corrected_aic') == np.inf
    with pytest.raises(ValueError):
        _information_criterion(10., 3, 100, 'hqic')


def test_discrete_loglik_brute_force():
    rng = np.random.default_rng(0)
    z = rng.integers(0, 3, (400, 2))
    y = (z[:, 0] + rng.integers(0, 2, 400)) % 3
    m2ll, k = _discrete_minus_two_loglik(y, z)
    ll = 0.
    for a in range(3):
        for b in range(3):
            m = (z[:, 0] == a) & (z[:, 1] == b)
            for c in range(3):
                n = np.sum(m & (y == c))
                ll += n * np.log(n / m.sum()) if n else 0.
    assert m2ll == pytest.approx(-2 * ll)
    assert k == (3 - 1) * 9


@pytest.mark.parametrize("cls", [ParCorr, ParCorrMult, RobustParCorr])
def test_linear_tests(cls):
    df = pp.DataFrame(_continuous())
    for criterion in ('bic', 'aic', 'corrected_aic'):
        _true_is_best(_scores(cls(), df, criterion=criterion))
    s_aic = _scores(cls(), df, criterion='aic')
    s_bic = _scores(cls(), df, criterion='bic')
    # BIC penalises the additional (noise) parent more than AIC
    assert (s_bic['true+noise'] - s_bic['true']) > (s_aic['true+noise'] - s_aic['true'])


def test_parcorr_default_is_bic():
    df = pp.DataFrame(_continuous())
    assert _scores(ParCorr(), df) == _scores(ParCorr(), df, criterion='bic')


@pytest.mark.parametrize("cls", [Gsquared, CMIsymb])
def test_discrete_tests(cls):
    rng = np.random.default_rng(0)
    T = 1000
    d = rng.integers(0, 3, (T, 3))
    for t in range(1, T):
        d[t, 0] = (d[t - 1, 1] + (rng.random() < 0.3) * rng.integers(0, 3)) % 3
    _true_is_best(_scores(cls(), pp.DataFrame(d.astype(float))))


def _mixed(T=600, seed=0):
    rng = np.random.default_rng(seed)
    d = np.zeros((T, 4))
    d[:, 0] = rng.standard_normal(T)
    d[:, 1] = rng.integers(0, 3, T)
    d[:, 2] = 0.5 * rng.standard_normal(T)
    d[:, 3] = rng.integers(0, 2, T)
    for t in range(1, T):
        d[t, 2] += 0.8 * d[t - 1, 1] + 0.5 * d[t - 1, 0]
        d[t, 3] = int(d[t - 1, 0] + 0.5 * rng.standard_normal() > 0)
    data_type = np.zeros_like(d, dtype=int)
    data_type[:, [1, 3]] = 1
    return pp.DataFrame(d, data_type=data_type)


def _check_mixed(test, strict=True):
    df = _mixed()
    test.set_dataframe(df)
    s = lambda j, p: test.get_model_selection_criterion(j, p, tau_max=1)
    # continuous target 2 with a discrete and a continuous parent
    cands = [[], [(1, -1)], [(1, -1), (0, -1)], [(1, -1), (0, -1), (3, -1)]]
    scores = [s(2, p) for p in cands]
    assert int(np.argmin(scores)) == 2, scores
    # discrete target 3 with a continuous parent
    cands = [[], [(0, -1)], [(0, -1), (1, -1)], [(1, -1)]]
    scores = [s(3, p) for p in cands]
    if strict:
        assert int(np.argmin(scores)) == 1, scores
    else:
        # cross-validated accuracy cannot reliably reject an irrelevant
        # additional parent, but must prefer the parent to none
        assert scores[1] < min(scores[0], scores[3]), scores


def test_regression_ci():
    pytest.importorskip("sklearn")
    from tigramite.independence_tests.regressionCI import RegressionCI
    _check_mixed(RegressionCI())


def test_cmiknn_mixed():
    pytest.importorskip("sklearn")
    from tigramite.independence_tests.cmiknn_mixed import CMIknnMixed
    _check_mixed(CMIknnMixed(knn=0.05), strict=False)


def test_pairwise_mult_ci_matches_parcorr_mult():
    rng = np.random.default_rng(0)
    T = 500
    d = rng.standard_normal((T, 5))
    for t in range(1, T):
        d[t, 0] += 0.6 * d[t - 1, 2]
        d[t, 1] += 0.5 * d[t - 1, 3]
    vector_vars = {0: [(0, 0), (1, 0)], 1: [(2, 0), (3, 0)], 2: [(4, 0)]}
    df = pp.DataFrame(d, vector_vars=vector_vars)
    inner = ParCorr()
    s_pair = _scores(PairwiseMultCI(cond_ind_test=inner), df)
    s_mult = _scores(ParCorrMult(), df)
    for k in s_pair:
        assert s_pair[k] == pytest.approx(s_mult[k])
    _true_is_best(s_pair)
    assert inner.dataframe is None


def test_oracle_not_available():
    o = OracleCI(links={0: [((0, -1), 0.5, None)], 1: []})
    with pytest.raises(NotImplementedError):
        o.get_model_selection_criterion(0, [], tau_max=1, criterion='bic',
                                        cut_off='2xtau_max')


def test_uniform_signature():
    pytest.importorskip("sklearn")
    from tigramite.independence_tests import (
        parcorr_wls, regressionCI, cmiknn, cmiknn_mixed, gpdc)
    classes = [ParCorr, ParCorrMult, RobustParCorr, parcorr_wls.ParCorrWLS,
               Gsquared, CMIsymb, PairwiseMultCI, OracleCI,
               regressionCI.RegressionCI, cmiknn.CMIknn,
               cmiknn_mixed.CMIknnMixed, gpdc.GPDC]
    for cls in classes:
        params = list(inspect.signature(
            cls.get_model_selection_criterion).parameters)
        assert params == ['self', 'j', 'parents', 'tau_max', 'criterion',
                          'cut_off'], (cls.__name__, params)


class _RecordingParCorr(ParCorr):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.criteria = []

    def get_model_selection_criterion(self, j, parents, tau_max=0,
                                      criterion='bic', cut_off='2xtau_max'):
        self.criteria.append(criterion)
        return super().get_model_selection_criterion(
            j, parents, tau_max, criterion=criterion, cut_off=cut_off)


def test_optimizers_use_bic_and_aic():
    from tigramite.pcmci import PCMCI
    from tigramite.pcmciplus import PCMCIplus
    df = pp.DataFrame(_continuous(T=300))
    # the discovery classes work on a copy of the test
    p = PCMCIplus(df, _RecordingParCorr())
    p.run_pcmciplus(tau_max=1, pc_alpha=None)
    assert set(p.cond_ind_test.criteria) == {'bic'}
    p = PCMCIplus(df, _RecordingParCorr())
    p.run_optimize_alpha_of('run_pcmciplus', pc_alpha=[0.01, 0.05],
                            tau_max=1, criterion='aic')
    assert set(p.cond_ind_test.criteria) == {'aic'}
    p = PCMCI(df, _RecordingParCorr())
    p.run_pcmci(tau_max=1, pc_alpha=None)
    assert set(p.cond_ind_test.criteria) == {'aic'}


class _OldSignatureParCorr(ParCorr):
    def get_model_selection_criterion(self, j, parents, tau_max=0):
        return ParCorr.get_model_selection_criterion(self, j, parents, tau_max)


def test_user_test_with_old_signature():
    from tigramite.pcmciplus import PCMCIplus
    df = pp.DataFrame(_continuous(T=300))
    res = PCMCIplus(df, _OldSignatureParCorr()).run_pcmciplus(
        tau_max=1, pc_alpha=None)
    assert 'optimal_alpha' in res
