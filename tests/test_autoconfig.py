"""Tests for tigramite.autoconfig (tau_max probe and CI-test screen)."""
import warnings

import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.gpdc import GPDC
from tigramite.independence_tests.cmiknn import CMIknn
from tigramite.autoconfig import probe_tau_max, choose_ci_test


# ---------------------------------------------------------------- data
def _ar_horizon2(T=500, seed=0):
    """X0 -> X1 at lag 2, X1 -> X2 at lag 1, autodependencies at lag 1."""
    rng = np.random.default_rng(seed)
    d = np.zeros((T, 3))
    for t in range(2, T):
        d[t, 0] = 0.6 * d[t - 1, 0] + rng.standard_normal()
        d[t, 1] = 0.5 * d[t - 2, 0] + 0.4 * d[t - 1, 1] + rng.standard_normal()
        d[t, 2] = 0.5 * d[t - 1, 1] + rng.standard_normal()
    return pp.DataFrame(d)


def _ar_gap(T=600, seed=1):
    """Only cross link X0 -> X1 at lag 3; autodependencies at lag 1, so the
    pooled lag spectrum has an empty lag 2 below a true lag-3 edge."""
    rng = np.random.default_rng(seed)
    d = np.zeros((T, 2))
    for t in range(3, T):
        d[t, 0] = 0.5 * d[t - 1, 0] + rng.standard_normal()
        d[t, 1] = 0.6 * d[t - 3, 0] + 0.3 * d[t - 1, 1] + rng.standard_normal()
    return pp.DataFrame(d)


def _linear(T=600, seed=0):
    rng = np.random.default_rng(seed)
    d = np.zeros((T, 3))
    for t in range(1, T):
        d[t, 0] = 0.5 * d[t - 1, 0] + rng.standard_normal()
        d[t, 1] = 0.6 * d[t - 1, 0] + rng.standard_normal()
        d[t, 2] = 0.6 * d[t - 1, 1] + rng.standard_normal()
    return pp.DataFrame(d)


def _additive_nonlinear(T=600, seed=2):
    rng = np.random.default_rng(seed)
    d = np.zeros((T, 3))
    for t in range(1, T):
        d[t, 0] = 0.5 * d[t - 1, 0] + rng.standard_normal()
        d[t, 1] = np.tanh(2 * d[t - 1, 0]) + 0.3 * rng.standard_normal()
        d[t, 2] = 0.5 * d[t - 1, 1] ** 2 + 0.3 * rng.standard_normal()
    return pp.DataFrame(d)


def _multiplicative(T=600, seed=5):
    rng = np.random.default_rng(seed)
    d = np.zeros((T, 3))
    for t in range(1, T):
        d[t, 0] = 0.5 * d[t - 1, 0] + rng.standard_normal()
        d[t, 1] = (0.5 + 0.8 * abs(d[t - 1, 0])) * rng.standard_normal()
        d[t, 2] = (0.5 + 0.8 * abs(d[t - 1, 1])) * rng.standard_normal()
    return pp.DataFrame(d)


SCAFFOLD = {1: [(0, -1)], 2: [(1, -1)]}


# ----------------------------------------------------------- tau_max
def test_probe_recovers_horizon():
    tmh, d = probe_tau_max(_ar_horizon2(), ParCorr(), tau_max_probe=6,
                           pc_alpha=0.01)
    assert d['max_cross'] == 2
    assert tmh == 3
    assert d['censored'] is False


def test_probe_add_one_off():
    tmh, d = probe_tau_max(_ar_horizon2(), ParCorr(), tau_max_probe=6,
                           pc_alpha=0.01, add_one=False)
    assert tmh == max(d['max_cross'], d['max_auto'])


def test_probe_keeps_lag_behind_gap():
    # regression: a gap rule would drop the true lag-3 parent
    tmh, d = probe_tau_max(_ar_gap(), ParCorr(), tau_max_probe=6)
    assert d['max_cross'] >= 3
    assert tmh >= 4
    assert (0, -3) in d['parents'][1]


def test_probe_censored_warns():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tmh, d = probe_tau_max(_ar_horizon2(), ParCorr(), tau_max_probe=1,
                               pc_alpha=0.01)
    assert d['censored'] is True
    assert any("not valid" in str(x.message) for x in w)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_probe_default_invariant_to_probe_horizon(seed):
    # default: model-selected parents, Bonferroni horizon edges.
    # The estimate must not track the probe horizon.
    est = []
    for probe in (4, 8):
        tmh, d = probe_tau_max(_ar_horizon2(seed=seed), ParCorr(),
                               tau_max_probe=probe)
        assert d['censored'] is False
        est.append(tmh)
    assert est == [3, 3]


def test_probe_uncorrected_horizon_inflates():
    # documents the mechanism the corrected horizon guards against:
    # model-selected (liberal) levels scatter false positives over long
    # lags, and the max-lag horizon picks them up.
    tmh_raw, _ = probe_tau_max(_ar_horizon2(seed=0), ParCorr(),
                               tau_max_probe=8, alpha_horizon=1.,
                               horizon_correction='none')
    tmh, _ = probe_tau_max(_ar_horizon2(seed=0), ParCorr(),
                           tau_max_probe=8)
    assert tmh == 3
    assert tmh_raw > tmh


def test_probe_corrections():
    df = _ar_horizon2(seed=0)
    _, d_lag = probe_tau_max(df, ParCorr(), tau_max_probe=6)
    _, d_glob = probe_tau_max(df, ParCorr(), tau_max_probe=6,
                              horizon_correction='global')
    _, d_none = probe_tau_max(df, ParCorr(), tau_max_probe=6,
                              horizon_correction='none')
    assert d_lag['horizon_threshold'] == pytest.approx(0.05 / 9)
    assert d_glob['horizon_threshold'] == pytest.approx(0.05 / 54)
    assert d_none['horizon_threshold'] == pytest.approx(0.05)
    assert d_lag['horizon_correction'] == 'lag'
    with pytest.raises(ValueError):
        probe_tau_max(df, ParCorr(), tau_max_probe=6,
                      horizon_correction='holm')


def test_probe_lag_profile():
    tmh, d = probe_tau_max(_ar_horizon2(seed=0), ParCorr(), tau_max_probe=6)
    assert set(d['lag_profile']) == set(range(1, 7))
    assert d['lag_profile'][1] < 1e-10 and d['lag_profile'][2] < 1e-10
    assert d['max_lag_at_level'][0.001] <= d['max_lag_at_level'][0.05]
    assert d['max_lag_at_level'][0.001] >= 2


def test_probe_permutation_floor_falls_back_to_uncorrected():
    # permutation p-values have a floor 1/(sig_samples+1). Above the
    # corrected threshold no link could count and tau_max_hat would collapse
    # to 1; the horizon is then reported at the floor without correction.
    ci = ParCorr(significance='shuffle_test', sig_samples=50, seed=0)
    state = ci.random_state.bit_generator.state
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tmh, d = probe_tau_max(_ar_horizon2(seed=0), ci, tau_max_probe=4,
                               pc_alpha=0.05)
    assert any("without multiplicity correction" in str(x.message) for x in w)
    assert d['horizon_correction'] == 'none'
    assert d['horizon_threshold'] == pytest.approx(1. / 51)
    assert tmh >= 3
    # the caller's test object is not used or changed
    assert ci.random_state.bit_generator.state == state
    assert ci.sig_samples == 50


def test_probe_permutation_resolution_sufficient():
    # floor 1/201 < 0.05/9: the corrected horizon is used
    ci = ParCorr(significance='shuffle_test', sig_samples=200, seed=0)
    tmh, d = probe_tau_max(_ar_horizon2(seed=0), ci, tau_max_probe=4,
                           pc_alpha=0.05)
    assert d['horizon_correction'] == 'lag'
    assert tmh == 3


def test_probe_parents_truncated_to_horizon():
    # regression: liberal (model-selected) parents beyond the horizon broke
    # choose_ci_test(d['parents'], tau_max_hat). 'parents' is truncated to
    # lags <= tau_max_hat; the full set stays in 'parents_all'.
    tmh, d = probe_tau_max(_ar_horizon2(seed=0), ParCorr(), tau_max_probe=8)
    assert all(-lag <= tmh for p in d['parents'].values() for (_, lag) in p)
    assert any(-lag > tmh for p in d['parents_all'].values()
               for (_, lag) in p)
    ci, s = choose_ci_test(_ar_horizon2(seed=0), d['parents'], tmh)
    assert s['n_edges'] >= 2


def test_probe_parents_are_superset_of_horizon_edges():
    tmh, d = probe_tau_max(_ar_horizon2(), ParCorr(), tau_max_probe=6)
    for t in d['count_at_lag']:
        assert d['count_at_lag_all'][t] >= d['count_at_lag'][t]


# ----------------------------------------------------------- CI test
def test_screen_linear_to_parcorr():
    ci, d = choose_ci_test(_linear(), SCAFFOLD, tau_max=1)
    assert isinstance(ci, ParCorr) and d['ci_test'] == 'ParCorr'
    assert d['stage2_run'] is False


def test_screen_additive_to_gpdc():
    ci, d = choose_ci_test(_additive_nonlinear(), SCAFFOLD, tau_max=1)
    assert d['stage1_reject'] is True
    assert d['nonadditive'] is False
    assert isinstance(ci, GPDC) and d['ci_test'] == 'GPDC'


def test_screen_multiplicative_to_cmiknn():
    ci, d = choose_ci_test(_multiplicative(), SCAFFOLD, tau_max=1)
    assert d['nonadditive'] is True
    assert isinstance(ci, CMIknn) and d['ci_test'] == 'CMIknn'


def test_screen_underpowered_keeps_gpdc_with_note():
    """With few samples per conditioning dimension a Stage 2 non-rejection
    is still followed (CMIknn would have even less power than GPDC), and a
    note says that the check had little power."""
    ci, d = choose_ci_test(_additive_nonlinear(), SCAFFOLD, tau_max=1,
                           T_per_dim_min=10**6)
    assert d['stage2_run'] is True and d['nonadditive'] is False
    assert d['underpowered'] is True
    assert d['ci_test'] == 'GPDC' and isinstance(ci, GPDC)
    assert any("little power" in note for note in d['notes'])


def test_screen_underpowered_keeps_parcorr_with_note():
    """The same holds for a Stage 1 non-rejection."""
    ci, d = choose_ci_test(_linear(), SCAFFOLD, tau_max=1,
                           T_per_dim_min=10**6)
    assert d['stage2_run'] is False and d['underpowered'] is True
    assert d['ci_test'] == 'ParCorr' and isinstance(ci, ParCorr)
    assert any("little power" in note for note in d['notes'])


def test_screen_no_underpowered_note_with_enough_samples():
    _, d = choose_ci_test(_linear(), SCAFFOLD, tau_max=1)
    assert d['underpowered'] is False
    assert not any("little power" in note for note in d['notes'])


def test_screen_multiplicative_notes_heteroskedasticity():
    _, d = choose_ci_test(_multiplicative(), SCAFFOLD, tau_max=1)
    assert any("ParCorrWLS" in note for note in d['notes'])


def test_screen_vector_variables():
    # components of a vector target are screened separately
    rng = np.random.default_rng(3)
    T = 600
    x = np.zeros((T, 3))
    for t in range(1, T):
        x[t, 0] = 0.5 * x[t - 1, 0] + rng.standard_normal()
        x[t, 1] = 0.6 * x[t - 1, 0] + rng.standard_normal()
        x[t, 2] = -0.5 * x[t - 1, 0] + rng.standard_normal()
    df = pp.DataFrame(x, vector_vars={0: [(0, 0)], 1: [(1, 0), (2, 0)]})
    ci, d = choose_ci_test(df, {1: [(0, -1)]}, tau_max=1)
    assert d['n_edges'] == 2
    assert d['ci_test'] == 'ParCorr'


def test_screen_discrete_data_points_to_tests():
    data = np.random.default_rng(0).integers(0, 3, (200, 2)).astype(float)
    df = pp.DataFrame(data, data_type=np.ones_like(data, dtype=int))
    with pytest.raises(NotImplementedError, match="Gsquared"):
        choose_ci_test(df, {1: [(0, -1)]}, tau_max=1)


def test_screen_rejects_bad_lag_convention():
    with pytest.raises(ValueError):
        choose_ci_test(_linear(), {1: [(0, 1)]}, tau_max=1)   # positive lag
    with pytest.raises(ValueError):
        choose_ci_test(_linear(), {1: [(0, -3)]}, tau_max=2)  # beyond tau_max


def test_screen_reproducible():
    _, a = choose_ci_test(_linear(), SCAFFOLD, tau_max=1, seed=7)
    _, b = choose_ci_test(_linear(), SCAFFOLD, tau_max=1, seed=7)
    assert a['stage1_pvalues'] == b['stage1_pvalues']


def test_screen_missing_values_dropped():
    df = _linear()
    data = df.values[0].copy()
    data[100:110, 0] = 999.
    df2 = pp.DataFrame(data, missing_flag=999.)
    ci, d = choose_ci_test(df2, SCAFFOLD, tau_max=1)
    assert d['ci_test'] == 'ParCorr'


def test_screen_no_parents_defaults_parcorr():
    ci, d = choose_ci_test(_linear(), {0: [], 1: []}, tau_max=1)
    assert d['n_edges'] == 0 and isinstance(ci, ParCorr)


def test_probe_then_screen_chain():
    # probe output feeds the screen with no conversion
    tmh, d = probe_tau_max(_linear(), ParCorr(), tau_max_probe=3,
                           pc_alpha=0.01)
    ci, s = choose_ci_test(_linear(), d['parents'], tau_max=tmh)
    assert s['n_edges'] >= 2
    assert s['ci_test'] == 'ParCorr'
