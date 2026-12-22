"""Tests for patch 1: configurable `cut_off` in get_model_selection_criterion
across CI tests, and the generalized PCMCIbase.run_optimize_alpha_of optimizer.

These tests verify:
  * `cut_off` is accepted by every CI test's get_model_selection_criterion and
    its default ('2xtau_max') reproduces the previous behavior exactly
    (backward compatibility).
  * Different cut_off values change the effective sample size and therefore the
    returned score (the parameter is actually threaded through).
  * run_optimize_alpha_of works for 'run_pcmciplus' and 'run_pcalg', selects an
    alpha from the supplied list, augments results with 'optimal_alpha', and
    reproduces the built-in PCMCIplus pc_alpha optimization exactly.
  * Invalid inputs are rejected.
"""

import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.toymodels import structural_causal_processes as toys
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.robust_parcorr import RobustParCorr
from tigramite.independence_tests.parcorr_mult import ParCorrMult
from tigramite.independence_tests.parcorr_wls import ParCorrWLS
from tigramite.pcmciplus import PCMCIplus
from tigramite.pcalg import PCalg


CUT_OFFS = ['2xtau_max', 'tau_max', 'max_lag', 'max_lag_or_tau_max']


def _lin(x):
    return x


@pytest.fixture(scope="module")
def dataframe():
    links = {
        0: [((0, -1), 0.5, _lin)],
        1: [((1, -1), 0.4, _lin), ((0, -1), 0.5, _lin)],
        2: [((2, -1), 0.3, _lin), ((1, 0), 0.5, _lin)],
    }
    data, nonstat = toys.structural_causal_process(links, T=500, seed=7)
    assert not nonstat
    return pp.DataFrame(data, var_names=['A', 'B', 'C'])


# ---------------------------------------------------------------------------
# cut_off acceptance + backward compatibility
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("test_cls", [ParCorr, RobustParCorr, ParCorrMult, ParCorrWLS])
def test_cutoff_accepted_and_default_backward_compatible(test_cls, dataframe):
    ci = test_cls()
    ci.set_dataframe(dataframe)

    parents = [(1, 0), (2, -1), (0, -1)]

    # Default must equal explicit '2xtau_max' (no silent behavior change).
    s_default = ci.get_model_selection_criterion(j=2, parents=parents, tau_max=2)
    s_explicit = ci.get_model_selection_criterion(
        j=2, parents=parents, tau_max=2, cut_off='2xtau_max')
    assert np.isclose(s_default, s_explicit)

    # Every documented cut_off must be accepted and return a finite score.
    for co in CUT_OFFS:
        s = ci.get_model_selection_criterion(
            j=2, parents=parents, tau_max=2, cut_off=co)
        assert np.isfinite(s)


def test_cutoff_changes_sample_size(dataframe):
    """tau_max vs 2xtau_max keep more / fewer samples -> different score."""
    ci = ParCorr()
    ci.set_dataframe(dataframe)
    parents = [(1, 0), (2, -1)]
    s_2x = ci.get_model_selection_criterion(
        j=2, parents=parents, tau_max=3, cut_off='2xtau_max')
    s_1x = ci.get_model_selection_criterion(
        j=2, parents=parents, tau_max=3, cut_off='tau_max')
    # With a larger cut-off fewer samples remain, so the (sample-size
    # dependent) AIC score differs.
    assert not np.isclose(s_2x, s_1x)


# ---------------------------------------------------------------------------
# run_optimize_alpha_of
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pcmci(dataframe):
    return PCMCIplus(dataframe=dataframe, cond_ind_test=ParCorr(), verbosity=0)


@pytest.fixture(scope="module")
def pcalg(dataframe):
    return PCalg(dataframe=dataframe, cond_ind_test=ParCorr(), verbosity=0)


def test_optimize_pcmciplus_selects_from_list(pcmci):
    alphas = [0.01, 0.05]
    res = pcmci.run_optimize_alpha_of(
        'run_pcmciplus', pc_alpha=alphas, tau_max=2, return_score=True)
    assert res['optimal_alpha'] in alphas
    assert 'score' in res
    assert np.isfinite(res['score'])
    assert 'graph' in res and 'val_matrix' in res


def test_optimize_pcalg_selects_from_list(pcalg):
    alphas = [0.01, 0.05]
    res = pcalg.run_optimize_alpha_of(
        'run_pcalg', pc_alpha=alphas, tau_max=2)
    assert res['optimal_alpha'] in alphas
    assert 'graph' in res


def test_optimize_matches_builtin_pcmciplus(pcmci):
    """The generalized optimizer must reproduce the built-in PCMCIplus
    pc_alpha optimization exactly (same alpha and same graph)."""
    alphas = [0.01, 0.05]
    res_new = pcmci.run_optimize_alpha_of(
        'run_pcmciplus', pc_alpha=alphas, tau_max=2)
    res_builtin = pcmci.run_pcmciplus(pc_alpha=alphas, tau_max=2)
    assert res_builtin['optimal_alpha'] == res_new['optimal_alpha']
    assert np.array_equal(res_builtin['graph'], res_new['graph'])


def test_optimize_none_uses_default_list(pcmci):
    res = pcmci.run_optimize_alpha_of('run_pcmciplus', pc_alpha=None, tau_max=2)
    assert res['optimal_alpha'] in [0.001, 0.005, 0.01, 0.025, 0.05]


def test_optimize_rejects_invalid_method(pcmci):
    with pytest.raises(ValueError):
        pcmci.run_optimize_alpha_of('run_nonexistent', pc_alpha=[0.01], tau_max=2)


def test_optimize_rejects_single_float(pcmci):
    with pytest.raises(ValueError):
        pcmci.run_optimize_alpha_of('run_pcmciplus', pc_alpha=0.05, tau_max=2)


def test_optimize_precomputed_results_are_reused(pcmci):
    alphas = [0.01, 0.05]
    pre = {0.01: pcmci.run_pcmciplus(pc_alpha=0.01, tau_max=2)}
    res = pcmci.run_optimize_alpha_of(
        'run_pcmciplus', pc_alpha=alphas, tau_max=2,
        precomputed_results=pre)
    assert res['optimal_alpha'] in alphas
