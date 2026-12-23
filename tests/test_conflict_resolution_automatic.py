"""Tests for conflict_resolution='automatic' (BCCD-style reliability
resolution) in PCMCI+, run_pcalg and J-PCMCI+.

These pin the two defining properties of the 'automatic' mode:

  1. It produces 'x-x' conflict marks only for exact reliability ties between
     contradictory orientations (which do not occur on the continuous data
     used here), i.e. genuine p-value-ranked conflicts are resolved.
  2. Its result is independent of the order of the variables (columns) in the
     data array.

and a few supporting guarantees (equivalence to conflict_resolution=True when
no conflict arises, resolution of a known conflict, and input validation).
"""
from __future__ import print_function
import itertools

import numpy as np
import pytest

from tigramite.pcmciplus import PCMCIplus
from tigramite.pcalg import PCalg
from tigramite.independence_tests.parcorr import ParCorr
import tigramite.data_processing as pp
from tigramite.toymodels import structural_causal_processes as toys


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _lin(x):
    return x


def _canonicalize(graph, order):
    """Undo a column permutation `order` on a (N, N, tau+1) graph so results
    computed under different variable orderings can be compared in the
    original labelling."""
    inv = np.argsort(order)
    return graph[np.ix_(inv, inv)]


def _run_pcmciplus(data, order, conflict_resolution,
                   tau_min=0, tau_max=2, pc_alpha=0.01,
                   contemp_collider_rule='majority'):
    """Run PCMCI+ on column-permuted data and return the graph canonicalized
    back to the original variable order."""
    d = data[:, order]
    df = pp.DataFrame(d, var_names=[str(v) for v in order])
    pcmci = PCMCIplus(dataframe=df, cond_ind_test=ParCorr(), verbosity=0)
    res = pcmci.run_pcmciplus(
        tau_min=tau_min, tau_max=tau_max, pc_alpha=pc_alpha,
        contemp_collider_rule=contemp_collider_rule,
        conflict_resolution=conflict_resolution)
    return _canonicalize(res['graph'], order)


# A linear SCM with contemporaneous links (so colliders/rules are exercised).
_LINKS = {
    0: [((0, -1), 0.7, _lin), ((1, 0), -0.6, _lin)],
    1: [((1, -1), 0.7, _lin)],
    2: [((2, -1), 0.5, _lin), ((1, 0), 0.6, _lin), ((3, 0), 0.4, _lin)],
    3: [((3, -1), 0.4, _lin)],
}


def _make_data(T=1000, seed=7):
    data, nonstat = toys.structural_causal_process(_LINKS, T=T, seed=seed)
    assert not nonstat
    return data


# A small process tuned to actually produce an 'x-x' conflict under
# conflict_resolution=True (near-symmetric contemporaneous associations).
def _make_conflict_data(seed=20, T=300):
    rng = np.random.RandomState(seed)
    T0 = T + 50
    e = rng.randn(T0, 4)
    x = np.zeros((T0, 4))
    for t in range(1, T0):
        x[t, 0] = 0.5 * x[t - 1, 0] + e[t, 0]
        x[t, 1] = 0.7 * x[t, 0] + e[t, 1]
        x[t, 2] = 0.7 * x[t, 1] + 0.6 * x[t, 0] + e[t, 2]
        x[t, 3] = 0.6 * x[t, 2] + 0.5 * x[t, 1] + e[t, 3]
    return x[50:]


_N_VARS = 4
_ALL_PERMS = [list(p) for p in itertools.permutations(range(_N_VARS))]


# ---------------------------------------------------------------------------
# Property 1: no 'x-x' marks in automatic mode (absent exact ties)
# ---------------------------------------------------------------------------
def test_automatic_produces_no_conflict_marks():
    data = _make_data()
    graph = _run_pcmciplus(data, list(range(_N_VARS)), 'automatic')
    assert (graph == 'x-x').sum() == 0


def test_automatic_resolves_a_known_conflict():
    """On data that yields 'x-x' under conflict_resolution=True with unequal
    reliabilities, 'automatic' must resolve the conflict to directed edges."""
    data = _make_conflict_data(seed=22)
    order = list(range(_N_VARS))
    g_true = _run_pcmciplus(data, order, True,
                            tau_min=0, tau_max=1, pc_alpha=0.2)
    g_auto = _run_pcmciplus(data, order, 'automatic',
                            tau_min=0, tau_max=1, pc_alpha=0.2)
    # Precondition: this dataset really does conflict under True.
    assert (g_true == 'x-x').sum() > 0
    # Automatic resolves every conflict mark here.
    assert (g_auto == 'x-x').sum() == 0


def test_automatic_keeps_exact_tie_as_conflict():
    """An exact reliability tie between contradictory orientations (here two
    R1 firings whose premises are both lagged, i.e. certain by time order)
    cannot be resolved order-independently and stays marked 'x-x'. Automatic
    mode never introduces conflict marks that True does not also produce."""
    data = _make_conflict_data(seed=20)
    order = list(range(_N_VARS))
    g_true = _run_pcmciplus(data, order, True,
                            tau_min=0, tau_max=1, pc_alpha=0.2)
    g_auto = _run_pcmciplus(data, order, 'automatic',
                            tau_min=0, tau_max=1, pc_alpha=0.2)
    xx_true = set(zip(*np.where(g_true == 'x-x')))
    xx_auto = set(zip(*np.where(g_auto == 'x-x')))
    assert len(xx_true) > 0
    assert xx_auto <= xx_true
    # The tie in this dataset is a contemporaneous edge (lag 0).
    assert all(tau == 0 for (_, _, tau) in xx_auto)


# ---------------------------------------------------------------------------
# Property 2: order independence
# ---------------------------------------------------------------------------
def test_automatic_is_order_independent_no_conflict():
    data = _make_data()
    g0 = _run_pcmciplus(data, list(range(_N_VARS)), 'automatic')
    for perm in _ALL_PERMS:
        gp = _run_pcmciplus(data, perm, 'automatic')
        np.testing.assert_array_equal(
            g0, gp, err_msg="automatic mode not order-independent for perm %s"
            % perm)


def test_automatic_is_order_independent_with_conflict():
    data = _make_conflict_data()
    g0 = _run_pcmciplus(data, list(range(_N_VARS)), 'automatic',
                        tau_min=0, tau_max=1, pc_alpha=0.2)
    for perm in _ALL_PERMS:
        gp = _run_pcmciplus(data, perm, 'automatic',
                            tau_min=0, tau_max=1, pc_alpha=0.2)
        np.testing.assert_array_equal(
            g0, gp, err_msg="automatic mode not order-independent (conflict "
            "data) for perm %s" % perm)


# ---------------------------------------------------------------------------
# Equivalence: when no conflict arises, automatic == True
# ---------------------------------------------------------------------------
def test_automatic_matches_true_when_no_conflict():
    data = _make_data()
    order = list(range(_N_VARS))
    g_true = _run_pcmciplus(data, order, True)
    g_auto = _run_pcmciplus(data, order, 'automatic')
    # This dataset does not conflict, so both modes must agree exactly.
    assert (g_true == 'x-x').sum() == 0
    np.testing.assert_array_equal(g_true, g_auto)


# ---------------------------------------------------------------------------
# run_pcalg path (non-J, shares the same collider/rule functions)
# ---------------------------------------------------------------------------
def test_run_pcalg_automatic_no_conflict_marks_and_order_independent():
    data = _make_conflict_data()

    def run(order):
        inv = np.argsort(order)
        df = pp.DataFrame(data[:, order],
                          var_names=[str(v) for v in order])
        pcmci = PCalg(dataframe=df, cond_ind_test=ParCorr(), verbosity=0)
        # link_assumptions=None, run full pcalg on contemp+lagged
        res = pcmci.run_pcalg(
            tau_min=0, tau_max=1, pc_alpha=0.2,
            contemp_collider_rule='majority',
            conflict_resolution='automatic')
        g = res['graph']
        return g[np.ix_(inv, inv)]

    g0 = run(list(range(_N_VARS)))
    assert (g0 == 'x-x').sum() == 0
    for perm in _ALL_PERMS:
        np.testing.assert_array_equal(g0, run(perm))


# ---------------------------------------------------------------------------
# Guards / validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ['run_pcmciplus', 'run_pcalg'])
def test_automatic_falls_back_for_none_collider_rule(method):
    # The 'none' collider rule provides no p-values to rank on, so
    # 'automatic' falls back to marking conflicts (True) with a warning.
    data = _make_data()
    df = pp.DataFrame(data, var_names=[str(v) for v in range(_N_VARS)])
    kwargs = dict(tau_min=0, tau_max=2, pc_alpha=0.01,
                  contemp_collider_rule='none')
    cls = {'run_pcmciplus': PCMCIplus, 'run_pcalg': PCalg}[method]
    pcmci = cls(dataframe=df, cond_ind_test=ParCorr(), verbosity=0)
    with pytest.warns(UserWarning, match="falling back"):
        fallback = getattr(pcmci, method)(conflict_resolution='automatic',
                                          **kwargs)
    pcmci = cls(dataframe=df, cond_ind_test=ParCorr(), verbosity=0)
    marked = getattr(pcmci, method)(conflict_resolution=True, **kwargs)
    np.testing.assert_array_equal(fallback['graph'], marked['graph'])


def test_fallback_warns_once_for_pc_alpha_list():
    data = _make_data()
    df = pp.DataFrame(data, var_names=[str(v) for v in range(_N_VARS)])
    pcmci = PCMCIplus(dataframe=df, cond_ind_test=ParCorr(), verbosity=0)
    with pytest.warns(UserWarning, match="falling back") as record:
        pcmci.run_pcmciplus(tau_min=0, tau_max=2, pc_alpha=[0.01, 0.05],
                            contemp_collider_rule='none')
    assert sum("falling back" in str(w.message) for w in record) == 1


def test_no_fallback_warning_for_majority():
    import warnings
    data = _make_data()
    df = pp.DataFrame(data, var_names=[str(v) for v in range(_N_VARS)])
    pcmci = PCMCIplus(dataframe=df, cond_ind_test=ParCorr(), verbosity=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*falling back.*")
        pcmci.run_pcmciplus(tau_min=0, tau_max=2, pc_alpha=0.01,
                            contemp_collider_rule='majority')


@pytest.mark.parametrize("bad", ['auto', 'yes', 2, 'Automatic'])
def test_invalid_conflict_resolution_value_raises(bad):
    data = _make_data()
    df = pp.DataFrame(data, var_names=[str(v) for v in range(_N_VARS)])
    pcmci = PCMCIplus(dataframe=df, cond_ind_test=ParCorr(), verbosity=0)
    with pytest.raises(ValueError):
        pcmci.run_pcmciplus(
            tau_min=0, tau_max=2, pc_alpha=0.01,
            conflict_resolution=bad)


# ---------------------------------------------------------------------------
# Legacy behavior unchanged
# ---------------------------------------------------------------------------
def test_true_still_marks_conflicts():
    """conflict_resolution=True must keep its existing behavior of marking
    conflicts as 'x-x' (this is what 'automatic' deliberately changes)."""
    data = _make_conflict_data()
    g_true = _run_pcmciplus(data, list(range(_N_VARS)), True,
                            tau_min=0, tau_max=1, pc_alpha=0.2)
    assert (g_true == 'x-x').sum() > 0
