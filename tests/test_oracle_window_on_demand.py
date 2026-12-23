"""OracleCI answers queries beyond its initial time window: the exact finite
graph of the window that contains the query is built on demand. (Before, such
a query raised a ValueError, e.g. a discovery run with a tau_max larger than
the maximum lag of the links.)"""
import random

import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.independence_tests.oracle_conditional_independence import OracleCI
from tigramite.lpcmci import LPCMCI
from tigramite.pcmci import PCMCI
from tigramite.pcmciplus import PCMCIplus

from test_provable_projection import dag_dsep_converged


def lin(x):
    return x


# X0 autocorrelated, X0(t-1) -> X1(t) -> X2(t), X2 autocorrelated at lag 2
LINKS = {0: [((0, -1), 0.6, lin)],
         1: [((0, -1), 0.5, lin)],
         2: [((2, -2), 0.4, lin), ((1, 0), 0.5, lin)]}


def _structure(links):
    return {j: [link[0] for link in links[j]] for j in links}


def test_deep_queries_are_answered_exactly():
    oracle = OracleCI(links=_structure(LINKS))
    assert oracle.max_condition_lag == 4
    rng = random.Random(0)
    checked = separated = 0
    for _ in range(150):
        Y = [(rng.randrange(3), 0)]
        nodes = [(v, -t) for v in range(3) for t in range(12)
                 if (v, -t) not in Y]
        X = [rng.choice(nodes)]
        Z = rng.sample([n for n in nodes if n not in X], rng.randint(0, 3))
        if max(abs(lag) for (_, lag) in X + Y + Z) <= 4:
            continue
        truth = dag_dsep_converged(_structure(LINKS), X, Y, Z)
        assert (oracle.run_test(X, Y, Z)[1] == 1.) == truth, (X, Y, Z)
        checked += 1
        separated += truth
    assert checked > 100 and 10 < separated < checked - 10


def test_queries_inside_the_window_use_the_initial_graph():
    oracle = OracleCI(links=_structure(LINKS), max_condition_lag=3)
    initial = oracle._finite_dsep_graphs
    assert initial.tau_max == 3
    inside = ([(0, -2)], [(2, 0)], [(1, 0)])
    before = oracle._is_dsep(*inside)
    # a deep query builds the graph of the window that just contains it
    assert oracle._is_dsep([(0, -7)], [(2, 0)], [(1, 0), (2, -2)]) is True
    assert oracle._is_dsep([(0, -7)], [(2, 0)], [(2, -2)]) is False
    assert sorted(oracle._finite_dsep_graphs_by_window) == [3, 7]
    assert oracle._finite_dsep_graphs is initial
    assert oracle.max_condition_lag == 3
    assert oracle._is_dsep(*inside) == before
    # the graph of a window is built only once
    deep = oracle._finite_dsep_graphs_by_window[7]
    oracle._is_dsep([(1, -7)], [(2, 0)], [])
    assert oracle._finite_dsep_graphs_by_window[7] is deep


def test_hidden_variable_and_deep_condition():
    """X1 is hidden: X0(t-1) -> [X1(t)] -> X2(t). Conditioning on a deep
    lag of X0 does not separate X0(t-1) and X2(t)."""
    oracle = OracleCI(links=_structure(LINKS), observed_vars=[0, 2])
    for X, Y, Z in [([(0, -1)], [(1, 0)], [(0, -9)]),
                    ([(0, -8)], [(1, 0)], [(0, -1)]),
                    ([(0, -8)], [(1, 0)], [(0, -7), (1, -2)]),
                    ([(1, -6)], [(0, 0)], [])]:
        to_scm = lambda nodes: [([0, 2][v], lag) for (v, lag) in nodes]
        truth = dag_dsep_converged(_structure(LINKS), to_scm(X), to_scm(Y),
                                   to_scm(Z))
        assert (oracle.run_test(X, Y, Z)[1] == 1.) == truth, (X, Y, Z)


@pytest.mark.parametrize("measure_type", ['cmi', 'parcorr'])
def test_population_values_beyond_the_window(measure_type):
    default = OracleCI(links=LINKS, measure_type=measure_type)
    large = OracleCI(links=LINKS, measure_type=measure_type,
                     max_condition_lag=12)
    assert default.population_version
    for X, Y, Z in [([(0, -6)], [(1, 0)], []),
                    ([(0, -6)], [(1, 0)], [(0, -1)]),
                    ([(1, -9)], [(2, 0)], [(2, -2), (2, -4)])]:
        assert default.run_test(X, Y, Z) == large.run_test(X, Y, Z)
        assert default.get_measure(X, Y, Z) == large.get_measure(X, Y, Z)
    # dependent and independent pairs are both present
    assert default.run_test([(0, -6)], [(1, 0)], [])[1] == 0.
    assert default.run_test([(0, -6)], [(1, 0)], [(0, -1)])[1] == 1.


@pytest.mark.parametrize("cls, method, observed_vars", [
    (PCMCI, 'run_pcmci', None),
    (PCMCIplus, 'run_pcmciplus', None),
    (LPCMCI, 'run_lpcmci', [0, 2]),
])
def test_discovery_with_tau_max_beyond_the_links(cls, method, observed_vars):
    """The maximum lag of the links is 2. An oracle created without tau_max
    has the window 4; a run with tau_max = 6 asks for deeper lags."""
    tau_max = 6
    n_observed = 3 if observed_vars is None else len(observed_vars)
    dataframe = pp.DataFrame(np.zeros((30, n_observed)))

    def run(**oracle_args):
        oracle = OracleCI(links=LINKS, observed_vars=observed_vars,
                          **oracle_args)
        return getattr(cls(dataframe, oracle), method)(tau_max=tau_max)

    default = run()
    reference = run(tau_max=tau_max)
    for key in ('graph', 'p_matrix', 'val_matrix'):
        np.testing.assert_array_equal(default[key], reference[key])
    assert (default['graph'] != '').sum() > 0
