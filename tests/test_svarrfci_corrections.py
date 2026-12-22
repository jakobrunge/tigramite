"""Tests of the three corrections of SVAR-RFCI and SVAR-FCI compared with the
code of Gerhardus and Runge (2020): the tests of the unshielded triple rule,
the majority rule for triples (A, B, C) with C before A, and the sort key of
the search sets for a finite max_q_global."""
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.independence_tests.oracle_conditional_independence import OracleCI
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.further_methods.svarfci import SVARFCI
from tigramite.further_methods.svarrfci import SVARRFCI

METHODS = [(SVARFCI, 'run_svarfci'), (SVARRFCI, 'run_svarrfci')]


def nonlin(x):
    return 2. * x


def _link(i, lag):
    return ((i, lag), 1., nonlin)


def _oracle_run(cls, method, links, observed, tau_max, **kwargs):
    max_lag = max([-lag for j in links for (_, lag), _, _ in links[j]] + [0])
    oracle = OracleCI(links=links, observed_vars=observed,
                      tau_max=max(tau_max, max_lag) + 1)
    dataframe = pp.DataFrame(np.random.RandomState(0).randn(30, len(observed)))
    return getattr(cls(dataframe, oracle, **kwargs), method)(tau_max=tau_max)


@pytest.mark.parametrize("a, b, c", [(0, 1, 2), (2, 1, 0)])
def test_majority_rule_for_swapped_triples(a, b, c):
    """Xa(t) --> Xb(t) --> Xc(t) with Xb(t-1) --> Xb(t) and
    Xb(t-1) --> Xc(t). Xa and Xc are not adjacent and Xb is in their
    separating set, so R1 orients Xb(t) --> Xc(t). For a triple (A, B, C)
    with C before A the question 'is B in the separating set' was answered by
    the function for 'is B not in the separating set', and the link stayed
    unoriented for one of the two labellings."""
    links = {a: [], b: [_link(b, -1), _link(a, 0)],
             c: [_link(b, 0), _link(b, -1)]}
    links = {j: links[j] for j in range(3)}
    graph = _oracle_run(SVARRFCI, 'run_svarrfci', links, [0, 1, 2], 1)['graph']
    assert graph[b, c, 0] == '-->'
    assert graph[c, b, 0] == '<--'


def test_unshielded_triple_rule_makes_its_tests(capsys):
    """C <- L1 -> Y(t+2), C <- L2 -> V, C(t-1) --> X, V(t-1) --> E <-- X with
    latent L1 and L2. E(t-1) and Y(t) are separated by {C(t-2), V(t-2)},
    which the removal phase does not test because V(t-2) is not adjacent to
    Y(t). The tests of the unshielded triple rule (Algorithm 4.4 of Colombo
    et al., 2012) remove the link. They were never made, because the
    separating sets of the removal phase were stored with a status that the
    rule did not read."""
    # 0 = C, 1 = V, 2 = X, 3 = Y, 4 = E are observed, 5 = L1 and 6 = L2 not
    links = {0: [_link(5, 0), _link(6, 0)], 1: [_link(6, 0)],
             2: [_link(0, -1)], 3: [_link(5, -2)],
             4: [_link(1, -1), _link(2, 0)], 5: [], 6: []}
    observed = [0, 1, 2, 3, 4]
    graph = _oracle_run(SVARRFCI, 'run_svarrfci', links, observed, 2)['graph']
    assert graph[4, 3, 1] == ''
    # here the result is the PAG, as found by SVAR-FCI
    expected = _oracle_run(SVARFCI, 'run_svarfci', links, observed, 2)['graph']
    np.testing.assert_array_equal(graph, expected)
    capsys.readouterr()
    _oracle_run(SVARRFCI, 'run_svarrfci', links, observed, 2, verbosity=2)
    output = capsys.readouterr().out
    assert sum(line.startswith("UTR:") for line in output.splitlines()) > 0


@pytest.mark.parametrize("cls, method", METHODS)
def test_sort_key_of_search_sets(cls, method):
    """_get_val_min(X, Y) returns the stored minimum test statistic of the
    pair (X, Y) for every position of the two nodes in the time window. It
    returned the entry of another pair unless Y was at lag 0 and after X."""
    rng = np.random.default_rng(3)
    T = 300
    data = rng.standard_normal((T, 3))
    for t in range(2, T):
        data[t, 0] += 0.5 * data[t - 1, 0]
        data[t, 1] += 0.4 * data[t - 1, 0] + 0.4 * data[t - 2, 2]
        data[t, 2] += 0.3 * data[t - 1, 2] + 0.5 * data[t, 0]
    tau_max = 2
    obj = cls(pp.DataFrame(data), ParCorr())
    getattr(obj, method)(tau_max=tau_max, pc_alpha=0.05)
    stored = obj.val_min
    values = [stored[j][key] for j in stored for key in stored[j]]
    assert len(set(values)) == len(values)       # all entries differ
    for j in range(3):
        for (i, lag), value in stored[j].items():
            for shift in range(0, tau_max + lag + 1):
                later, earlier = (j, -shift), (i, lag - shift)
                assert obj._get_val_min(later, earlier) == value
                assert obj._get_val_min(earlier, later) == value
    # the order of a search set follows these values
    reference = (1, 0)
    search_set = [(0, -1), (2, -2), (2, 0), (0, 0)]
    expected = sorted(search_set, reverse=True,
                      key=lambda node: obj._get_val_min(reference, node))
    assert obj._sort_search_set(search_set, reference) == expected


@pytest.mark.parametrize("cls, method", METHODS)
def test_search_sets_sorted_by_values_at_start_of_iteration(cls, method):
    """Within one iteration of a removal phase the search sets are sorted by
    the minimum test statistics at its start. Values updated during the
    iteration, which depend on the order in which the pairs are tested, are
    used from the next iteration on."""
    data = np.random.default_rng(5).standard_normal((200, 3))
    obj = cls(pp.DataFrame(data), ParCorr())
    getattr(obj, method)(tau_max=1, pc_alpha=0.05)
    X, Y = (0, -1), (1, 0)
    before = obj._get_val_min(Y, X)
    obj._freeze_val_min()
    obj._update_val_min(X, Y, before / 2.)
    assert obj.val_min[1][(0, -1)] == before / 2.
    assert obj._get_val_min(Y, X) == before
    obj._unfreeze_val_min()
    assert obj._get_val_min(Y, X) == before / 2.
