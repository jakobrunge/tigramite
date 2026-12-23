"""LPCMCI with background knowledge (link_assumptions, tau_min) and a
d-separation oracle: no edge mark may contradict the true ancestral
relations.

A pair that is non-adjacent by 'link_assumptions' or 'tau_min' is never
tested and has no separating set. Rules ER-00-a and ER-00-b oriented
colliders over such pairs without the tests that justify the orientation
while the links of the triple are not yet confirmed."""
import copy

import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.independence_tests.oracle_conditional_independence import OracleCI
from tigramite.lpcmci import LPCMCI


def nonlin(x):
    return 2. * x


def _oracle_graph(structure, observed, tau_max, **kwargs):
    """Graph of LPCMCI with a d-separation oracle for the process with the
    parents structure = {j: [(i, -tau), ...]}, of which the variables in
    observed are observed."""
    links = {j: [(parent, 1., nonlin) for parent in structure[j]]
             for j in structure}
    oracle = OracleCI(links=links, observed_vars=observed,
                      tau_max=tau_max + 1)
    dataframe = pp.DataFrame(
        np.random.RandomState(0).randn(30, len(observed)))
    return LPCMCI(dataframe, oracle).run_lpcmci(
        tau_max=tau_max, **kwargs)['graph']


def _is_ancestor(structure, node_a, node_b):
    """Is node_a = (i, lag_i) an ancestor of node_b = (j, lag_j) in the time
    series graph?"""
    seen, stack = set(), [node_b]
    while stack:
        (j, lag_j) = stack.pop()
        for (i, lag) in structure[j]:
            node = (i, lag_j + lag)
            if node == node_a:
                return True
            # Parents before node_a cannot have node_a as an ancestor
            if node[1] >= node_a[1] and node not in seen:
                seen.add(node)
                stack.append(node)
    return False


def _wrong_marks(graph, structure, observed):
    """Edge marks of the graph that contradict the ancestral relations."""
    wrong = []
    for i, j, tau in zip(*np.where(graph != '')):
        if tau == 0 and i >= j:
            continue
        link = graph[i, j, tau]
        node_a, node_b = (observed[i], -int(tau)), (observed[j], 0)
        a_anc_b = _is_ancestor(structure, node_a, node_b)
        b_anc_a = _is_ancestor(structure, node_b, node_a)
        if ((link[0] == '-' and not a_anc_b) or (link[0] == '<' and a_anc_b)
                or (link[2] == '-' and not b_anc_a)
                or (link[2] == '>' and b_anc_a) or 'x' in link):
            wrong.append(((int(i), int(j), int(tau)), str(link)))
    return wrong


def _as_dict(graph):
    return {(int(i), int(j), int(tau)): str(graph[i, j, tau])
            for i, j, tau in zip(*np.where(graph != ''))
            if tau > 0 or i < j}


# Observed: 0 = C, 1 = V, 2 = X, 3 = Y, 4 = W, 5 = Q; latent: 6, 7.
# X(t-1) and Y(t) are not adjacent in the MAG (they are separated by
# C(t-2) and V(t-2)), but no subset of the adjacencies of Y(t) separates
# them.
MODEL_A = {0: [(6, 0), (7, 0)], 1: [(7, 0)], 2: [(0, -1), (1, -1)],
           3: [(6, -2), (5, -1)], 4: [(2, -1), (0, -2), (1, -2)],
           5: [], 6: [], 7: []}
OBSERVED_A = [0, 1, 2, 3, 4, 5]

MODEL_B = {0: [(0, -1)], 1: [(1, -1), (0, -1), (3, -1), (0, -2)],
           2: [(2, -1), (1, -2)], 3: [(3, -1), (2, -2)]}
OBSERVED_B = [0, 1, 2, 3]
# True assumptions for MODEL_B together with tau_min = 1
ASSUMPTIONS_B = {
    0: {(0, -1): 'o?>', (0, -2): '', (1, -1): 'o?>', (1, -2): '',
        (2, -2): '', (3, -1): 'o?>', (3, -2): '<?>'},
    1: {(0, -2): 'o->', (1, -1): 'o->', (2, -1): '<?>', (3, -1): 'o->',
        (3, -2): '', (0, -1): 'o?>'},
    2: {(0, -1): '', (0, -2): '', (1, -1): '<?>', (2, -1): 'o?>',
        (2, -2): 'o?>', (3, -1): 'o?>', (3, -2): '<?>', (1, -2): 'o?>'},
    3: {(0, -1): '<?>', (0, -2): '', (1, -1): '', (1, -2): 'o?>',
        (3, -1): '-->', (3, -2): '-?>', (2, -2): 'o?>'}}


def test_pair_absent_by_link_assumptions():
    """Y(t) and W(t) are declared non-adjacent (true). The triple
    Y(t) *-> X(t-1) o-> W(t) was oriented as a collider although X(t-1) is a
    cause of W(t): X(t-1) <-> W(t)."""
    tau_max = 2
    n = len(OBSERVED_A)
    link_assumptions = {
        j: {(i, -tau): ('o?o' if tau == 0 else 'o?>')
            for i in range(n) for tau in range(tau_max + 1)
            if not (tau == 0 and i == j)} for j in range(n)}
    # All of the following is true in the model
    link_assumptions[4][(3, 0)] = ''
    link_assumptions[3][(4, 0)] = ''
    link_assumptions[4][(0, -2)] = '-?>'
    link_assumptions[4][(1, -2)] = '-?>'
    link_assumptions[3][(2, -1)] = '<?>'
    graph = _oracle_graph(MODEL_A, OBSERVED_A, tau_max,
                          link_assumptions=copy.deepcopy(link_assumptions))
    assert graph[2, 4, 1] == 'o->'
    assert _wrong_marks(graph, MODEL_A, OBSERVED_A) == []
    # The link between X(t-1) and Y(t), which is not in the MAG, is removed
    assert graph[2, 3, 1] == ''


def test_pairs_absent_by_tau_min_and_link_assumptions():
    """With tau_min = 1 no contemporaneous pair is tested. X0(t-1) --> X1(t)
    of the model came out as X0(t-1) <-> X1(t)."""
    graph = _oracle_graph(MODEL_B, OBSERVED_B, tau_max=2, tau_min=1,
                          link_assumptions=copy.deepcopy(ASSUMPTIONS_B))
    assert graph[0, 1, 1] == 'o->'
    assert _wrong_marks(graph, MODEL_B, OBSERVED_B) == []
    assert _as_dict(graph) == {
        (0, 0, 1): '-->', (0, 1, 1): 'o->', (0, 1, 2): 'o->',
        (1, 1, 1): '-->', (1, 2, 2): 'o->', (2, 2, 1): '-->',
        (2, 3, 2): 'o->', (3, 1, 1): '-->', (3, 3, 1): '-->'}


@pytest.mark.parametrize("structure, observed, kwargs, expected", [
    (MODEL_A, OBSERVED_A, {},
     {(0, 1, 0): '<-o', (0, 2, 1): '-->', (0, 3, 2): '<->',
      (0, 4, 2): '-->', (1, 2, 1): 'o->', (1, 4, 2): '-->',
      (2, 4, 1): 'o->', (5, 3, 1): 'o->'}),
    (MODEL_B, OBSERVED_B, {},
     {(0, 0, 1): '-->', (0, 1, 1): 'o->', (0, 1, 2): '-->',
      (1, 1, 1): '-->', (1, 2, 2): 'o->', (2, 2, 1): '-->',
      (2, 3, 2): 'o->', (3, 1, 1): '-->', (3, 3, 1): '-->'}),
    (MODEL_B, OBSERVED_B, {'tau_min': 1},
     {(0, 0, 1): '-->', (0, 1, 1): 'o->', (0, 1, 2): '-->',
      (1, 1, 1): '-->', (1, 2, 2): 'o->', (2, 2, 1): '-->',
      (2, 3, 2): 'o->', (3, 1, 1): '-->', (3, 3, 1): '-->'}),
])
def test_runs_without_link_assumptions_unchanged(structure, observed, kwargs,
                                                 expected):
    """Reference graphs of the code before the change. Without
    link_assumptions and tau_min every non-adjacent pair has a separating
    set, so the rules are applied as before."""
    graph = _oracle_graph(structure, observed, tau_max=2, **kwargs)
    assert _as_dict(graph) == expected
    assert _wrong_marks(graph, structure, observed) == []
