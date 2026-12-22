"""Meek's rule R4 in the rule orientation phase of the PC-type methods.

R4: i_t o-o j_t, i_t o-o k_t, k_t --> l_t --> j_t, i_t adjacent to l_t and
k_t -/- j_t  =>  i_t --> j_t. It is needed to complete the orientations
implied by contemporaneous directions fixed in link_assumptions; without such
background knowledge it never fires.
"""
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.pcmciplus import PCMCIplus
from tigramite.independence_tests.oracle_conditional_independence import OracleCI
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.toymodels import structural_causal_processes as toys


def lin(x):
    return x


# True contemporaneous DAG i -> k, i -> l, i -> j, k -> l, l -> j. It has no
# unshielded collider, so without background knowledge all links stay
# unoriented. Fixing k -> l and l -> j implies i -> j (j -> i would force
# l -> i and k -> i, i.e. the new collider k -> i <- j), which only R4 derives.
I, J, K, L = 0, 1, 2, 3
LINKS = {I: [], J: [((I, 0), 0.5, lin), ((L, 0), 0.5, lin)],
         K: [((I, 0), 0.5, lin)], L: [((I, 0), 0.5, lin), ((K, 0), 0.5, lin)]}


def _assumptions(fixed):
    la = {v: {(w, 0): 'o?o' for w in range(4) if w != v} for v in range(4)}
    for (src, head) in fixed:
        la[head][(src, 0)] = '-->'
        la[src][(head, 0)] = '<--'
    return la


def _oracle_graph(fixed, conflict_resolution, links=LINKS):
    pcmci = PCMCIplus(dataframe=pp.DataFrame(np.random.randn(50, 4)),
                      cond_ind_test=OracleCI(links=links, tau_max=0),
                      verbosity=0)
    res = pcmci.run_pcmciplus(
        tau_min=0, tau_max=0, pc_alpha=0.01,
        conflict_resolution=conflict_resolution,
        link_assumptions=_assumptions(fixed) if fixed else None)
    return res['graph'][:, :, 0]


@pytest.mark.parametrize("conflict_resolution", [True, False, 'automatic'])
def test_r4_orients_with_background_knowledge(conflict_resolution):
    graph = _oracle_graph([(K, L), (L, J)], conflict_resolution)
    assert graph[I, J] == '-->' and graph[J, I] == '<--'
    # the fixed directions are kept, and i - k, i - l stay unoriented
    # (both directions occur in the equivalence class)
    assert graph[K, L] == '-->' and graph[L, J] == '-->'
    assert graph[I, K] == 'o-o' and graph[I, L] == 'o-o'


@pytest.mark.parametrize("conflict_resolution", [True, 'automatic'])
def test_no_orientation_without_background_knowledge(conflict_resolution):
    graph = _oracle_graph([], conflict_resolution)
    for a, b in ((I, J), (I, K), (I, L), (K, L), (L, J)):
        assert graph[a, b] == 'o-o'


def _r4_graph(j_k_adjacent=False):
    """Hand-built graph with the R4 configuration on i o-o j."""
    graph = np.full((4, 4, 1), '', dtype='<U3')
    for a, b in ((I, J), (I, K), (I, L)):
        graph[a, b, 0] = graph[b, a, 0] = 'o-o'
    for (a, b) in ((K, L), (L, J)):
        graph[a, b, 0], graph[b, a, 0] = '-->', '<--'
    if j_k_adjacent:
        graph[J, K, 0] = graph[K, J, 0] = 'o-o'
    return graph


def _engine():
    return PCMCIplus(dataframe=pp.DataFrame(np.random.randn(50, 4)),
                     cond_ind_test=ParCorr(), verbosity=0)


def test_find_chains_rule4():
    chains = _engine()._find_chains_rule4(_r4_graph())
    assert chains == [((I, 0), J, K, L)]


def test_rule4_requires_k_j_nonadjacent():
    """With k and j adjacent, i o-o j need not be oriented i --> j."""
    assert _engine()._find_chains_rule4(_r4_graph(j_k_adjacent=True)) == []


def test_rule4_skips_ambiguous_noncollider():
    """R4 needs k o-o i o-o j to be a non-collider; if this unshielded
    triple is ambiguous (majority or conservative rule), R4 does not fire."""
    engine = _engine()
    for ambiguous in ([((K, 0), I, J)], [((J, 0), I, K)]):
        assert engine._find_chains_rule4(_r4_graph(), ambiguous) == []


@pytest.mark.parametrize("seed", range(10))
def test_rule4_inert_without_background_knowledge(seed):
    """Without link_assumptions, R4 changes no PCMCI+ result: running the rule
    phase with and without it on the same inputs gives the same graph."""
    links, noises = toys.generate_structural_causal_process(
        N=6, L=8, contemp_fraction=0.6, max_lag=1, seed=seed,
        noise_seed=seed)
    if not toys.check_stationarity(links):
        pytest.skip("non-stationary model")
    data, _ = toys.structural_causal_process(links, T=200, noises=noises,
                                             seed=seed)
    for conflict_resolution in (True, 'automatic'):
        graphs = []
        for with_r4 in (True, False):
            pcmci = PCMCIplus(dataframe=pp.DataFrame(data),
                              cond_ind_test=ParCorr(), verbosity=0)
            if not with_r4:
                pcmci._find_chains_rule4 = lambda graph, ambiguous=(): []
            graphs.append(pcmci.run_pcmciplus(
                tau_max=1, pc_alpha=0.05,
                conflict_resolution=conflict_resolution)['graph'])
        np.testing.assert_array_equal(graphs[0], graphs[1])
