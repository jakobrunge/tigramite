"""Meek's rule R3 and ambiguous triples.

R3: i_t o-o k_t --> j_t, i_t o-o l_t --> j_t, i_t o-o j_t and k_t -/- l_t
=>  i_t --> j_t. It relies on the unshielded triple k_t o-o i_t o-o l_t being
a non-collider. If this triple is ambiguous (majority or conservative
collider rule), R3 must not fire, as in the conservative PC algorithm. The
rule phase previously checked the shielded triples (i, k, j) and (i, l, j),
which are never ambiguous.
"""
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.pcmciplus import PCMCIplus
from tigramite.independence_tests.parcorr import ParCorr

I, J, K, L = 0, 1, 2, 3


def _r3_graph():
    graph = np.full((4, 4, 1), '', dtype='<U3')
    for a, b in ((I, J), (I, K), (I, L)):
        graph[a, b, 0] = graph[b, a, 0] = 'o-o'
    for a in (K, L):
        graph[a, J, 0], graph[J, a, 0] = '-->', '<--'
    return graph


def _engine():
    return PCMCIplus(dataframe=pp.DataFrame(np.random.randn(50, 4)),
                     cond_ind_test=ParCorr(), verbosity=0)


# The middle triple k_t o-o i_t o-o l_t in both orders, and the shielded
# triples that were checked before
MIDDLE = ([((K, 0), I, L)], [((L, 0), I, K)])
SHIELDED = [((I, 0), K, J), ((I, 0), L, J)]


def test_find_chains_rule3():
    engine = _engine()
    assert len(engine._find_chains_rule3(_r3_graph())) > 0
    for ambiguous in MIDDLE:
        assert engine._find_chains_rule3(_r3_graph(), ambiguous) == []


@pytest.mark.parametrize("conflict_resolution", [True, False])
def test_rule_phase_skips_r3_over_ambiguous_middle_triple(conflict_resolution):
    engine = _engine()
    graph = engine._pcalg_rules_timeseries(
        graph=_r3_graph(), ambiguous_triples=[],
        conflict_resolution=conflict_resolution)
    assert graph[I, J, 0] == '-->' and graph[J, I, 0] == '<--'
    for ambiguous in MIDDLE:
        graph = engine._pcalg_rules_timeseries(
            graph=_r3_graph(), ambiguous_triples=ambiguous,
            conflict_resolution=conflict_resolution)
        assert graph[I, J, 0] == 'o-o' and graph[J, I, 0] == 'o-o'
    # ambiguity of the shielded triples does not matter
    graph = engine._pcalg_rules_timeseries(
        graph=_r3_graph(), ambiguous_triples=SHIELDED,
        conflict_resolution=conflict_resolution)
    assert graph[I, J, 0] == '-->'


def test_automatic_rule_phase_skips_r3_over_ambiguous_middle_triple():
    engine = _engine()
    reliability = {(K, J): 0.5, (L, J): 0.5}
    graph = engine._pcalg_rules_timeseries_automatic(
        graph=_r3_graph(), ambiguous_triples=[],
        link_reliability=reliability)
    assert graph[I, J, 0] == '-->' and graph[J, I, 0] == '<--'
    for ambiguous in MIDDLE:
        graph = engine._pcalg_rules_timeseries_automatic(
            graph=_r3_graph(), ambiguous_triples=ambiguous,
            link_reliability=reliability)
        assert graph[I, J, 0] == 'o-o' and graph[J, I, 0] == 'o-o'
