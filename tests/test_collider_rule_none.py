"""contemp_collider_rule='none': pairs that were never tested (PCMCI+, PC
algorithm) and the separating sets of all steps of J-PCMCI+."""
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.independence_tests.oracle_conditional_independence import OracleCI
from tigramite.pcmciplus import PCMCIplus
from tigramite.pcalg import PCalg
from tigramite.jpcmciplus import JPCMCIplus


def _assumptions(N, tau_max, absent):
    """All links allowed except the pairs in absent, given as (i, j, tau)."""
    link_assumptions = {
        j: {(i, -tau): ('o?o' if tau == 0 else '-?>')
            for i in range(N) for tau in range(tau_max + 1)
            if not (i == j and tau == 0)}
        for j in range(N)}
    for (i, j, tau) in absent:
        link_assumptions[j].pop((i, -tau))
        if tau == 0:
            link_assumptions[i].pop((j, 0))
    return link_assumptions


def _run(method, links, tau_max, rule, link_assumptions=None,
         conflict_resolution=True):
    N = len(links)
    dataframe = pp.DataFrame(np.zeros((50, N)))
    oracle = OracleCI(links=links, tau_max=tau_max)
    kwargs = dict(tau_max=tau_max, pc_alpha=0.01, contemp_collider_rule=rule,
                  conflict_resolution=conflict_resolution,
                  link_assumptions=link_assumptions)
    if method == 'pcmciplus':
        return PCMCIplus(dataframe, oracle).run_pcmciplus(**kwargs)
    return PCalg(dataframe, oracle).run_pcalg(**kwargs)


@pytest.mark.parametrize("method", ['pcmciplus', 'pcalg'])
@pytest.mark.parametrize("conflict_resolution", [True, False])
def test_no_collider_over_pair_declared_absent(method, conflict_resolution):
    """Chain X0 -> X1 -> X2 at lag zero, with the (true) assumption that
    there is no link between X0 and X2. The pair was never tested, its empty
    entry in sepsets was taken for a separating set without X1, and the
    false collider X0 --> X1 <-- X2 was oriented."""
    links = {0: [], 1: [(0, 0)], 2: [(1, 0)]}
    results = _run(method, links, 0, 'none',
                   link_assumptions=_assumptions(3, 0, [(0, 2, 0)]),
                   conflict_resolution=conflict_resolution)
    graph = results['graph']
    assert graph[0, 1, 0] == 'o-o' and graph[1, 2, 0] == 'o-o'
    assert graph[0, 2, 0] == ''
    assert ((0, 0), 1, 2) in results['ambiguous_triples']
    # without the assumption the pair is tested and separated by X1
    graph = _run(method, links, 0, 'none',
                 conflict_resolution=conflict_resolution)['graph']
    assert graph[0, 1, 0] == 'o-o' and graph[1, 2, 0] == 'o-o'


@pytest.mark.parametrize("links, description", [
    ({0: [], 1: [(0, -1), (2, 0)], 2: []}, 'collider'),
    ({0: [], 1: [(0, -1)], 2: [(1, 0)]}, 'chain'),
])
def test_lagged_pair_declared_absent_is_left_unoriented(links, description):
    """X0(t-1) -> X1(t) and a contemporaneous link between X1 and X2, with
    the assumption that X0(t-1) and X2(t) are not adjacent. Whether X1 is a
    collider is not known without a test: the link stays unoriented, both
    if the truth is a collider and if it is a chain (where a collider was
    oriented, and rule R1 would orient X1 --> X2 if the triple were only
    skipped)."""
    results = _run('pcmciplus', links, 1, 'none',
                   link_assumptions=_assumptions(3, 1, [(0, 2, 1)]))
    graph = results['graph']
    assert graph[0, 1, 1] == '-->'
    assert graph[1, 2, 0] == 'o-o' and graph[2, 1, 0] == 'o-o'


def test_lagged_pair_removed_in_pc1_phase_still_orients_collider():
    """A lagged pair that the PC1 phase of PCMCI+ removes was tested and
    separated by lagged conditions: X0(t-1) --> X1(t) <-- X2(t) is oriented
    as before."""
    links = {0: [], 1: [(0, -1), (2, 0)], 2: []}
    graph = _run('pcmciplus', links, 1, 'none')['graph']
    assert graph[2, 1, 0] == '-->' and graph[1, 2, 0] == '<--'


@pytest.mark.parametrize("rule", ['majority', 'conservative'])
@pytest.mark.parametrize("method", ['pcmciplus', 'pcalg'])
def test_other_rules_test_the_pair_themselves(method, rule):
    """The majority and conservative rules run their own tests and are not
    changed: they find that X1 separates X0 and X2."""
    links = {0: [], 1: [(0, 0)], 2: [(1, 0)]}
    results = _run(method, links, 0, rule,
                   link_assumptions=_assumptions(3, 0, [(0, 2, 0)]))
    graph = results['graph']
    assert graph[0, 1, 0] == 'o-o' and graph[1, 2, 0] == 'o-o'
    assert results['ambiguous_triples'] == []


@pytest.mark.parametrize("rule", ['none', 'majority', 'conservative'])
def test_jpcmciplus_uses_separating_sets_of_the_context_step(rule):
    """Space context C -> X0 -> X1 at lag zero. C and X1 are separated by X0
    in the context step. The collider phase got the separating sets of the
    system step only, in which this pair is not tested, and rule 'none'
    oriented the collider C --> X0 <-- X1."""
    links = {0: [(2, 0)], 1: [(0, 0)], 2: []}
    node_classification = {0: 'system', 1: 'system', 2: 'space_context'}
    dataframe = pp.DataFrame(np.random.default_rng(0).standard_normal((50, 3)))
    results = JPCMCIplus(
        dataframe=dataframe, cond_ind_test=OracleCI(links=links, tau_max=1),
        node_classification=node_classification).run_jpcmciplus(
            tau_max=1, pc_alpha=0.01, contemp_collider_rule=rule,
            conflict_resolution=True)
    graph = results['graph']
    assert graph[2, 0, 0] == '-->'
    assert graph[0, 1, 0] == '-->' and graph[1, 0, 0] == '<--'
    assert graph[2, 1, 0] == ''
    assert (0, 0) in results['sepsets'][((2, 0), 1)]
