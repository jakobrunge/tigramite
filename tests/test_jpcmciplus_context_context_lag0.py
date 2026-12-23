"""Regression test for issue #503.

If two observed context nodes are adjacent at lag 0 after step 1 of J-PCMCI+
and a dummy node is present, ``add_found_context_link_assumptions`` used to
write '-->' in both directions of the pair, so ``_set_link_assumptions``
raised "Inconsistent link assumptions" inside ``discover_dummy_system_links``.
"""
import numpy as np
import pytest

from tigramite.jpcmciplus import JPCMCIplus
from tigramite.independence_tests.oracle_conditional_independence import OracleCI
from test_jpcmciplus_calculations import _do_dummy_projection
from tigramite.toymodels import structural_causal_processes as toys
import tigramite.data_processing as pp


def lin_f(x):
    return x


def _setup(T=20, nb_domains=5):
    # system 0,1,2 ; time context 3,4 with 3 -> 4 at lag 0 ; space context 5
    links = {0: [((0, -1), .3, lin_f), ((3, -1), .6, lin_f)],
             1: [((1, -1), .4, lin_f), ((4, 0), .4, lin_f)],
             2: [((2, -1), .3, lin_f), ((1, -1), -.5, lin_f), ((5, 0), .6, lin_f)],
             3: [((3, -1), .5, lin_f)],
             4: [((4, -1), .5, lin_f), ((3, 0), .7, lin_f)],
             5: []}
    ncl = {0: 'system', 1: 'system', 2: 'system',
           3: 'time_context', 4: 'time_context', 5: 'space_context'}
    tdi, sdi = 6, 7
    projected = _do_dummy_projection(links, ncl, [3, 4, 5], tdi, sdi)
    # The projection drops context-context links; the oracle must still
    # report the lag-0 context-context dependence so it survives step 1.
    oracle_links = {k: list(v) for k, v in projected.items()}
    oracle_links[4].append(((3, 0), .7, lin_f))

    rng = np.random.default_rng(0)
    data = {d: np.hstack((rng.standard_normal((T, 6)), np.identity(T),
                          np.eye(nb_domains)[[d] * T]))
            for d in range(nb_domains)}
    vector_vars = {i: [(i, 0)] for i in range(6)}
    vector_vars[tdi] = [(i, 0) for i in range(6, 6 + T)]
    vector_vars[sdi] = [(i, 0) for i in range(6 + T, 6 + T + nb_domains)]
    dataframe = pp.DataFrame(data=data, vector_vars=vector_vars,
                             analysis_mode='multiple')
    node_classification = dict(ncl)
    node_classification[tdi] = 'time_dummy'
    node_classification[sdi] = 'space_dummy'
    true_graph = toys.links_to_graph(projected, tau_max=1)
    return dataframe, oracle_links, node_classification, true_graph


@pytest.mark.parametrize('reset_lagged_links', [False, True])
@pytest.mark.parametrize('contemp_collider_rule', ['majority', 'none', 'conservative'])
def test_lag0_context_context_link_with_dummy(contemp_collider_rule, reset_lagged_links):
    dataframe, oracle_links, nc, true_graph = _setup()
    jpcmci = JPCMCIplus(dataframe=dataframe, cond_ind_test=OracleCI(links=oracle_links),
                        node_classification=nc, verbosity=0)
    # With the 'none' collider rule the default conflict_resolution='automatic'
    # falls back to marking conflicts (True) and warns.
    run = lambda: jpcmci.run_jpcmciplus(tau_min=0, tau_max=1, pc_alpha=0.01,
                                        contemp_collider_rule=contemp_collider_rule,
                                        reset_lagged_links=reset_lagged_links)
    if contemp_collider_rule == 'none':
        with pytest.warns(UserWarning, match="falling back"):
            results = run()
    else:
        results = run()
    # The lag-0 context-context adjacency really was found in step 1 ...
    assert (3, 0) in jpcmci.observed_context_parents[4]
    assert (4, 0) in jpcmci.observed_context_parents[3]
    # ... and the final graph equals the dummy-projected truth.
    np.testing.assert_equal(results['graph'], true_graph)


def test_add_found_context_link_assumptions_consistent():
    dataframe, oracle_links, nc, _ = _setup()
    jpcmci = JPCMCIplus(dataframe=dataframe, cond_ind_test=OracleCI(links=oracle_links),
                        node_classification=nc, verbosity=0)
    jpcmci.observed_context_parents = {i: [] for i in range(8)}
    jpcmci.observed_context_parents[3] = [(4, 0), (3, -1)]
    jpcmci.observed_context_parents[4] = [(3, 0), (4, -1)]
    jpcmci.observed_context_parents[1] = [(4, 0)]
    la = jpcmci.add_found_context_link_assumptions(
        {j: {} for j in range(8)}, tau_max=1)
    assert la[3][(4, 0)] == 'o-o' and la[4][(3, 0)] == 'o-o'
    # lagged context and context-system entries are untouched
    assert la[3][(3, -1)] == '-->' and la[4][(4, -1)] == '-->'
    assert la[1][(4, 0)] == '-->'
    # passes the consistency check
    jpcmci._set_link_assumptions(la, 0, 1)
