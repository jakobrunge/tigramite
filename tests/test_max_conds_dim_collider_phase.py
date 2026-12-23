"""max_conds_dim also limits the subsets that the collider rules 'majority'
and 'conservative' test in PCMCI+, J-PCMCI+ and the PC algorithm."""
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.pcmciplus import PCMCIplus
from tigramite.pcalg import PCalg
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.oracle_conditional_independence import OracleCI


class RecordingParCorr(ParCorr):
    """ParCorr that records the conditions of every test. The discovery
    classes work on a copy of the test, which is read from the method
    object afterwards."""

    def __init__(self, **kwargs):
        ParCorr.__init__(self, **kwargs)
        self.conditions = []

    def run_test(self, X, Y, Z=None, **kwargs):
        self.conditions.append(list(Z) if Z is not None else [])
        return ParCorr.run_test(self, X, Y, Z=Z, **kwargs)


def _dense_data(T=300, N=6, seed=2):
    """A common contemporaneous driver gives a dense lag-zero skeleton."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((T, N))
    common = rng.standard_normal(T)
    for t in range(1, T):
        data[t] += 0.4 * data[t - 1] + 0.7 * common[t]
    return pp.DataFrame(data)


@pytest.mark.parametrize("rule", ['majority', 'conservative'])
def test_pc_algorithm_collider_phase_respects_max_conds_dim(rule):
    """With max_conds_dim=1 the collider phase tested subsets of up to six
    adjacencies (2192 instead of 516 tests in this example)."""
    pcalg = PCalg(_dense_data(), RecordingParCorr())
    pcalg.run_pcalg(tau_max=1, pc_alpha=0.05, max_conds_dim=1,
                    contemp_collider_rule=rule, conflict_resolution=True)
    assert max(len(Z) for Z in pcalg.cond_ind_test.conditions) == 1
    unlimited = PCalg(_dense_data(), RecordingParCorr())
    unlimited.run_pcalg(tau_max=1, pc_alpha=0.05,
                        contemp_collider_rule=rule, conflict_resolution=True)
    assert max(len(Z) for Z in unlimited.cond_ind_test.conditions) > 1


@pytest.mark.parametrize("rule", ['majority', 'conservative'])
def test_pcmciplus_collider_phase_respects_max_conds_dim(rule):
    """In PCMCI+ the limit is on the contemporaneous conditions; the lagged
    parents are added to them."""
    pcmciplus = PCMCIplus(_dense_data(), RecordingParCorr())
    pcmciplus.run_pcmciplus(tau_max=1, pc_alpha=0.05, max_conds_dim=1,
                            contemp_collider_rule=rule,
                            conflict_resolution=True)
    contemporaneous = [sum(1 for (_, lag) in Z if lag == 0)
                       for Z in pcmciplus.cond_ind_test.conditions]
    assert max(contemporaneous) == 1


@pytest.mark.parametrize("cls, method, kwargs", [
    (PCMCIplus, 'run_pcmciplus', {'tau_max': 1}),
    (PCalg, 'run_pcalg', {'tau_max': 1}),
])
def test_default_is_unchanged(cls, method, kwargs):
    """Without a limit all subsets are tested, as with a limit that is
    larger than the number of adjacencies."""
    results = [getattr(cls(_dense_data(), ParCorr()), method)(
        pc_alpha=0.05, max_conds_dim=limit, **kwargs)
        for limit in (None, 100)]
    for key in ('graph', 'p_matrix', 'val_matrix'):
        np.testing.assert_array_equal(results[0][key], results[1][key])


def test_collider_found_with_limit_and_oracle():
    """X0 -> X2 <- X1 at lag zero: with an oracle the collider is found
    with max_conds_dim=1, and the chain X0 -> X1 -> X2 stays unoriented."""
    def lin(x):
        return x
    dataframe = pp.DataFrame(np.random.default_rng(0).standard_normal((50, 3)))
    collider = {0: [], 1: [], 2: [((0, 0), 0.5, lin), ((1, 0), 0.5, lin)]}
    graph = PCMCIplus(dataframe, OracleCI(links=collider)).run_pcmciplus(
        tau_max=1, max_conds_dim=1)['graph']
    assert graph[0, 2, 0] == '-->' and graph[1, 2, 0] == '-->'
    assert graph[0, 1, 0] == ''
    chain = {0: [], 1: [((0, 0), 0.5, lin)], 2: [((1, 0), 0.5, lin)]}
    graph = PCMCIplus(dataframe, OracleCI(links=chain)).run_pcmciplus(
        tau_max=1, max_conds_dim=1)['graph']
    assert graph[0, 1, 0] == 'o-o' and graph[1, 2, 0] == 'o-o'
    assert graph[0, 2, 0] == ''


@pytest.mark.parametrize("rule", ['majority', 'conservative'])
def test_jpcmciplus_with_limit_and_oracle(rule):
    """J-PCMCI+ passes the limit on to its collider phase and finds the
    true graph of a context model with an oracle."""
    from tigramite.jpcmciplus import JPCMCIplus
    from test_jpcmciplus_context_context_lag0 import _setup
    dataframe, oracle_links, node_classification, true_graph = _setup()
    jpcmciplus = JPCMCIplus(dataframe=dataframe,
                            cond_ind_test=OracleCI(links=oracle_links),
                            node_classification=node_classification)
    graph = jpcmciplus.run_jpcmciplus(
        tau_min=0, tau_max=1, pc_alpha=0.01, max_conds_dim=1,
        contemp_collider_rule=rule)['graph']
    np.testing.assert_array_equal(graph, true_graph)
