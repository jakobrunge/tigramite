"""Tests for the validity check of adjustment sets, the order in time series
graph plots, and contexts in the transient of the toy model."""
import numpy as np
import pytest

import tigramite.data_processing as pp


def _dag(N, edges):
    graph = np.full((N, N), '', dtype='<U3')
    for (i, j) in edges:
        graph[i, j] = '-->'
        graph[j, i] = '<--'
    return graph


# Validity of adjustment sets

def test_validity_rejects_forbidden_nodes():
    """X -> M -> Y, X -> Y, Y -> D: a set with the mediator or with a
    descendant of Y was accepted (effect 0.5 instead of 1.5)."""
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LinearRegression
    from tigramite.causal_effects import CausalEffects
    X, M, Y, D = 0, 1, 2, 3
    effects = CausalEffects(_dag(4, [(X, M), (M, Y), (X, Y), (Y, D)]),
                            graph_type='dag', X=[(X, 0)], Y=[(Y, 0)])
    assert effects._check_validity([])
    for invalid in ([(M, 0)], [(D, 0)], [(M, 0), (D, 0)]):
        assert not effects._check_validity(invalid)
    data = np.random.default_rng(0).standard_normal((200, 4))
    with pytest.raises(ValueError, match="not valid"):
        effects.fit_total_effect(dataframe=pp.DataFrame(data),
                                 estimator=LinearRegression(),
                                 adjustment_set=[(M, 0)])
    # still possible on request
    effects.fit_total_effect(dataframe=pp.DataFrame(data),
                             estimator=LinearRegression(),
                             adjustment_set=[(M, 0)],
                             ignore_identifiability=True)


def test_validity_takes_conditions_into_account():
    """A -> X, A -> S, B -> S, B -> Y, X -> Y with condition S: the path
    X <- A -> S <- B -> Y is open given S, so the empty set is not valid."""
    from tigramite.causal_effects import CausalEffects
    X, Y, S, A, B = 0, 1, 2, 3, 4
    graph = _dag(5, [(A, X), (A, S), (B, S), (B, Y), (X, Y)])
    effects = CausalEffects(graph, graph_type='dag', X=[(X, 0)], Y=[(Y, 0)],
                            S=[(S, 0)])
    assert not effects._check_validity([])
    assert effects._check_validity([(A, 0)])
    assert effects._check_validity([(B, 0)])
    assert effects._check_validity(effects.get_optimal_set())
    # without the condition the empty set is valid
    effects = CausalEffects(graph, graph_type='dag', X=[(X, 0)], Y=[(Y, 0)])
    assert effects._check_validity([])


def test_validity_without_causal_path():
    """Without a causal path from X to Y there are no forbidden nodes: a
    child of Y that is not connected to X is a valid adjustment set."""
    from tigramite.causal_effects import CausalEffects
    effects = CausalEffects(_dag(3, [(1, 2)]), graph_type='dag',
                            X=[(0, 0)], Y=[(1, 0)])
    assert effects.no_causal_path
    assert effects._check_validity([(2, 0)])
    # X -> D <- Y: conditioning on the collider opens a path
    effects = CausalEffects(_dag(3, [(0, 2), (1, 2)]), graph_type='dag',
                            X=[(0, 0)], Y=[(1, 0)])
    assert not effects._check_validity([(2, 0)])


# order in time series graph plots

def _rows_from_top(ax, names):
    labels = [(text.get_position()[1], text.get_text()) for text in ax.texts
              if text.get_text() in names]
    return [name for _, name in sorted(labels, reverse=True)]


@pytest.mark.parametrize("order, expected", [
    (None, ['A', 'B', 'C']),
    ([2, 0, 1], ['C', 'A', 'B']),
    ([1, 0, 2], ['B', 'A', 'C']),
])
def test_time_series_graph_order(order, expected):
    """order[k] is the variable in row k from the top. The inverse
    permutation was applied ([2, 0, 1] gave B, C, A)."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from tigramite import plotting as tp
    graph = np.zeros((3, 3, 2), dtype='<U3')
    graph[0, 1, 1] = '-->'
    names = ['A', 'B', 'C']
    fig, ax = plt.subplots()
    tp.plot_time_series_graph(graph, var_names=names, order=order,
                              fig_ax=(fig, ax))
    assert _rows_from_top(ax, names) == expected
    # the link A(t-1) --> B(t) starts in the row of A and ends in that of B
    fig2, ax2 = plt.subplots()
    tp.plot_mediation_time_series_graph(
        path_node_array=np.zeros(3), tsg_path_val_matrix=np.zeros((6, 6)),
        var_names=names, order=order, fig_ax=(fig2, ax2))
    assert _rows_from_top(ax2, names) == expected
    plt.close('all')


# Contexts in the transient of structural_causal_process_ensemble

def lin(x):
    return x


from tigramite.toymodels import structural_causal_processes as toys  # noqa: E402

def test_context_ensemble_contexts_act_during_transient():
    """The system variables start in the state that belongs to their spatial
    context: before, the contexts were noise during the transient and an
    autocorrelated system variable approached its level only slowly."""
    zero = lambda T: np.zeros(T)
    context = lambda T: 3. + np.random.default_rng(1).standard_normal(T)
    links = {0: [((0, -1), 0.9, lin), ((1, -1), 1., lin)], 1: []}
    nodes = {0: 'system', 1: 'space_context'}
    data, _ = toys.structural_causal_process_ensemble(
        realizations=3, ensemble_seed=1, node_classification=nodes,
        links=links, T=200, noises=[zero, context])
    for m in range(3):
        level = 10. * data[m, 0, 1]
        assert np.ptp(data[m, :, 1]) == 0
        assert abs(data[m, 0, 0] - level) < 0.05 * level
        np.testing.assert_allclose(
            data[m, 1:, 0], 0.9 * data[m, :-1, 0] + data[m, :-1, 1], rtol=1e-4)
    assert len(np.unique(np.round(data[:, 0, 0], 3))) == 3


def test_context_ensemble_intervention_and_no_transient():
    links = {0: [((0, -1), 0.5, lin), ((1, -1), 1., lin)], 1: [],
             2: [((2, -1), 0.5, lin)]}
    nodes = {0: 'system', 1: 'space_context', 2: 'time_context'}
    data, _ = toys.structural_causal_process_ensemble(
        realizations=2, ensemble_seed=3, node_classification=nodes,
        links=links, T=50, intervention={0: np.full(50, 2.)},
        transient_fraction=0.)
    # without transient the first max_lag time steps are not generated
    assert np.all(data[:, 1:, 0] == 2.)
    assert np.all(np.ptp(data[:, :, 1], axis=1) == 0)
    np.testing.assert_array_equal(data[0, :, 2], data[1, :, 2])
    with pytest.raises(ValueError, match="length T"):
        toys.structural_causal_process_ensemble(
            realizations=2, ensemble_seed=3, node_classification=nodes,
            links=links, T=50, intervention={0: np.full(40, 2.)})


