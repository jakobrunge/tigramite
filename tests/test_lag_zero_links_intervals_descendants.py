"""Tests for lag-zero links of PCMCI, FullCI and BivCI, Fisher z confidence
intervals, and nodes of Y that are not descendants of X in CausalEffects."""
import warnings

import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.pcmci import PCMCI, BivCI, FullCI
from tigramite.independence_tests.parcorr import ParCorr


def _autocorrelated_pair(seed, T=150):
    """X strongly autocorrelated, X_t -> Y_t. BivCI conditions only on the
    past of the target, so the two tests of the pair differ."""
    rng = np.random.default_rng(seed)
    x = np.zeros(T)
    y = np.zeros(T)
    noise = rng.standard_normal((T, 2))
    for t in range(1, T):
        x[t] = 0.9 * x[t - 1] + noise[t, 0]
        y[t] = 0.1 * y[t - 1] + 0.25 * x[t] + noise[t, 1]
    return pp.DataFrame(np.column_stack([x, y]))


@pytest.mark.parametrize("seed", [1, 2, 4, 5, 8])
def test_bivci_lag_zero_link_needs_both_tests(seed):
    """The graph was thresholded before the p-values were symmetrized: if
    only one of the two tests of a contemporaneous pair was significant, the
    graph had a directed link although the returned p-value was above
    alpha_level (these seeds)."""
    results = BivCI(_autocorrelated_pair(seed), ParCorr()).run_bivci(
        tau_max=1, alpha_level=0.01)
    graph, p_matrix = results['graph'], results['p_matrix']
    assert p_matrix[0, 1, 0] == p_matrix[1, 0, 0] > 0.01
    assert graph[0, 1, 0] == '' and graph[1, 0, 0] == ''


@pytest.mark.parametrize("cls, method, kwargs", [
    (BivCI, 'run_bivci', {}),
    (FullCI, 'run_fullci', {}),
    (PCMCI, 'run_pcmci', {'pc_alpha': 0.2}),
    (PCMCI, 'run_pcmci', {'pc_alpha': 0.2, 'max_conds_px': 0}),
])
def test_lag_zero_links_agree_with_p_matrix(cls, method, kwargs):
    """Contemporaneous links are unoriented and present exactly if the
    returned p-value is significant."""
    for seed in range(15):
        results = getattr(cls(_autocorrelated_pair(seed), ParCorr()), method)(
            tau_max=1, alpha_level=0.01, **kwargs)
        graph, p_matrix = results['graph'], results['p_matrix']
        assert graph[0, 1, 0] in ('', 'o-o')
        assert graph[0, 1, 0] == graph[1, 0, 0]
        assert (graph[0, 1, 0] == 'o-o') == (p_matrix[0, 1, 0] <= 0.01)
        # lagged links are thresholded as before
        np.testing.assert_array_equal(graph[:, :, 1] == '-->',
                                      p_matrix[:, :, 1] <= 0.01)


def test_lag_zero_direction_from_link_assumptions_kept():
    link_assumptions = {0: {(0, -1): '-?>', (1, 0): '<?-'},
                        1: {(1, -1): '-?>', (0, -1): '-?>', (0, 0): '-?>'}}
    results = BivCI(_autocorrelated_pair(0), ParCorr()).run_bivci(
        tau_max=1, alpha_level=0.01, link_assumptions=link_assumptions)
    assert results['graph'][0, 1, 0] == '-->'
    assert results['graph'][1, 0, 0] == '<--'


# Fisher z confidence intervals of ParCorr and RobustParCorr

def test_parcorr_analytic_confidence_fisher_z():
    from scipy import stats
    test = ParCorr()
    df = 96                     # T = 100, one condition: T - dim
    lower, upper = test.get_analytic_confidence(value=0.6, df=df, conf_lev=0.9)
    half_width = stats.norm.ppf(0.95) / np.sqrt(df - 1)
    assert lower == pytest.approx(np.tanh(np.arctanh(0.6) - half_width))
    assert upper == pytest.approx(np.tanh(np.arctanh(0.6) + half_width))
    # antisymmetric in the value, inside [-1, 1], degenerate cases
    lower_neg, upper_neg = test.get_analytic_confidence(-0.6, df, 0.9)
    assert (lower_neg, upper_neg) == pytest.approx((-upper, -lower))
    assert test.get_analytic_confidence(1., df, 0.9) == (1., 1.)
    assert test.get_analytic_confidence(-1., df, 0.9) == (-1., -1.)
    assert test.get_analytic_confidence(0.3, 1, 0.9) == (-1., 1.)


def test_robust_parcorr_uses_the_same_interval():
    from tigramite.independence_tests.robust_parcorr import RobustParCorr
    assert (RobustParCorr().get_analytic_confidence(0.4, 50, 0.9)
            == ParCorr().get_analytic_confidence(0.4, 50, 0.9))


@pytest.mark.parametrize("rho", [0., 0.9])
def test_parcorr_analytic_confidence_coverage(rho):
    """The former interval (a shifted t distribution) covered the true value
    of a partial correlation of 0.9 much less often than its nominal
    level."""
    rng = np.random.default_rng(11)
    T, repetitions = 100, 300
    covered = 0
    for _ in range(repetitions):
        z = rng.standard_normal(T)
        noise_x = rng.standard_normal(T)
        x = z + noise_x
        y = (z + rho / np.sqrt(1. - rho**2) * noise_x
             + rng.standard_normal(T))
        test = ParCorr(confidence='analytic', conf_lev=0.9)
        test.set_dataframe(pp.DataFrame(np.column_stack([x, y, z])))
        lower, upper = test.get_confidence(X=[(0, 0)], Y=[(1, 0)],
                                           Z=[(2, 0)])
        covered += lower <= rho <= upper
    assert 0.85 <= covered / repetitions <= 0.95


# Nodes of Y that are not descendants of X

def _dag(N, edges):
    graph = np.full((N, N), '', dtype='<U3')
    for (i, j) in edges:
        graph[i, j] = '-->'
        graph[j, i] = '<--'
    return graph


def test_non_descendants_of_x_removed_from_y():
    """C -> X, C -> W, Y1 -> W, W -> Y2, X -> Y2 with Y = (Y1, Y2). With Y1
    in Y, W was a forbidden node (a descendant of Y1), the optimal set was
    empty and the effect on Y2 was estimated as 1.0 instead of 0.5."""
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LinearRegression
    from tigramite.causal_effects import CausalEffects
    X, Y1, Y2, W, C = 0, 1, 2, 3, 4
    graph = _dag(5, [(C, X), (C, W), (Y1, W), (W, Y2), (X, Y2)])
    with pytest.warns(UserWarning, match="not descendants of X"):
        effects = CausalEffects(graph, graph_type='dag', X=[(X, 0)],
                                Y=[(Y1, 0), (Y2, 0)])
    assert effects.listY == [(Y2, 0)] and effects.Y == {(Y2, 0)}
    optimal_set = effects.get_optimal_set()
    assert optimal_set == [(W, 0)]
    assert effects._check_validity(optimal_set)

    rng = np.random.default_rng(1)
    T = 20000
    data = rng.standard_normal((T, 5))
    data[:, X] += data[:, C]
    data[:, W] += data[:, C] + data[:, Y1]
    data[:, Y2] += data[:, W] + 0.5 * data[:, X]
    effects.fit_total_effect(dataframe=pp.DataFrame(data),
                             estimator=LinearRegression())
    effect = (effects.predict_total_effect(np.array([[1.]]))
              - effects.predict_total_effect(np.array([[0.]])))
    # one value per intervention: only Y2 is left
    assert np.size(effect) == 1
    assert float(np.squeeze(effect)) == pytest.approx(0.5, abs=0.03)


def test_y_kept_if_all_nodes_are_descendants_or_none():
    from tigramite.causal_effects import CausalEffects
    # X -> Y1 -> Y2: no warning, Y unchanged
    graph = _dag(3, [(0, 1), (1, 2)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        effects = CausalEffects(graph, graph_type='dag', X=[(0, 0)],
                                Y=[(1, 0), (2, 0)])
    assert effects.listY == [(1, 0), (2, 0)]
    # Y -> X: no causal path, Y is kept and no warning is raised
    graph = _dag(2, [(1, 0)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        effects = CausalEffects(graph, graph_type='dag', X=[(0, 0)],
                                Y=[(1, 0)])
    assert effects.listY == [(1, 0)] and effects.no_causal_path


def test_non_descendants_removed_in_time_series_graph():
    """Stationary DAG X_{t-1} -> Y_t, Z autocorrelated only: Z_t is not a
    descendant of X_{t-1}."""
    from tigramite.causal_effects import CausalEffects
    graph = np.zeros((3, 3, 2), dtype='<U3')
    graph[0, 1, 1] = '-->'
    graph[2, 2, 1] = '-->'
    with pytest.warns(UserWarning, match="not descendants of X"):
        effects = CausalEffects(graph, graph_type='stationary_dag',
                                X=[(0, -1)], Y=[(1, 0), (2, 0)])
    assert effects.listY == [(1, 0)]
