"""Tests for vector_vars in CausalMediation (natural direct effect).

Linear SCM with vector-valued Z (confounder), X, M (mediator) and Y. With
linear fits, the NDE equals the OLS coefficient block of X in the
regression of Y on X, M and Z, applied to the change of X.
"""
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from tigramite.causal_mediation import (
    CausalMediation,
    FitProvider_Continuous_Default,
    FitSetup,
)
from tigramite.data_processing import DataFrame

LINEAR = FitSetup(fit_map=FitProvider_Continuous_Default(
    lambda x, y: LinearRegression().fit(x, y)))
D_XY = np.array([[0.6, 0.0], [-0.4, 0.3]])  # direct effect, y = x @ D_XY


def make_data(T=2000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(T, 2))
    x = z @ np.array([[0.5, 0.2], [-0.3, 0.4]]) + rng.normal(size=(T, 2))
    m = x @ np.array([[0.8, -0.5], [0.2, 0.6]]) + rng.normal(size=(T, 2))
    y = (x @ D_XY + m @ np.array([[0.5, 0.1], [0.4, -0.2]])
         + z @ np.array([[0.3, 0.3], [0.0, 0.5]]) + rng.normal(size=(T, 2)))
    return np.column_stack([z, x, m, y])  # columns: z 0-1, x 2-3, m 4-5, y 6-7


def graph(n, links):
    g = np.zeros((n, n, 1), dtype='<U3')
    for i, j in links:
        g[i, j, 0] = '-->'
        g[j, i, 0] = '<--'
    return g


# Nodes Z, X, M, Y with two components each
VV = {0: [(0, 0), (1, 0)], 1: [(2, 0), (3, 0)], 2: [(4, 0), (5, 0)],
      3: [(6, 0), (7, 0)]}
G = graph(4, [(0, 1), (1, 2), (2, 3), (1, 3), (0, 3)])


@pytest.fixture(scope='module')
def data():
    return make_data()


def fit(data, graph_, vector_vars, X, Y, preprocessing=True):
    cm = CausalMediation(graph_, graph_type='stationary_dag', X=[X], Y=[Y])
    estimator = cm.fit_natural_direct_effect(
        DataFrame(data, vector_vars=vector_vars), mixed_data_estimator=LINEAR,
        enable_dataframe_based_preprocessing=preprocessing)
    return cm, estimator


@pytest.mark.parametrize('preprocessing', [True, False])
def test_vector_x_m_z_y(data, preprocessing):
    cm, _ = fit(data, G, VV, (1, 0), (3, 0), preprocessing)
    change_from, change_to = np.array([0.0, 0.0]), np.array([1.0, 2.0])
    nde = cm.predict_natural_direct_effect(change_from, change_to)
    assert nde.shape == (2,)
    reg = LinearRegression().fit(data[:, [2, 3, 4, 5, 0, 1]], data[:, 6:8])
    np.testing.assert_allclose(nde, (change_to - change_from) @ reg.coef_[:, :2].T,
                               atol=1e-5)  # float32 without preprocessing
    np.testing.assert_allclose(nde, (change_to - change_from) @ D_XY, atol=0.2)


@pytest.mark.parametrize('preprocessing', [True, False])
def test_vector_mediator_and_adjustment_equal_scalar_nodes(data, preprocessing):
    # Vector-valued M and Z versus the same components as scalar nodes
    vv = {0: [(0, 0), (1, 0)], 1: [(2, 0)], 2: [(3, 0)], 3: [(4, 0), (5, 0)],
          4: [(6, 0)], 5: [(7, 0)]}
    g_vector = graph(6, [(0, 1), (0, 2), (0, 4), (0, 5), (1, 3), (2, 3),
                         (1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (3, 5)])
    g_scalar = graph(8, [(a, b) for a in [0, 1] for b in [2, 3, 6, 7]]
                     + [(a, b) for a in [2, 3] for b in [4, 5, 6, 7]]
                     + [(a, b) for a in [4, 5] for b in [6, 7]])
    cm_vector, _ = fit(data, g_vector, vv, (1, 0), (4, 0), preprocessing)
    cm_scalar, _ = fit(data, g_scalar, None, (2, 0), (6, 0), preprocessing)
    np.testing.assert_allclose(cm_vector.predict_natural_direct_effect(0.0, 1.0),
                               cm_scalar.predict_natural_direct_effect(0.0, 1.0),
                               rtol=0, atol=1e-5)


def test_smoothed_vector_y(data):
    vv = {0: [(0, 0), (1, 0)], 1: [(2, 0)], 2: [(3, 0)], 3: [(4, 0), (5, 0)],
          4: [(6, 0), (7, 0)]}
    g = graph(5, [(0, 1), (0, 2), (0, 4), (1, 3), (2, 3), (1, 4), (2, 4),
                  (3, 4)])
    cm, _ = fit(data, g, vv, (1, 0), (4, 0))
    _, nde = cm.predict_natural_direct_effect_function(
        -1, 1, steps=20, smoothing_gaussian_sigma_in_steps=2,
        normalize_by_delta=True)
    assert nde.shape == (21, 2)
    np.testing.assert_allclose(nde.mean(axis=0), D_XY[0], atol=0.15)


def test_errors(data):
    cm, _ = fit(data, G, VV, (1, 0), (3, 0))
    with pytest.raises(ValueError, match="2 component"):
        cm.predict_natural_direct_effect(0.0, 1.0)
    with pytest.raises(NotImplementedError, match="scalar X"):
        cm.predict_natural_direct_effect_function(-1, 1)
    vv = dict(VV)
    vv[0] = [(0, 0), (4, 0)]  # Z shares a component with M
    with pytest.raises(ValueError, match="must not share components"):
        fit(data, G, vv, (1, 0), (3, 0))


def test_names(data, capsys):
    for preprocessing in [True, False]:
        _, estimator = fit(data, G, VV, (1, 0), (3, 0), preprocessing)
        estimator.PrintInfo()
    out = capsys.readouterr().out
    assert "Source[1 at lag 0]" in out
    assert "effect of 1 on 3" in out
