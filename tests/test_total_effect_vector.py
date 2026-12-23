"""Tests for vector_vars in CausalEffects.fit_total_effect.

X can be multivariate in two ways: a node of X is a vector-valued variable,
or X has several nodes. Both ways also work together. The data come from a
linear SCM with known effects:

    Z (2 components) -> X (2), W (1), Y (2);  X -> Y;  W -> Y.
"""
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from tigramite.causal_effects import CausalEffects
from tigramite.data_processing import DataFrame

A = np.array([[1.0, -0.5], [0.3, 0.8]])  # X -> Y
B = np.array([0.7, -0.4])                # W -> Y
VECTOR_VARS = {0: [(0, 0), (1, 0)], 1: [(2, 0), (3, 0)],
               2: [(4, 0)], 3: [(5, 0), (6, 0)]}


def make_data(T=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.zeros((T, 7))
    for t in range(1, T):
        e = rng.normal(size=7)
        d[t, 0:2] = 0.5 * d[t - 1, 0:2] + e[0:2]
        d[t, 2:4] = (0.4 * d[t - 1, 2:4]
                     + np.array([0.6, -0.6]) * d[t, 0] + e[2:4])
        d[t, 4] = 0.5 * d[t, 1] + e[4]
        d[t, 5:7] = (A @ d[t, 2:4] + B * d[t, 4]
                     + 0.5 * d[t, 1] + e[5:7])
    return d


def make_graph():
    g = np.zeros((4, 4, 2), dtype='<U3')
    for i, j in [(0, 1), (0, 2), (0, 3), (1, 3), (2, 3)]:
        g[i, j, 0] = '-->'
        g[j, i, 0] = '<--'
    g[0, 0, 1] = '-->'
    g[1, 1, 1] = '-->'
    return g


@pytest.fixture(scope='module')
def dataframe():
    return DataFrame(make_data(), vector_vars=VECTOR_VARS)


def effect(dataframe, X, Y, interv, S=None, cond=None, fit_kwargs=None,
           **pred_kwargs):
    ce = CausalEffects(make_graph(), graph_type='stationary_dag',
                       X=X, Y=Y, S=S)
    ce.fit_total_effect(dataframe, LinearRegression(), **(fit_kwargs or {}))
    zero = np.zeros_like(interv)
    return (ce.predict_total_effect(interv, conditions_data=cond,
                                    **pred_kwargs)
            - ce.predict_total_effect(zero, conditions_data=cond,
                                      **pred_kwargs))


def test_vector_x(dataframe):
    x = np.array([[1.0, 2.0], [-1.0, 0.5]])
    est = effect(dataframe, [(1, 0)], [(3, 0)], x)
    assert est.shape == (2, 2)
    np.testing.assert_allclose(est, x @ A.T, atol=0.15)


def test_vector_x_and_second_node(dataframe):
    xw = np.array([[1.0, 2.0, 3.0]])
    true = xw[:, :2] @ A.T + np.outer(xw[:, 2], B)
    est = effect(dataframe, [(1, 0), (2, 0)], [(3, 0)], xw)
    np.testing.assert_allclose(est, true, atol=0.15)
    # Soft interventions and a data transform give the same linear effect
    np.testing.assert_allclose(
        effect(dataframe, [(1, 0), (2, 0)], [(3, 0)], xw,
               intervention_type='soft'), true, atol=0.15)
    np.testing.assert_allclose(
        effect(dataframe, [(1, 0), (2, 0)], [(3, 0)], xw,
               fit_kwargs={'data_transform': StandardScaler()},
               transform_interventions_and_prediction=True),
        true, atol=0.15)


def test_vector_x_and_vector_conditions(dataframe):
    # Conditions S = Z(t-1) with two components: conditions_data has one
    # column per component. Linear model: same as the unconditional effect.
    xw = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, -1.0]])
    s = np.array([[0.5, -0.5], [1.0, 1.0]])
    true = xw[:, :2] @ A.T + np.outer(xw[:, 2], B)
    est = effect(dataframe, [(1, 0), (2, 0)], [(3, 0)], xw,
                 S=[(0, -1)], cond=s)
    np.testing.assert_allclose(est, true, atol=0.2)
    with pytest.raises(ValueError, match="len\\(S\\)"):
        effect(dataframe, [(1, 0), (2, 0)], [(3, 0)], xw,
               S=[(0, -1)], cond=s[:, :1])


def test_wrong_intervention_width(dataframe):
    with pytest.raises(ValueError, match="len\\(X\\)"):
        effect(dataframe, [(1, 0), (2, 0)], [(3, 0)], np.ones((1, 2)))


def test_bootstrap_vector_x(dataframe):
    xw = np.array([[1.0, 2.0, 3.0]])
    ce = CausalEffects(make_graph(), graph_type='stationary_dag',
                       X=[(1, 0), (2, 0)], Y=[(3, 0)])
    ce.fit_bootstrap_of('fit_total_effect',
                        {'dataframe': dataframe,
                         'estimator': LinearRegression()},
                        boot_samples=5, seed=1)
    conf = ce.predict_bootstrap_of('predict_total_effect',
                                   {'intervention_data': xw})
    assert conf.shape == (2, 1, 2)
    dataframe.bootstrap = None


def test_shared_components_raise():
    # Node 1 and node 2 share component 2: X = [1, 2] would give three
    # columns in the data but four in intervention_data.
    d = make_data(T=500)
    vv = {0: [(0, 0), (1, 0)], 1: [(2, 0), (3, 0)], 2: [(2, 0), (4, 0)],
          3: [(5, 0), (6, 0)]}
    df = DataFrame(d, vector_vars=vv)
    with pytest.raises(ValueError, match="must not share components"):
        effect(df, [(1, 0), (2, 0)], [(3, 0)], np.ones((1, 4)))


def test_y_shares_component_with_x_raises():
    vv = dict(VECTOR_VARS)
    vv[3] = [(5, 0), (3, 0)]   # Y has component 3 of X
    df = DataFrame(make_data(T=500), vector_vars=vv)
    for fit in ['fit_total_effect', 'fit_wright_effect']:
        ce = CausalEffects(make_graph(), graph_type='stationary_dag',
                           X=[(1, 0)], Y=[(3, 0)])
        args = {'estimator': LinearRegression()} if fit == 'fit_total_effect' else {}
        with pytest.raises(ValueError, match="in Y also belongs to node"):
            getattr(ce, fit)(df, **args)


def test_adjustment_set_component_dropped_warns():
    # W shares component 3 with X; W is in the adjustment set
    vv = dict(VECTOR_VARS)
    vv[2] = [(4, 0), (3, 0)]
    df = DataFrame(make_data(T=500), vector_vars=vv)
    ce = CausalEffects(make_graph(), graph_type='stationary_dag',
                       X=[(1, 0)], Y=[(3, 0)])
    with pytest.warns(UserWarning, match="left out of the adjustment set"):
        ce.fit_total_effect(df, LinearRegression())
    assert ce.predict_total_effect(np.ones((1, 2))).shape == (1, 2)


def test_intervention_layout_and_builder(dataframe):
    ce = CausalEffects(make_graph(), graph_type='stationary_dag',
                       X=[(2, 0), (1, 0)], Y=[(3, 0)], S=[(0, -1)])
    assert ce.get_intervention_layout(dataframe) == [
        ((2, 0), (4, 0)), ((1, 0), (2, 0)), ((1, 0), (3, 0))]
    assert ce.get_intervention_layout(dataframe, nodes='S') == [
        ((0, -1), (0, -1)), ((0, -1), (1, -1))]
    assert ce.get_intervention_layout(dataframe, nodes='Y') == [
        ((3, 0), (5, 0)), ((3, 0), (6, 0))]
    with pytest.raises(ValueError, match="fit the model first"):
        ce.get_intervention_layout()

    np.testing.assert_array_equal(
        ce.build_intervention_data({(2, 0): 3.0, (1, 0): [1.0, 2.0]},
                                   dataframe), [[3.0, 1.0, 2.0]])
    # several interventions; a single one is repeated
    np.testing.assert_array_equal(
        ce.build_intervention_data({(2, 0): [0.0, 1.0],
                                    (1, 0): [1.0, 2.0]}, dataframe),
        [[0.0, 1.0, 2.0], [1.0, 1.0, 2.0]])
    np.testing.assert_array_equal(
        ce.build_intervention_data({(2, 0): 1.0,
                                    (1, 0): [[1.0, 2.0], [3.0, 4.0]]},
                                   dataframe),
        [[1.0, 1.0, 2.0], [1.0, 3.0, 4.0]])
    with pytest.raises(ValueError, match="as keys"):
        ce.build_intervention_data({(2, 0): 1.0}, dataframe)
    with pytest.raises(ValueError, match="2 component"):
        ce.build_intervention_data({(2, 0): 1.0, (1, 0): [1.0, 2.0, 3.0]},
                                   dataframe)
    with pytest.raises(ValueError, match="interventions"):
        ce.build_intervention_data({(2, 0): [1.0, 2.0, 3.0],
                                    (1, 0): [[1.0, 2.0], [3.0, 4.0]]},
                                   dataframe)

    # Built arrays give the true effect
    ce.fit_total_effect(dataframe, LinearRegression())
    x = ce.build_intervention_data({(2, 0): 3.0, (1, 0): [1.0, 2.0]})
    s = ce.build_intervention_data({(0, -1): [0.5, -0.5]}, nodes='S')
    est = (ce.predict_total_effect(x, conditions_data=s)
           - ce.predict_total_effect(0 * x, conditions_data=s))
    np.testing.assert_allclose(est, [3.0 * B + A @ [1.0, 2.0]], atol=0.2)
