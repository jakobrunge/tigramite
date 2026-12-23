"""Tests for vector_vars support in CausalEffects.fit_wright_effect.

1. Equivalence: with every macro variable a 1-component "vector", the vector
   code path must reproduce the scalar Wright output exactly.
2. Correctness: on a synthetic 2-component linear SCM (a contemporaneous DAG
   X -> M -> Y with vector blocks), the matrix-chain effect must equal the
   ground-truth product of coefficient blocks B_YM @ B_MX.
"""
import numpy as np
import pytest

from tigramite.causal_effects import CausalEffects
from tigramite.data_processing import DataFrame

rng = np.random.default_rng(42)


def build_scalar_chain(T=20000):
    # Scalar contemporaneous chain X(0) -> M(1) -> Y(2), plus iid noise.
    a = 0.6   # X -> M
    b = -0.9  # M -> Y
    X = rng.standard_normal(T)
    M = a * X + 0.1 * rng.standard_normal(T)
    Y = b * M + 0.1 * rng.standard_normal(T)
    data = np.column_stack([X, M, Y])
    return data, a, b


def graph_chain_3():
    # 3 macro nodes, contemporaneous DAG 0 -> 1 -> 2.
    # graph_type='dag' expects shape (N, N).
    N = 3
    graph = np.zeros((N, N), dtype='<U3')
    graph[:] = ""
    graph[0, 1] = "-->"
    graph[1, 0] = "<--"
    graph[1, 2] = "-->"
    graph[2, 1] = "<--"
    return graph


def test_scalar_equivalence():
    data, a, b = build_scalar_chain()

    # --- plain scalar dataframe (no vector_vars) ---
    df_scalar = DataFrame(data, var_names=['X', 'M', 'Y'])
    ce_s = CausalEffects(graph=graph_chain_3(), graph_type='dag',
                         X=[(0, 0)], Y=[(2, 0)], S=None, verbosity=0)
    ce_s.fit_wright_effect(dataframe=df_scalar, method='parents')
    dox = np.array([[0.0], [1.0], [2.0]])
    pred_s = ce_s.predict_wright_effect(intervention_data=dox)

    # --- same data, but declared as 1-component vector_vars ---
    vector_vars = {0: [(0, 0)], 1: [(1, 0)], 2: [(2, 0)]}
    df_vec = DataFrame(data, var_names=['X', 'M', 'Y'], vector_vars=vector_vars)
    assert df_vec.has_vector_data
    ce_v = CausalEffects(graph=graph_chain_3(), graph_type='dag',
                         X=[(0, 0)], Y=[(2, 0)], S=None, verbosity=0)
    ce_v.fit_wright_effect(dataframe=df_vec, method='parents')
    pred_v = ce_v.predict_wright_effect(intervention_data=dox)

    # Effect attribute equivalence
    print("scalar pred:", pred_s.ravel())
    print("vector pred:", pred_v.ravel())
    assert pred_s.shape == pred_v.shape, (pred_s.shape, pred_v.shape)
    assert np.allclose(pred_s, pred_v, atol=1e-9), np.abs(pred_s - pred_v).max()

    # The total effect should be ~ a*b
    true_eff = a * b
    slope = (pred_s[2, 0] - pred_s[0, 0]) / 2.0
    print("recovered slope:", slope, "true a*b:", true_eff)
    assert abs(slope - true_eff) < 0.02
    print("PASS test_scalar_equivalence")


def build_vector_chain(T=40000, dX=2, dM=3, dY=2):
    # Vector contemporaneous chain: blocks X -> M -> Y.
    # M = B_MX @ X + noise ; Y = B_YM @ M + noise.
    B_MX = rng.standard_normal((dM, dX))
    B_YM = rng.standard_normal((dY, dM))
    Xv = rng.standard_normal((T, dX))
    Mv = Xv @ B_MX.T + 0.05 * rng.standard_normal((T, dM))
    Yv = Mv @ B_YM.T + 0.05 * rng.standard_normal((T, dY))
    data = np.column_stack([Xv, Mv, Yv])  # columns: X(dX), M(dM), Y(dY)
    return data, B_MX, B_YM, dX, dM, dY


def test_vector_correctness():
    data, B_MX, B_YM, dX, dM, dY = build_vector_chain()
    # micro column layout: 0..dX-1 = X comps, next dM = M comps, next dY = Y comps
    cX = [(i, 0) for i in range(dX)]
    cM = [(dX + i, 0) for i in range(dM)]
    cY = [(dX + dM + i, 0) for i in range(dY)]
    vector_vars = {0: cX, 1: cM, 2: cY}

    df = DataFrame(data, vector_vars=vector_vars)
    assert df.has_vector_data

    ce = CausalEffects(graph=graph_chain_3(), graph_type='dag',
                       X=[(0, 0)], Y=[(2, 0)], S=None, verbosity=0)
    ce.fit_wright_effect(dataframe=df, method='parents')

    # Ground-truth total-effect block (d_Y, d_X) = B_YM @ B_MX
    true_block = B_YM @ B_MX

    # Recover the fitted (d_Y, d_X) block by differencing predictions:
    # predict at unit basis interventions on X, baseline at zero.
    base = ce.predict_wright_effect(intervention_data=np.zeros((1, dX)))  # (1, dY)
    cols = []
    for k in range(dX):
        e = np.zeros((1, dX)); e[0, k] = 1.0
        pk = ce.predict_wright_effect(intervention_data=e)  # (1, dY)
        cols.append((pk - base).ravel())
    fitted_block = np.column_stack(cols)  # (dY, dX)

    print("true block:\n", np.round(true_block, 3))
    print("fitted block:\n", np.round(fitted_block, 3))
    err = np.abs(true_block - fitted_block).max()
    print("max abs err:", err)
    assert err < 0.02, err

    # Also check the stored coeffs blocks have correct shapes
    yM = ce.coeffs[(2, 0)][(1, 0)]
    MX = ce.coeffs[(1, 0)][(0, 0)]
    assert yM.shape == (dY, dM), yM.shape
    assert MX.shape == (dM, dX), MX.shape
    print("PASS test_vector_correctness")


def test_links_coeffs_vector():
    # method='links_coeffs' with explicit block matrices
    data, B_MX, B_YM, dX, dM, dY = build_vector_chain(T=2000)
    cX = [(i, 0) for i in range(dX)]
    cM = [(dX + i, 0) for i in range(dM)]
    cY = [(dX + dM + i, 0) for i in range(dY)]
    vector_vars = {0: cX, 1: cM, 2: cY}
    df = DataFrame(data, vector_vars=vector_vars)

    ce = CausalEffects(graph=graph_chain_3(), graph_type='dag',
                       X=[(0, 0)], Y=[(2, 0)], S=None, verbosity=0)
    # links_coeffs keyed by macro var index; coeff is the block matrix.
    links = {
        0: [],
        1: [((0, 0), B_MX, None)],
        2: [((1, 0), B_YM, None)],
    }
    ce.fit_wright_effect(dataframe=df, method='links_coeffs', links_coeffs=links)
    base = ce.predict_wright_effect(intervention_data=np.zeros((1, dX)))
    cols = []
    for k in range(dX):
        e = np.zeros((1, dX)); e[0, k] = 1.0
        cols.append((ce.predict_wright_effect(intervention_data=e) - base).ravel())
    fitted_block = np.column_stack(cols)
    true_block = B_YM @ B_MX
    err = np.abs(true_block - fitted_block).max()
    print("links_coeffs max abs err:", err)
    assert err < 1e-9, err
    print("PASS test_links_coeffs_vector")


if __name__ == "__main__":
    test_scalar_equivalence()
    test_vector_correctness()
    test_links_coeffs_vector()
    print("\nALL TESTS PASSED")


def graph_chain_4():
    # 0 -> 1 -> 2 -> 3 plus a direct 0 -> 3 edge (two causal paths).
    N = 4
    g = np.zeros((N, N), dtype='<U3'); g[:] = ""
    for (a, b) in [(0, 1), (1, 2), (2, 3), (0, 3)]:
        g[a, b] = "-->"; g[b, a] = "<--"
    return g


def test_vector_two_paths_and_mediation():
    T = 60000
    dX, d1, d2, dY = 2, 2, 2, 2
    B10 = rng.standard_normal((d1, dX))
    B21 = rng.standard_normal((d2, d1))
    B32 = rng.standard_normal((dY, d2))
    B30 = rng.standard_normal((dY, dX))  # direct path
    X = rng.standard_normal((T, dX))
    V1 = X @ B10.T + 0.05 * rng.standard_normal((T, d1))
    V2 = V1 @ B21.T + 0.05 * rng.standard_normal((T, d2))
    Y = V2 @ B32.T + X @ B30.T + 0.05 * rng.standard_normal((T, dY))
    data = np.column_stack([X, V1, V2, Y])

    o = np.cumsum([0, dX, d1, d2, dY])
    vv = {0: [(i, 0) for i in range(o[0], o[1])],
          1: [(i, 0) for i in range(o[1], o[2])],
          2: [(i, 0) for i in range(o[2], o[3])],
          3: [(i, 0) for i in range(o[3], o[4])]}
    df = DataFrame(data, vector_vars=vv)

    ce = CausalEffects(graph=graph_chain_4(), graph_type='dag',
                       X=[(0, 0)], Y=[(3, 0)], S=None, verbosity=0)
    ce.fit_wright_effect(dataframe=df, method='parents')

    def recover(c):
        base = c.predict_wright_effect(intervention_data=np.zeros((1, dX)))
        cols = []
        for k in range(dX):
            e = np.zeros((1, dX)); e[0, k] = 1.0
            cols.append((c.predict_wright_effect(intervention_data=e) - base).ravel())
        return np.column_stack(cols)

    total_true = B32 @ B21 @ B10 + B30
    total_fit = recover(ce)
    err_total = np.abs(total_true - total_fit).max()
    print("total max abs err:", err_total)
    assert err_total < 0.03, err_total

    # Mediated-only effect through node 1 (the indirect path) should match
    # B32 @ B21 @ B10 (the direct 0->3 edge is excluded).
    ce_med = CausalEffects(graph=graph_chain_4(), graph_type='dag',
                           X=[(0, 0)], Y=[(3, 0)], S=None, verbosity=0)
    ce_med.fit_wright_effect(dataframe=df, method='parents', mediation=[(1, 0)])
    med_true = B32 @ B21 @ B10
    med_fit = recover(ce_med)
    err_med = np.abs(med_true - med_fit).max()
    print("mediated max abs err:", err_med)
    assert err_med < 0.03, err_med
    print("PASS test_vector_two_paths_and_mediation")


if __name__ == "__main__":
    test_vector_two_paths_and_mediation()


# ---------------------------------------------------------------------------
# Multivariate X in two ways: a vector-valued node of X, several nodes in X,
# and both together. Linear SCM with lags and a vector mediator:
#   Z (2) confounder, X (2), M (2), W (1), Y (2)
#   X_t = 0.4 X_{t-1} + Z-part,  M_t = D X_{t-1},  W_t = 0.5 Z1_t,
#   Y_t = A X_t + C M_t + B W_t + 0.5 Z1_t.
# ---------------------------------------------------------------------------
A_MV = np.array([[1.0, -0.5], [0.3, 0.8]])
C_MV = np.array([[0.5, 0.2], [-0.4, 0.6]])
D_MV = np.array([[0.7, 0.0], [0.5, -0.3]])
B_MV = np.array([0.7, -0.4])
VV_MV = {0: [(0, 0), (1, 0)], 1: [(2, 0), (3, 0)], 2: [(4, 0), (5, 0)],
         3: [(6, 0)], 4: [(7, 0), (8, 0)]}


def build_multivariate(T=5000, seed=1):
    rng_here = np.random.default_rng(seed)
    d = np.zeros((T, 9))
    for t in range(1, T):
        e = rng_here.normal(size=9)
        d[t, 0:2] = 0.5 * d[t - 1, 0:2] + e[0:2]
        d[t, 2:4] = (0.4 * d[t - 1, 2:4]
                     + np.array([0.6, -0.6]) * d[t, 0] + e[2:4])
        d[t, 4:6] = D_MV @ d[t - 1, 2:4] + e[4:6]
        d[t, 6] = 0.5 * d[t, 1] + e[6]
        d[t, 7:9] = (A_MV @ d[t, 2:4] + C_MV @ d[t, 4:6] + B_MV * d[t, 6]
                     + 0.5 * d[t, 1] + e[7:9])
    return DataFrame(d, vector_vars=VV_MV)


def graph_multivariate():
    g = np.zeros((5, 5, 2), dtype='<U3')
    for i, j in [(0, 1), (0, 3), (0, 4), (1, 4), (2, 4), (3, 4)]:
        g[i, j, 0] = '-->'
        g[j, i, 0] = '<--'
    g[1, 2, 1] = '-->'
    g[0, 0, 1] = '-->'
    g[1, 1, 1] = '-->'
    return g


LINKS_MV = {
    0: [((0, -1), 0.5 * np.eye(2), None)],
    1: [((1, -1), 0.4 * np.eye(2), None),
        ((0, 0), np.array([[0.6, 0.0], [-0.6, 0.0]]), None)],
    2: [((1, -1), D_MV, None)],
    3: [((0, 0), np.array([[0.0, 0.5]]), None)],
    4: [((1, 0), A_MV, None), ((2, 0), C_MV, None),
        ((3, 0), B_MV.reshape(2, 1), None),
        ((0, 0), np.array([[0.0, 0.5], [0.0, 0.5]]), None)]}


@pytest.fixture(scope='module')
def multivariate_dataframe():
    return build_multivariate()


x_mv = np.array([[1.0, 2.0], [-0.5, 1.0]])
xx_mv = np.array([[1.0, 2.0, -1.0, 0.5]])
xw_mv = np.array([[1.0, 2.0, 3.0]])

MULTIVARIATE_CASES = {
    # name: (X, Y, mediation, S, intervention, true effect)
    'vector X': ([(1, 0)], [(4, 0)], None, None, x_mv, x_mv @ A_MV.T),
    'lagged vector X': ([(1, -1)], [(4, 0)], None, None, x_mv,
                        x_mv @ (C_MV @ D_MV + 0.4 * A_MV).T),
    'mediation through M': ([(1, -1)], [(4, 0)], [(2, 0)], None, x_mv,
                            x_mv @ (C_MV @ D_MV).T),
    'direct': ([(1, 0)], [(4, 0)], 'direct', None, x_mv, x_mv @ A_MV.T),
    'X at two lags': ([(1, 0), (1, -1)], [(4, 0)], None, None, xx_mv,
                      xx_mv[:, :2] @ A_MV.T
                      + xx_mv[:, 2:] @ (C_MV @ D_MV).T),
    'vector X and scalar node': ([(1, 0), (3, 0)], [(4, 0)], None, None,
                                 xw_mv, xw_mv[:, :2] @ A_MV.T
                                 + np.outer(xw_mv[:, 2], B_MV)),
    'several Y': ([(1, -1)], [(2, 0), (4, 0)], None, None, x_mv[:1],
                  np.hstack([x_mv[:1] @ D_MV.T,
                             x_mv[:1] @ (C_MV @ D_MV + 0.4 * A_MV).T])),
    'with conditions S': ([(1, 0), (3, 0)], [(4, 0)], None, [(0, -1)],
                          xw_mv, xw_mv[:, :2] @ A_MV.T
                          + np.outer(xw_mv[:, 2], B_MV)),
}


@pytest.mark.parametrize('method', ['parents', 'optimal', 'links_coeffs'])
@pytest.mark.parametrize('case', list(MULTIVARIATE_CASES))
def test_wright_multivariate_x(multivariate_dataframe, case, method):
    X, Y, mediation, S, interv, true = MULTIVARIATE_CASES[case]
    ce = CausalEffects(graph_multivariate(), graph_type='stationary_dag',
                       X=X, Y=Y, S=S)
    ce.fit_wright_effect(multivariate_dataframe, mediation=mediation,
                         method=method,
                         links_coeffs=LINKS_MV if method == 'links_coeffs'
                         else None)
    est = (ce.predict_wright_effect(interv)
           - ce.predict_wright_effect(np.zeros_like(interv)))
    assert est.shape == true.shape
    np.testing.assert_allclose(est, true, atol=0.15 if method != 'links_coeffs'
                               else 1e-12)


def test_wright_multivariate_bootstrap(multivariate_dataframe):
    ce = CausalEffects(graph_multivariate(), graph_type='stationary_dag',
                       X=[(1, 0), (3, 0)], Y=[(4, 0)])
    ce.fit_bootstrap_of('fit_wright_effect',
                        {'dataframe': multivariate_dataframe},
                        boot_samples=5, seed=1)
    conf = ce.predict_bootstrap_of('predict_wright_effect',
                                   {'intervention_data': xw_mv})
    multivariate_dataframe.bootstrap = None
    assert conf.shape == (2, 1, 2)
    true = xw_mv[:, :2] @ A_MV.T + np.outer(xw_mv[:, 2], B_MV)
    assert np.all(conf[0] - 0.2 <= true) and np.all(true <= conf[1] + 0.2)


def test_wright_shared_components_raise(multivariate_dataframe):
    # W shares component 3 with X: the parents of Y share a component.
    vv = dict(VV_MV)
    vv[3] = [(6, 0), (3, 0)]
    df = DataFrame(multivariate_dataframe.values[0], vector_vars=vv)
    ce = CausalEffects(graph_multivariate(), graph_type='stationary_dag',
                       X=[(1, 0)], Y=[(4, 0)])
    with pytest.raises(ValueError, match="must not share components"):
        ce.fit_wright_effect(df, method='parents')


def test_links_coeffs_shapes_are_checked():
    """A coefficient of the wrong shape was broadcast silently (a scalar
    between vector variables acted as c * ones, a row was copied to all
    components). Now it raises; the (d_j, d_i) matrix gives A @ x."""
    import re
    data = np.random.default_rng(0).standard_normal((300, 4))
    df = DataFrame(data, vector_vars={0: [(0, 0), (1, 0)],
                                      1: [(2, 0), (3, 0)]})
    graph = np.array([['', '-->'], ['<--', '']], dtype='<U3')
    x = np.array([[1.0, 2.0]])

    def effect(coeff):
        ce = CausalEffects(graph, graph_type='dag', X=[(0, 0)], Y=[(1, 0)])
        ce.fit_wright_effect(df, method='links_coeffs', links_coeffs={
            0: [], 1: [((0, 0), coeff, None)]})
        return (ce.predict_wright_effect(x)
                - ce.predict_wright_effect(np.zeros_like(x)))

    A = np.array([[1.0, 2.0], [0.0, 1.0]])
    np.testing.assert_allclose(effect(A), x @ A.T)
    for bad in (0.5, np.ones((1, 2)), np.ones((3, 2)), np.ones((2, 3))):
        with pytest.raises(ValueError, match=re.escape(
                'must be an array of shape (d_1, d_0) = (2, 2)')):
            effect(bad)
