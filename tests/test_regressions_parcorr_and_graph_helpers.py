"""Regression tests for get_graph_from_pmatrix, write_csv, ParCorrMult,
ParCorrWLS, the non-additive toy model, knn dependence measures, Graphs and
CausalEffects with hidden variables or stationary graphs, and the graph to
dict helpers."""
import os
import tempfile

import numpy as np
import pytest

from tigramite.data_processing import DataFrame
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.parcorr_mult import ParCorrMult
from tigramite.pcmci import PCMCI
from tigramite import plotting as tp
from tigramite.toymodels import non_additive


def _pcmci(N=3, T=50, seed=0):
    rng = np.random.default_rng(seed)
    return PCMCI(dataframe=DataFrame(rng.standard_normal((T, N))),
                 cond_ind_test=ParCorr(), verbosity=0)


def test_get_graph_from_pmatrix_respects_link_assumptions():
    """Links declared absent in link_assumptions must not appear in the graph
    even if their p-value is below alpha_level. Before the fix the mask was
    applied with ``==`` (a no-op comparison) instead of an assignment, so
    link_assumptions were silently ignored."""
    pcmci = _pcmci(N=3)
    tau_max = 1
    # All p-values significant
    p_matrix = np.full((3, 3, tau_max + 1), 0.001)
    # Only 0 --> 1 at lag 1 is allowed; all other links are absent
    link_assumptions = {0: {}, 1: {(0, -1): '-->'}, 2: {}}
    graph = pcmci.get_graph_from_pmatrix(p_matrix=p_matrix, alpha_level=0.05,
                                         tau_min=0, tau_max=tau_max,
                                         link_assumptions=link_assumptions)
    assert graph[0, 1, 1] == '-->'
    present = list(zip(*np.where(graph != '')))
    assert present == [(0, 1, 1)], present


def test_get_graph_from_pmatrix_does_not_mutate_input():
    pcmci = _pcmci(N=3)
    p_matrix = np.full((3, 3, 2), 0.001)
    p_before = p_matrix.copy()
    pcmci.get_graph_from_pmatrix(p_matrix=p_matrix, alpha_level=0.05,
                                 tau_min=0, tau_max=1,
                                 link_assumptions={0: {}, 1: {}, 2: {}})
    assert np.array_equal(p_matrix, p_before)


def test_get_graph_from_pmatrix_without_link_assumptions_unchanged():
    pcmci = _pcmci(N=2)
    p_matrix = np.array([[[0.5, 0.01], [0.001, 0.2]],
                         [[0.001, 0.9], [0.5, 0.04]]])
    graph = pcmci.get_graph_from_pmatrix(p_matrix=p_matrix, alpha_level=0.05,
                                         tau_min=0, tau_max=1)
    expected_bool = p_matrix <= 0.05
    assert np.array_equal(graph != '', expected_bool)


def test_write_csv_without_val_matrix():
    """write_csv(val_matrix=None) raised NameError ('false' undefined)."""
    graph = np.zeros((2, 2, 2), dtype='<U3')
    graph[0, 1, 1] = '-->'
    graph[1, 0, 1] = '<--'
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, 'links.csv')
        tp.write_csv(graph, save_name=fname, val_matrix=None)
        with open(fname) as f:
            lines = [l.strip() for l in f.readlines()]
    assert lines[0] == 'Variable i,Variable j,Time lag of i,Link type i --- j'
    assert lines[1] == '0,1,1,-->'


def test_parcorr_mult_single_residuals_return_means():
    """_get_single_residuals(return_means=True) used np.fastCopyAndTranspose,
    which was removed in NumPy 2.0."""
    rng = np.random.default_rng(1)
    array = rng.standard_normal((4, 100))
    xyz = np.array([0, 1, 2, 2])
    test = ParCorrMult()
    resid, mean = test._get_single_residuals(array.copy(), xyz, target_var=0,
                                             return_means=True)
    assert resid.shape == (1, 100)
    assert mean.shape == (1, 100)
    # Without conditions the mean is undefined (None) and the residual is X
    resid0, mean0 = test._get_single_residuals(array[:2].copy(), xyz[:2],
                                               target_var=0,
                                               return_means=True)
    assert mean0 is None and resid0.shape == (1, 100)


def test_non_additive_intervene_binds_each_constant():
    """Model.Intervene built ``lambda data: eq`` inside a loop, so every
    constant intervention evaluated to the value of the *last* loop
    iteration."""
    noise = non_additive.ExogenousNoiseVariable
    x = non_additive.ContinuousVariable("x")
    y = non_additive.ContinuousVariable("y")
    sem = {x: lambda data: 0., y: lambda data: 0.}
    model = non_additive.Model(sem)
    intervened = model.Intervene({x: 1., y: 2.})
    assert intervened.SEM[x](None) == 1.
    assert intervened.SEM[y](None) == 2.


@pytest.mark.parametrize("test_cls", ["CMIknn", "CMIknnMixed"])
def test_knn_dependence_measure_does_not_modify_input(test_cls):
    """CMIknn / CMIknnMixed added tie-breaking noise (and standardized) the
    caller's array in place inside get_dependence_measure."""
    rng = np.random.default_rng(3)
    array = rng.standard_normal((3, 200))
    xyz = np.array([0, 1, 2])
    before = array.copy()
    if test_cls == "CMIknn":
        from tigramite.independence_tests.cmiknn import CMIknn
        CMIknn(knn=5, transform='standardize', workers=1).get_dependence_measure(array, xyz)
    else:
        from tigramite.independence_tests.cmiknn_mixed import CMIknnMixed
        data_type = np.zeros_like(array, dtype=int)
        CMIknnMixed(knn=5, transform='standardize', workers=1).get_dependence_measure(
            array, xyz, data_type=data_type)
    assert np.array_equal(array, before)


@pytest.mark.parametrize("graph_type", ["tsg_dag", "tsg_admg"])
def test_graphs_standalone_with_hidden_variables(graph_type):
    """Graphs(..., hidden_variables=...) used on its own raised AttributeError
    (self.hidden_variables was only set by CausalEffects) and ignored the
    tau_max implied by a time series graph's shape. It must give the same
    latent projection as CausalEffects."""
    from tigramite.graphs import Graphs
    from tigramite.causal_effects import CausalEffects
    graph = np.full((3, 3, 2, 2), '', dtype='<U3')

    def edge(a, ta, b, tb):
        graph[a, b, ta, tb] = '-->'
        graph[b, a, tb, ta] = '<--'

    edge(0, 1, 1, 0)
    edge(2, 1, 0, 1)
    edge(2, 1, 1, 0)
    edge(0, 0, 1, 0)
    hidden = [(2, -1)]
    G = Graphs(graph, graph_type=graph_type, hidden_variables=hidden)
    ce = CausalEffects(graph, graph_type=graph_type, X=[(0, -1)], Y=[(1, 0)],
                       hidden_variables=hidden)
    assert G.tau_max == 1
    assert G.graph_type == 'tsg_admg'
    np.testing.assert_array_equal(G.graph, ce.graph)
    # the hidden common cause (2, -1) of (0, -1) and (1, 0) becomes '+->'
    assert G.graph[0, 1, 1, 0] == '+->'


@pytest.mark.parametrize("confidence", ["analytic", "bootstrap"])
def test_parcorr_wls_confidence_with_parent_heteroskedasticity(confidence):
    """ParCorrWLS.get_confidence raised IndexError when the expert knowledge
    named a heteroskedasticity-inducing parent: on this code path the parent
    data were stored in an array indexed by position but looked up by the
    (var, lag) tuple."""
    import tigramite.data_processing as pp
    from tigramite.independence_tests.parcorr_wls import ParCorrWLS
    rng = np.random.default_rng(0)
    T = 400
    z = rng.standard_normal(T)
    x = 0.5 * z + rng.standard_normal(T) * (1 + np.abs(z))
    y = 0.5 * z + rng.standard_normal(T) * (1 + np.abs(z))
    test = ParCorrWLS(expert_knowledge={0: [(2, 0)], 1: [(2, 0)]},
                      window_size=50, confidence=confidence, conf_samples=50,
                      seed=1)
    test.set_dataframe(pp.DataFrame(np.c_[x, y, z]))
    val = test.get_measure([(0, 0)], [(1, 0)], [(2, 0)], tau_max=0)
    lower, upper = test.get_confidence([(0, 0)], [(1, 0)], [(2, 0)], tau_max=0)
    assert lower < upper
    if confidence == "analytic":
        assert lower <= val <= upper


def test_causal_effects_stationary_tau_max_below_graph_lag():
    """CausalEffects with a stationary graph type and a user-given tau_max
    smaller than the lag dimension of the graph raised a broadcasting
    ValueError when extending the stationary graph to tau_max. Nodes returned
    by the graph search are plain Python ints."""
    from tigramite.causal_effects import CausalEffects
    from tigramite.time_series_graph_projection import project_to_tsg_admg_array
    graph = np.zeros((2, 2, 4), dtype='<U3')
    graph[0, 0, 3] = '-->'
    graph[0, 1, 1] = '-->'
    graph[1, 0, 1] = '<--'
    ce = CausalEffects(graph, graph_type='stationary_dag', X=[(0, -1)],
                       Y=[(1, 0)], tau_max=1)
    assert ce.graph.shape == (2, 2, 2, 2)
    assert ce.stationary_graph.shape == (2, 2, 4)
    np.testing.assert_array_equal(
        ce.graph, project_to_tsg_admg_array(
            {0: [(0, -3)], 1: [(0, -1)]}, p=1))
    opt = ce.get_optimal_set()
    assert all(type(v) is int and type(lag) is int for v, lag in opt)


@pytest.mark.parametrize("fit, predict", [
    ("fit_total_effect", "predict_total_effect"),
    ("fit_wright_effect", "predict_wright_effect")])
def test_causal_effects_no_causal_path_predict(fit, predict):
    """Without a causal path from X to Y, fit_total_effect/fit_wright_effect
    returned before storing the dataframe, so predict_total_effect and
    predict_wright_effect raised AttributeError; fit_bootstrap_of failed on
    the missing model. Later they returned zeros; E[Y | do(X=x)] is E[Y]."""
    from sklearn.linear_model import LinearRegression
    from tigramite.causal_effects import CausalEffects
    graph = np.array([['', '-->'], ['<--', '']], dtype='<U3')
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200)
    df = DataFrame(np.c_[x, x + rng.standard_normal(200)])
    ce = CausalEffects(graph, graph_type='dag', X=[(1, 0)], Y=[(0, 0)])
    assert ce.no_causal_path
    fit_args = {'dataframe': df}
    if fit == 'fit_total_effect':
        fit_args['estimator'] = LinearRegression()
    getattr(ce, fit)(**fit_args)
    # same shape as the prediction of a fitted effect of a single target
    shape = (3,) if fit == 'fit_total_effect' else (3, 1)
    effect = getattr(ce, predict)(intervention_data=np.ones((3, 1)))
    assert effect.shape == shape
    np.testing.assert_allclose(effect, np.full(shape, x.mean()))
    ce.fit_bootstrap_of(method=fit, method_args=fit_args, boot_samples=3)
    conf = ce.predict_bootstrap_of(
        method=predict, method_args={'intervention_data': np.ones((3, 1))})
    assert conf.shape == (2,) + shape
    assert np.all(conf[0] <= conf[1])
    reverse = CausalEffects(graph, graph_type='dag', X=[(0, 0)], Y=[(1, 0)])
    getattr(reverse, fit)(**fit_args)
    assert getattr(reverse, predict)(
        intervention_data=np.ones((3, 1))).shape == shape


def test_graph_to_dict_helpers_return_python_types():
    """The graph-to-dictionary helpers return plain Python ints and strings,
    not numpy scalars, which print as ``np.int64(0)`` under NumPy 2."""
    from tigramite.graphs import Graphs
    from tigramite.pcmci_base import PCMCIbase
    from tigramite.toymodels import structural_causal_processes as toys
    dag = np.array([['', '-->'], ['<--', '']], dtype='<U3').reshape(2, 2, 1)
    dag = np.concatenate([dag, np.array([['-->', ''], ['', '']],
                                        dtype='<U3')[:, :, None]], axis=2)
    for links in (Graphs.get_dict_from_graph(dag),
                  PCMCIbase.graph_to_dict(dag)):
        assert links == {0: {(1, 0): '<--', (0, -1): '-->'},
                         1: {(0, 0): '-->'}}
        for j, lj in links.items():
            assert type(j) is int
            for (i, tau), edge in lj.items():
                assert type(i) is int and type(tau) is int
                assert type(edge) is str
    parents = toys.dag_to_links(dag)
    assert parents == {0: [(0, -1)], 1: [(0, 0)]}
    assert all(type(v) is int for p in parents.values() for link in p
               for v in link)


def _wls_null_sample(seed, kind, dist, offset, T=500):
    """X and Y heteroskedastic, independent given Z_{t-1}."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(T + 1)
    if kind == 'parent':
        s = 1. + 5. * (1. + z[:T]) * ((1. + z[:T]) > 0)
    else:
        s = 1. + 0.07 * np.arange(T)
    def noise():
        if dist == 't3':
            return rng.standard_t(3, T) / np.sqrt(3.)
        return rng.standard_normal(T)
    data = np.zeros((T, 3))
    data[:, 2] = z[1:]
    data[:, 0] = offset + 0.8 * z[:T] + s * noise()
    data[:, 1] = offset + 0.8 * z[:T] + s * noise()
    return data


@pytest.mark.parametrize("kind, dist, offset, robustify", [
    # time-dependent weights from a trailing window lagged behind the trend
    ('time', 'gauss', 0., False),
    # robustify: weights estimated on the original scale, applied after the
    # transformation to normal marginals
    ('time', 't3', 0., True),
    ('parent', 't3', 0., True),
    # no intercept in the weighted regression: a nonzero mean remained in
    # the weighted residuals of X and Y
    ('parent', 'gauss', 30., False),
])
def test_parcorr_wls_false_positive_rate(kind, dist, offset, robustify):
    """ParCorrWLS keeps its level under heteroskedasticity. In each of these
    cases the test rejected true independences too often."""
    from tigramite.independence_tests.parcorr_wls import ParCorrWLS
    ek = ({0: [(2, -1)], 1: [(2, -1)]} if kind == 'parent' else
          'time-dependent heteroskedasticity')
    n_rep = 200
    rejections = 0
    for seed in range(n_rep):
        test = ParCorrWLS(expert_knowledge=ek, window_size=50,
                          significance='analytic', robustify=robustify)
        test.set_dataframe(DataFrame(_wls_null_sample(seed, kind, dist, offset)))
        _, pval = test.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[(2, -1)], tau_max=1)
        rejections += pval <= 0.05
    # binomial(200, 0.05): P(more than 20 rejections) is about 0.1%
    assert rejections <= 20


def test_parcorr_wls_does_not_modify_z():
    """The heteroskedasticity-inducing parents were appended to the caller's
    list Z on every call."""
    from tigramite.independence_tests.parcorr_wls import ParCorrWLS
    test = ParCorrWLS(expert_knowledge={0: [(2, -1)], 1: [(2, -1)]})
    test.set_dataframe(DataFrame(_wls_null_sample(0, 'parent', 'gauss', 0.)))
    for Z in ([], [(2, -2)]):
        Z_before = list(Z)
        test.run_test(X=[(0, 0)], Y=[(1, 0)], Z=Z, tau_max=2)
        assert Z == Z_before


def test_parcorr_wls_robustify_with_gt_std_matrix_raises():
    """Ground-truth standard deviations refer to the original scale and
    cannot weight data transformed to normal marginals."""
    from tigramite.independence_tests.parcorr_wls import ParCorrWLS
    with pytest.raises(ValueError, match="robustify"):
        ParCorrWLS(gt_std_matrix=np.ones((10, 3)), robustify=True)


def test_wright_effect_refuses_mags():
    """Wright's method multiplies coefficients of direct links; in a MAG a
    link only means ancestry, so MAG graph types are refused."""
    from tigramite.causal_effects import CausalEffects
    graph = np.full((3, 3, 2), '', dtype='<U3')
    graph[0, 2, 1] = '-->'
    graph[1, 0, 1] = '-->'
    dataframe = DataFrame(np.random.default_rng(0).standard_normal((200, 3)))
    effects = CausalEffects(graph, graph_type='stationary_mag',
                            X=[(0, -1)], Y=[(2, 0)])
    with pytest.raises(ValueError, match="Wright's method needs a DAG"):
        effects.fit_wright_effect(dataframe=dataframe)
    # Adjustment works on the same (amenable) MAG.
    from sklearn.linear_model import LinearRegression
    effects.fit_total_effect(dataframe=dataframe,
                             estimator=LinearRegression())


def test_no_causal_path_conditional_mean_and_wright_intercept():
    """Without a causal path, E[Y | do(X=x), S=s] = E[Y | S=s]. Wright's
    method predicts E[Y | do(X=x)] with an intercept, like adjustment."""
    from sklearn.linear_model import LinearRegression
    from tigramite.causal_effects import CausalEffects
    rng = np.random.default_rng(0)
    T = 5000
    S = rng.normal(size=T)
    X = rng.normal(size=T)
    Y = 5. + 2 * S + rng.normal(size=T)
    g = np.zeros((3, 3, 2), dtype='<U3')
    g[2, 1, 0], g[1, 2, 0] = '-->', '<--'
    ce = CausalEffects(g, graph_type='stationary_dag', X=[(0, -1)],
                       Y=[(1, 0)], S=[(2, 0)])
    ce.fit_total_effect(DataFrame(np.c_[X, Y, S]),
                        estimator=LinearRegression())
    pred = ce.predict_total_effect(np.zeros((2, 1)),
                                   conditions_data=np.array([[0.], [1.]]))
    np.testing.assert_allclose(pred, [5., 7.], atol=0.1)

    # Y = 3 + 0.5 X(t-1) + noise: Wright and adjustment agree
    X = rng.normal(size=T)
    Y = np.r_[0., 3. + 0.5 * X[:-1]] + rng.normal(size=T)
    g = np.zeros((2, 2, 2), dtype='<U3')
    g[0, 1, 1] = '-->'
    ce = CausalEffects(g, graph_type='stationary_dag', X=[(0, -1)],
                       Y=[(1, 0)])
    df = DataFrame(np.c_[X, Y])
    ce.fit_wright_effect(df)
    wright = ce.predict_wright_effect(np.array([[0.], [1.]])).ravel()
    ce.fit_total_effect(df, estimator=LinearRegression())
    adjust = ce.predict_total_effect(np.array([[0.], [1.]]))
    np.testing.assert_allclose(wright, adjust, atol=1e-8)
    np.testing.assert_allclose(wright, [3., 3.5], atol=0.1)


def test_parcorr_wls_windows_within_datasets_and_parent_at_the_right_time():
    """The weights used neighbouring columns of the test array as
    neighbouring time steps. With several datasets the time windows mixed
    datasets, and after gaps (missing values) the parent of a lagged
    variable was taken from another time step."""
    from tigramite.independence_tests.parcorr_wls import ParCorrWLS
    rng = np.random.default_rng(1)
    T = 400
    # two datasets with noise levels 1 and 10: windows must not mix them
    data = {m: rng.standard_normal((T, 2)) * (1. if m == 0 else 10.)
            for m in range(2)}
    test = ParCorrWLS(expert_knowledge='time-dependent heteroskedasticity',
                      window_size=100)
    test.set_dataframe(DataFrame(data, analysis_mode='multiple'))
    test.run_test(X=[(0, -1)], Y=[(1, 0)], Z=[], tau_max=1)
    n0 = len(test.dataframe.use_indices_dataset_dict[0])
    first_of_second = test.stds[1][n0:n0 + 20]
    assert first_of_second.min() > 6.      # before: mixed with dataset 0

    # parent-dependent noise of Y(t) on Z(t-1), with missing values; Y is
    # tested at lag 2, so its parent is Z(t-3): the weights follow the true
    # standard deviation
    T = 3000
    Z = rng.standard_normal(T)
    sd = np.r_[1., 1. + 2. * (Z[:-1] > 0)]
    Y = sd * rng.standard_normal(T)
    X = rng.standard_normal(T)
    data = np.c_[X, Y, Z]
    data[::15] = 999.                      # many gaps
    test = ParCorrWLS(expert_knowledge={1: [(2, -1)]}, window_size=100)
    test.set_dataframe(DataFrame(data, missing_flag=999.))
    test.run_test(X=[(1, -2)], Y=[(0, 0)], Z=[], tau_max=2)
    times = test.dataframe.use_indices_dataset_dict[0]
    estimate = test.stds[0]
    assert np.corrcoef(estimate, sd[times - 2])[0, 1] > 0.9


def test_mirrored_plus_arrow_at_lag_projection():
    """The mirrored entry '<-+' at a lag gives the same graph as '+->'."""
    import numpy as np
    from tigramite.time_series_graph_projection import _ts_mixed_from_graph_array
    g = np.zeros((2, 2, 2), dtype='<U3')
    g[0, 1, 1] = '+->'
    g2 = g.copy()
    g2[1, 0, 1] = '<-+'
    a, b = _ts_mixed_from_graph_array(g), _ts_mixed_from_graph_array(g2)
    assert a.bidirected_edges == b.bidirected_edges == {((0, 1), 1)}


def test_surrogate_generator_shorter_T_data():
    """generate_linear_model_from_data with T_data shorter than the data."""
    import numpy as np
    import tigramite.data_processing as pp
    from tigramite.toymodels.surrogate_generator import (
        generate_linear_model_from_data)
    data = np.random.default_rng(1).standard_normal((500, 2))
    gen = generate_linear_model_from_data(
        pp.DataFrame(data), parents={0: [(0, -1)], 1: [(1, -1), (0, -1)]},
        tau_max=1, T_data=100, realizations=2,
        generate_noise_from='residuals', boot_blocklength=1)
    assert [d.shape for d in gen] == [(100, 2), (100, 2)]


@pytest.mark.parametrize("vector_vars", [
    {0: [(0, 0)], 2: [(1, 0)]},          # keys not 0, ..., N-1
    {0: [(0, 0)], 1: []},                # no component
    {0: [(0, 0)], 1: [(3, 0)]},          # column index out of range
    {0: [(0, 0)], 1: [(1, 1)]},          # positive lag
    {0: [(0, 0)], 1: [(1,)]},            # not a pair
    {0: (0, 0), 1: (1, 0)},              # a pair instead of a list of pairs
    {0: None, 1: [(1, 0)]},              # no list
    {0: [(0, 0)], 'a': [(1, 0)]},        # keys of mixed types
    5,                                   # no dictionary
])
def test_dataframe_rejects_invalid_vector_vars(vector_vars):
    """vector_vars was not checked: invalid entries failed later with an
    unclear error or used wrong columns."""
    data = np.random.default_rng(0).standard_normal((50, 3))
    with pytest.raises(ValueError, match="vector_vars"):
        DataFrame(data, vector_vars=vector_vars)


def test_dataframe_accepts_valid_vector_vars():
    data = np.random.default_rng(0).standard_normal((50, 3))
    df = DataFrame(data, vector_vars={0: [(0, 0), (1, -1)], 1: [(2, 0)]})
    assert df.N == 2
    # A list of component lists worked before the check and still does.
    df = DataFrame(data, vector_vars=[[(0, 0), (1, -1)], [(2, 0)]])
    assert df.N == 2 and df.vector_vars == {0: [(0, 0), (1, -1)],
                                            1: [(2, 0)]}


@pytest.mark.parametrize("test_name", ["ParCorr", "CMIknn"])
def test_run_test_raw_treats_constant_variables_like_run_test(test_name):
    """run_test_raw did not handle constant variables: with the rank
    transform of CMIknn a constant X became the time index and was found
    dependent on a trending Y; ParCorr returned the correlation of rounding
    errors or nan. Now as in run_test: val=0, pval=1, independent."""
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.independence_tests.cmiknn import CMIknn
    test = {'ParCorr': lambda: ParCorr(),
            'CMIknn': lambda: CMIknn(sig_samples=50, seed=1)}[test_name]()
    rng = np.random.default_rng(0)
    T = 200
    x = np.full((T, 1), 0.1)
    y = (np.linspace(0, 3, T) + rng.standard_normal(T)).reshape(-1, 1)
    z = rng.standard_normal((T, 1))
    assert test.run_test_raw(x, y, z, alpha_or_thres=0.05) == (0., 1., False)
    assert test.run_test_raw(y, x, alpha_or_thres=0.05) == (0., 1., False)
    assert test.run_test_raw(x, y) == (0., 1.)
    assert test.get_dependence_measure_raw(x, y, z) == 0.
    # A constant condition is left out.
    if test_name == 'ParCorr':
        assert test.run_test_raw(y, z, x) == test.run_test_raw(y, z)


def test_regressionci_with_categorical_regressor_is_least_squares_fit():
    """With a categorical variable among the regressors the design matrix
    (all one-hot columns plus the intercept) is rank deficient. The linear
    regression of scikit-learn 1.2 returned a wrong fit for it, so the
    statistic was too small. It must equal the statistic of the full-rank
    design with one one-hot column dropped."""
    from tigramite.independence_tests.regressionCI import RegressionCI
    rng = np.random.default_rng(0)
    T = 2000
    x, w, c = np.zeros(T), np.zeros(T), np.zeros(T)
    for t in range(1, T):
        x[t] = 0.7 * x[t - 1] + rng.normal()
        w[t] = 0.7 * w[t - 1] + rng.normal()
        drive = x[t - 1] + w[t - 1]
        if c[t - 1] == 0:
            c[t] = float(rng.random() < (0.15 if drive > 1.5 else 0.005))
        else:
            c[t] = float(rng.random() > (0.15 if drive < -1.5 else 0.005))
    x_lagged, context = x[103:-1], c[104:]
    n = len(context)
    array = np.vstack((x_lagged, context))
    data_type = np.zeros(array.shape, dtype=int)
    data_type[1] = 1
    val = RegressionCI().get_dependence_measure(
        array, np.array([0, 1]), data_type=data_type)

    def rss(design):
        coef = np.linalg.lstsq(design, x_lagged, rcond=None)[0]
        return np.sum((x_lagged - design @ coef) ** 2)

    ones = np.ones((n, 1))
    expected = n * np.log(rss(ones) / rss(np.hstack((ones, context[:, None]))))
    assert expected > 1.
    np.testing.assert_allclose(val, expected, rtol=1e-8)

