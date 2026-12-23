"""Tests of tigramite.gldf (causal discovery on non-homogeneous data,
Rabel and Runge, 2025, arXiv:2511.21537)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite import gldf, plotting
from tigramite.gldf.bridges import tigramite as bridge


def _lag(v, t):
    return v[t - 1] if t > 0 else 0.0


def _ts_regime(seed, N=1000, regime=True):
    """X(t-1) -> Y(t) only in the second half (if regime), Z -> Y always."""
    R = np.zeros(N, dtype=bool)
    R[N // 2:] = True
    if not regime:
        R[:] = True
    rng = np.random.default_rng(seed)
    Xn, Yn, Zn = rng.standard_normal((3, N))
    X, Y, Z = np.empty(N), np.empty(N), np.empty(N)
    for t in range(N):
        X[t] = Xn[t] + 0.2 * _lag(X, t)
        Z[t] = Zn[t]
        Y[t] = Yn[t] + R[t] * _lag(X, t) + Z[t]
    return np.array([X, Y, Z]).T, R


def _ts_latent(seed, N=1000):
    """Latent L confounds X and Y; Z -> Y only in the second half."""
    R = np.zeros(N, dtype=bool)
    R[N // 2:] = True
    rng = np.random.default_rng(seed)
    L = rng.standard_normal(N)
    W = rng.standard_normal(N)
    X = rng.standard_normal(N) + L + W
    Z = rng.standard_normal(N)
    Y = rng.standard_normal(N) + L + R * Z
    return np.array([X, Y, Z, W]).T, R


def _spatial(seed=17062025):
    """X -> Z in the upper half (A), L -> W in the left half (B)."""
    size = (100, 100)
    A = np.zeros(size, dtype=bool)
    A[:50, :] = True
    B = np.zeros(size, dtype=bool)
    B[:, :50] = True
    rng = np.random.default_rng(seed)
    X, Y, L = rng.standard_normal((3,) + size)
    Z = rng.standard_normal(size) + A * X + L
    W = rng.standard_normal(size) + Y + B * L
    return np.array([X, Y, Z, W]).transpose([1, 2, 0]), A, B


def _corr(resolved, truth):
    """Correlation of a resolved indicator with the true regime. The
    resolution covers full blocks only, so a time series can be shorter."""
    resolved = np.asarray(resolved, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if resolved.ndim == 1:
        truth = truth[:len(resolved)]
    ok = ~np.isnan(resolved)
    return np.corrcoef(resolved[ok], truth[ok])[0, 1]


def _links(result):
    return sorted(tuple(mi.undirected_link()) for mi in result.model_indicators())


@pytest.mark.parametrize("seed", [1, 2])
def test_temporal_regime_pcmciplus(seed):
    data, R = _ts_regime(seed)
    result = gldf.run_hccd_temporal_regimes(data)
    assert _links(result) == [((0, -1), (1, 0))]
    assert len(result.state_graphs()) == 2
    # the link X(t-1) -> Y(t) is in the union graph and in exactly one state
    assert result.union_graph()[0, 1, 1] == "-->"
    assert sorted(g[0, 1, 1] for g in result.state_graphs()) == ["", "-->"]
    # Z - Y is present in both states; it is oriented only in the state
    # with the collider X(t-1) -> Y(t) <- Z(t)
    assert sorted(g[2, 1, 0] for g in result.state_graphs()) == ["-->", "o-o"]
    resolved = result.model_indicators()[0].resolve()
    assert _corr(resolved, R) > 0.9


def test_stationary_data_no_indicator():
    data, _ = _ts_regime(3, regime=False)
    result = gldf.run_hccd_temporal_regimes(data)
    assert _links(result) == []
    assert len(result.state_graphs()) == 1
    assert result.union_graph()[0, 1, 1] == "-->"


def test_temporal_regime_lpcmci():
    data, R = _ts_latent(1)
    result = gldf.run_hccd_temporal_regimes(data, allow_latent_confounding=True)
    assert _links(result) == [((1, 0), (2, 0))]
    assert _corr(result.model_indicators()[0].resolve(), R) > 0.9


class _SpyTransitions:
    """Records the phase transitions of the PCMCI-family wrappers."""

    def __init__(self, backend):
        self.backend = backend
        self.calls = []

    def enter_pc1(self):
        self.calls.append("pc1")
        self.backend.enter_pc1()

    def enter_mci(self):
        self.calls.append("mci")
        self.backend.enter_mci()

    def __getattr__(self, name):
        return getattr(self.backend, name)


@pytest.mark.parametrize("method", ["pcmci", "pcmciplus"])
def test_temporal_regime_pcmci_family_transitions(method):
    spies = []

    class Conf(gldf.ConfigureHCCD):
        def get_universal_cd(self):
            spy = _SpyTransitions(self.get_transitionable_backend())
            spies.append(spy)
            alg = bridge.alg_pcmci if method == "pcmci" else bridge.alg_pcmciplus
            return alg(data_format=self.get_data_manager(),
                       mci_transition_callback=spy,
                       pcmci_obj_run_args=dict(tau_max=self.tau_max))

    data, _ = _ts_regime(1)
    result = Conf(is_timeseries=True).run(data)
    assert _links(result) == [((0, -1), (1, 0))]
    calls = spies[0].calls
    assert calls and calls[0] == "pc1" and "mci" in calls
    # each PC1 phase is followed by an MCI phase
    assert calls.count("pc1") == calls.count("mci")


@pytest.mark.parametrize("algorithm", ["fci", "pc"])
def test_spatial_regimes(algorithm):
    data, A, B = _spatial()
    if algorithm == "fci":
        result = gldf.run_hccd_spatial_regimes(data)
    else:
        class Conf(gldf.ConfigureHCCD):
            def get_universal_cd(self):
                return bridge.alg_pc(data_format=self.get_data_manager())
        result = Conf(is_timeseries=False).run(data)
    assert _links(result) == [(0, 2), (2, 3)]
    assert len(result.state_graphs()) == 4
    for mi in result.model_indicators():
        truth = A if tuple(mi.undirected_link()) == (0, 2) else B
        assert _corr(mi.resolve(), truth) > 0.8


def test_dataframe_input():
    data, _ = _ts_regime(1)
    names = ["X", "Y", "Z"]
    result_df = gldf.run_hccd_temporal_regimes(pp.DataFrame(data, var_names=names))
    result_np = gldf.run_hccd_temporal_regimes(data)
    assert result_df.var_names == names
    assert result_np.var_names is None
    assert np.array_equal(result_df.union_graph(), result_np.union_graph())
    assert _links(result_df) == _links(result_np)


def test_invalid_input():
    data, _ = _ts_regime(1, N=200)
    with pytest.raises(ValueError, match="masks"):
        gldf.run_hccd_temporal_regimes(
            pp.DataFrame(data, mask=np.zeros(data.shape, dtype=bool)))
    with pytest.raises(ValueError, match="single dataset"):
        gldf.run_hccd_temporal_regimes(
            pp.DataFrame({0: data, 1: data}, analysis_mode="multiple"))
    flagged = data.copy()
    flagged[5, 0] = 999.
    with pytest.raises(ValueError, match="missing"):
        gldf.run_hccd_temporal_regimes(pp.DataFrame(flagged, missing_flag=999.))
    with pytest.raises(ValueError, match="missing"):
        gldf.run_hccd_temporal_regimes(np.where(flagged == 999., np.nan, flagged))
    with pytest.raises(ValueError, match=r"\(T, N\)"):
        gldf.run_hccd_temporal_regimes(data[:, 0])


def test_wrapped_cit_tigramite_indexing():
    calls = []

    def cit(ci):
        calls.append(ci)
        return True

    test = bridge.WrapCIT_TigramiteIndexing(cit)
    val, pval, dependent = test.run_test([(0, -1)], [(1, 0)], [(2, 0)])
    assert (val, pval, dependent) == (1.0, 0.0, True)
    assert test.get_measure([(0, -1)], [(1, 0)]) == 1.0
    assert test.get_confidence([(0, -1)], [(1, 0)]) is None
    with pytest.raises(NotImplementedError):
        test.run_test([(0, -1), (2, -1)], [(1, 0)])
    with pytest.raises(ValueError, match="lags"):
        bridge.WrapCIT_TigramiteIndexing(cit, iid=True).run_test([(0, -1)], [(1, 0)])


def test_plot_labeled_union_graph():
    data, _ = _ts_regime(1)
    result = gldf.run_hccd_temporal_regimes(pp.DataFrame(data, var_names=["X", "Y", "Z"]))
    result.plot_labeled_union_graph()
    for mi in result.model_indicators():
        mi.plot_resolution()
    plt.close("all")
    data, _, _ = _spatial()
    result = gldf.run_hccd_spatial_regimes(data)
    result.plot_labeled_union_graph()
    for mi in result.model_indicators():
        mi.plot_resolution()
    plt.close("all")


def test_plot_graph_link_colors():
    graph = np.array([[["", "-->"], ["", ""]],
                      [["", ""], ["", ""]]], dtype="<U3")
    graph[0, 1, 0] = "-->"
    graph[1, 0, 0] = "<--"
    fig, ax = plotting.plot_graph(graph=graph, link_colors={(0, 1): "red"},
                                  show_colorbar=False)
    colors = [tuple(p.get_facecolor()) for p in ax.patches]
    assert matplotlib.colors.to_rgba("red") in colors
    plt.close(fig)


# ---------------------------------------------------------------- run_gldf

def _same_result(results, b):
    """run_gldf results (dict) equal to a frontend Result."""
    a = results["gldf_result"]
    if not np.array_equal(results["graph"], b.union_graph()):
        return False
    if len(a.state_graphs()) != len(b.state_graphs()):
        return False
    if not all(np.array_equal(x, y) for x, y in zip(a.state_graphs(), b.state_graphs())):
        return False
    if sorted(results["changing_links"]) != _links(b):
        return False
    # run_gldf puts the resolution on the full data shape (NaN where no block is)
    for x, y in zip(a.model_indicators(), b.model_indicators()):
        ours, reference = np.asarray(x.resolve()), np.asarray(y.resolve())
        if ours.shape[0] < reference.shape[0] or not np.array_equal(ours[np.isfinite(ours)], reference.ravel()):
            return False
    return True


def test_run_gldf_equals_preconfigured_setups():
    data, _ = _ts_regime(1)
    assert _same_result(gldf.run_gldf(data), gldf.run_hccd_temporal_regimes(data))

    class ConfPCMCI(gldf.ConfigureHCCD):
        def get_universal_cd(self):
            return bridge.alg_pcmci(data_format=self.get_data_manager(),
                                    mci_transition_callback=self.get_transitionable_backend(),
                                    pcmci_obj_run_args=dict(tau_max=self.tau_max))
    assert _same_result(gldf.run_gldf(data, method="pcmci"),
                        ConfPCMCI(is_timeseries=True).run(data))
    latent, _ = _ts_latent(1)
    assert _same_result(gldf.run_gldf(latent, method="lpcmci"),
                        gldf.run_hccd_temporal_regimes(latent, allow_latent_confounding=True))
    spatial, _, _ = _spatial()
    assert _same_result(gldf.run_gldf(spatial, method="fci", pattern="space"),
                        gldf.run_hccd_spatial_regimes(spatial))

    class ConfPC(gldf.ConfigureHCCD):
        def get_universal_cd(self):
            return bridge.alg_pc(data_format=self.get_data_manager())
    assert _same_result(gldf.run_gldf(spatial, method="pc", pattern="space"),
                        ConfPC(is_timeseries=False).run(spatial))


def test_run_gldf_results_dict():
    data, _ = _ts_regime(1)
    results = gldf.run_gldf(data, var_names=["X", "Y", "Z"])
    assert set(results) == {"graph", "state_graphs", "changing_links", "indicators",
                            "block_sizes", "n_samples", "var_names", "gldf_result"}
    assert results["graph"].shape == (3, 3, 2)
    assert results["changing_links"] == [((0, -1), (1, 0))]
    assert results["var_names"] == ["X", "Y", "Z"]
    assert len(results["indicators"]) == 1 and len(results["state_graphs"]) == 2
    gldf.plot_labeled_union_graph(results)
    plt.close("all")


def test_resolution_on_data_axis():
    """The resolution is put back at the right time steps and grid cells,
    also when the blocks do not fill the data (the remainder stays NaN)."""
    data, R = _ts_regime(1)
    for kwargs in (dict(), dict(block_size=30), dict(block_shape=30)):
        results = gldf.run_gldf(data, **kwargs)
        assert results["changing_links"] == [((0, -1), (1, 0))]
        resolved = results["indicators"][0].resolve()
        assert resolved.shape == (len(data),)
        # blocks of 100 samples from the start of the samples: the jump is at time step 500
        finite = np.flatnonzero(np.isfinite(resolved))
        jump = finite[np.argmax(np.abs(np.diff(resolved[finite])))] + 1
        assert abs(jump - 500) <= 2
    assert gldf.run_gldf(data, block_shape=30)["block_sizes"]["homogeneity_shape"] == (30,)
    spatial, A, _ = _spatial()
    spatial = spatial[:95]   # 95 rows: blocks do not fill the grid; the context boundary
    A = A[:95]               # (row 50) falls on a block boundary
    results = gldf.run_gldf(spatial, method="fci", pattern="space", block_shape=(6, 6))
    indicator = [i for i in results["indicators"] if tuple(i.undirected_link()) == (0, 2)][0]
    resolved = indicator.resolve()
    assert resolved.shape == (95, 100)
    # resolution blocks of 10 x 10 cells: the last 5 rows are in no block
    assert np.all(np.isnan(resolved[90:])) and np.all(np.isfinite(resolved[:90]))
    assert _corr(resolved, A) > 0.9


def test_run_gldf_ordered_samples_pc():
    """pc/fci with pattern 'time': samples ordered along one axis, no lags."""
    rng = np.random.default_rng(0)
    n = 2000
    R = np.arange(n) >= n // 2
    X, Z = rng.standard_normal((2, n))
    Y = rng.standard_normal(n) + R * X + Z
    results = gldf.run_gldf(np.array([X, Y, Z]).T, method="pc", pattern="time")
    assert results["changing_links"] == [(0, 1)]
    assert _corr(results["indicators"][0].resolve(), R) > 0.9


def test_get_block_sizes():
    default = gldf.get_block_sizes((1000, 3))
    assert default == {"homogeneity": 30, "homogeneity_shape": (30,), "n_blocks": 33,
                       "weak_regime": 31, "weak_regime_shape": (31,),
                       "weak_regime_cutoff": 0.2}
    # blocks grow with the conditioning set
    assert gldf.get_block_sizes((1000, 3), dim_z=2)["homogeneity"] == 33
    # space: squares
    space = gldf.get_block_sizes((100, 100, 4), method="fci", pattern="space")
    assert space["homogeneity_shape"] == (6, 6) and space["homogeneity"] == 36
    # spatiotemporal: 'time' blocks contain all grid cells, 'space' blocks all times
    st = (301, 10, 10, 3)
    assert gldf.get_block_sizes(st, pattern="time")["homogeneity_shape"] == (1, 10, 10)
    # the samples of the tests start at 2 * tau_max
    assert gldf.get_block_sizes(st, pattern="space")["homogeneity_shape"] == (299, 1, 1)
    box = gldf.get_block_sizes(st, pattern="space-time", block_shape=(30, 3, 3))
    assert box["homogeneity_shape"] == (30, 3, 3) and box["n_blocks"] == 9 * 3 * 3
    # a given block size keeps the cutoff at the same number of standard
    # deviations of the block scores (Fisher z, variance 1/(B - 3 - dim_z))
    for block_size in (10, 20, 60):
        for dim_z in (0, 3):
            ref = gldf.get_block_sizes((1000, 3), dim_z=dim_z)
            new = gldf.get_block_sizes((1000, 3), dim_z=dim_z, block_size=block_size)
            assert new["homogeneity"] == block_size + int(1.5 * dim_z)
            assert np.isclose(new["weak_regime_cutoff"] * np.sqrt(new["weak_regime"] - 3 - dim_z),
                              ref["weak_regime_cutoff"] * np.sqrt(ref["weak_regime"] - 3 - dim_z))


def _switching(period, seed, N=1000, coeff=2.):
    R = (np.arange(N) // period) % 2 == 1
    rng = np.random.default_rng(seed)
    Xn, Yn, Zn = rng.standard_normal((3, N))
    X, Y, Z = np.empty(N), np.empty(N), np.empty(N)
    for t in range(N):
        X[t] = Xn[t] + 0.2 * _lag(X, t)
        Z[t] = Zn[t]
        Y[t] = Yn[t] + coeff * R[t] * _lag(X, t) + Z[t]
    return np.array([X, Y, Z]).T


@pytest.mark.parametrize("seed", [5, 6])
def test_persistence_block_size(seed):
    """Contexts that switch faster than the blocks are missed (the link is
    still found); smaller blocks resolve them."""
    data = _switching(period=20, seed=seed)
    results = gldf.run_gldf(data)
    assert results["changing_links"] == []
    assert results["graph"][0, 1, 1] == "-->"
    results = gldf.run_gldf(data, block_size=10)
    assert results["block_sizes"]["homogeneity"] == 10
    assert results["changing_links"] == [((0, -1), (1, 0))]


def _periodic(seed, N=1000):
    """X(t-1) -> Y(t) at even times, and at odd times in the last quarter."""
    R1 = np.mod(np.arange(N), 2) == 1
    R1[:int(3 * N / 4)] = False
    R = np.logical_or(R1, np.mod(np.arange(N), 2) == 0)
    rng = np.random.default_rng(seed)
    Xn, Yn, Zn = rng.standard_normal((3, N))
    X, Y, Z = np.empty(N), np.empty(N), np.empty(N)
    for t in range(N):
        X[t] = Xn[t] + 0.2 * _lag(X, t)
        Z[t] = Zn[t]
        Y[t] = Yn[t] + R[t] * _lag(X, t) + Z[t]
    return np.array([X, Y, Z]).T, R


@pytest.mark.parametrize("seed", [0, 1])
def test_ordering_key_periodic(seed):
    """An ordering key (even times first, then odd times) finds a periodic
    context that blocks of consecutive times mix."""
    data, R = _periodic(seed)
    N = len(R)
    key = (np.arange(N) % 2) * N + np.arange(N)
    results = gldf.run_gldf(data, pattern=key)
    assert results["changing_links"] == [((0, -1), (1, 0))]
    assert _corr(results["indicators"][0].resolve(), R) > 0.8
    assert gldf.run_gldf(data)["changing_links"] == []


def _spatiotemporal(seed, context, T=300, H=10, W=10):
    """X(t-1) -> Y(t) in every grid cell where context[t, h, w]; Z -> Y."""
    rng = np.random.default_rng(seed)
    X, Y = np.zeros((T, H, W)), np.zeros((T, H, W))
    Z = rng.standard_normal((T, H, W))
    eX, eY = rng.standard_normal((2, T, H, W))
    for t in range(T):
        X[t] = eX[t] + (0.2 * X[t - 1] if t else 0.)
        Y[t] = eY[t] + Z[t] + (context[t] * X[t - 1] if t else 0.)
    return np.stack([X, Y, Z], axis=-1)


_T, _H, _W = 300, 10, 10
_TIME = np.broadcast_to(np.arange(_T)[:, None, None] >= _T // 2, (_T, _H, _W))
_WEST = np.broadcast_to(np.arange(_W)[None, None, :] < _W // 2, (_T, _H, _W))


@pytest.mark.parametrize("context,pattern,block_shape", [
    ("time", "time", None), ("space", "space", None),
    ("space-time", "space-time", (30, 3, 3)), ("time", "space-time", None)])
def test_spatiotemporal_patterns(context, pattern, block_shape):
    ctx = {"time": _TIME, "space": _WEST, "space-time": _TIME & _WEST}[context]
    data = _spatiotemporal(0, ctx)
    results = gldf.run_gldf(data, pattern=pattern, block_shape=block_shape)
    assert results["changing_links"] == [((0, -1), (1, 0))]
    resolved = results["indicators"][0].resolve()
    assert resolved.shape == (_T, _H, _W)
    assert _corr(resolved, ctx) > 0.8
    # Z -> Y in every state
    assert all(g[2, 1, 0] != "" for g in results["state_graphs"])
    results["indicators"][0].plot_resolution()
    plt.close("all")


def test_spatiotemporal_mismatched_pattern_and_stationary():
    """A pattern whose blocks mix the contexts misses the change (the link is
    found); stationary spatiotemporal data give no changing link."""
    results = gldf.run_gldf(_spatiotemporal(1, _WEST), pattern="time")
    assert results["changing_links"] == []
    assert results["graph"][0, 1, 1] == "-->"
    stationary = np.ones((_T, _H, _W), dtype=bool)
    for pattern in ("time", "space", "space-time"):
        results = gldf.run_gldf(_spatiotemporal(2, stationary), pattern=pattern)
        assert results["changing_links"] == []
        assert results["graph"][0, 1, 1] == "-->"


def test_spatiotemporal_lags_per_cell():
    """Lags are taken along time in every grid cell: a link at lag 2 is
    found at lag 2 and not at lag 1."""
    rng = np.random.default_rng(3)
    T, H, W = 400, 4, 4
    X = rng.standard_normal((T, H, W))
    Y = rng.standard_normal((T, H, W))
    Y[2:] += 0.8 * X[:-2]
    results = gldf.run_gldf(np.stack([X, Y], axis=-1), tau_max=2)
    assert results["graph"][0, 1, 2] == "-->"
    assert results["graph"][0, 1, 1] == ""


def test_actual_block_count_calibrates_homogeneity():
    """Blocks larger than requested (here a whole time series per grid cell)
    are tested with the binomial count of the actual number of blocks."""
    from tigramite.gldf import interface
    from tigramite.gldf.data_management import CI_Identifier_TimeSeries
    data = _spatiotemporal(0, _WEST)
    config = interface._ConfigureGLDF(is_timeseries=True, pattern=interface.BoxPattern([None, 1, 1]),
                                      spatiotemporal=True)
    config._data = data
    config = config.finalize()
    patterned = config.get_data_manager().get_patterned_data(
        CI_Identifier_TimeSeries(idx_x=(0, -1), idx_y=(1, 0), idx_list_z=[(2, 0)]))
    homogeneity = config.get_backend_config().get_homogeneity_test()
    assert patterned.view_blocks(31).block_count() == _H * _W
    assert not homogeneity.is_homogeneous(patterned)


def test_method_kwargs():
    data, _ = _ts_regime(1)
    results = gldf.run_gldf(data, method_kwargs=dict(tau_min=1))
    assert np.all(results["graph"][:, :, 0] == "")
    assert results["changing_links"] == [((0, -1), (1, 0))]
    with pytest.raises(ValueError, match="method_kwargs"):
        gldf.run_gldf(data, method_kwargs=dict(tau_max=2))


def test_min_regime_fraction_reaches_all_tests():
    config = gldf.ConfigureHCCD(is_timeseries=True, min_regime_fraction=0.3, block_size=12)
    config._data = _ts_regime(1, N=200)[0]
    backend_config = config.finalize().get_backend_config()
    assert backend_config.get_weak_test().min_regime_fraction == 0.3
    assert backend_config.get_implication_test().min_regime_fraction == 0.3
    assert backend_config.get_homogeneity_test().hyperparams.block_size == 12


def test_run_gldf_names_and_errors():
    data, _ = _ts_regime(1, N=300)
    assert gldf.run_gldf(data, var_names=["a", "b", "c"])["var_names"] == ["a", "b", "c"]
    results = gldf.run_gldf(pp.DataFrame(data, var_names=["X", "Y", "Z"]), var_names=["a", "b", "c"])
    assert results["var_names"] == ["X", "Y", "Z"]
    with pytest.raises(ValueError, match="method"):
        gldf.run_gldf(data, method="pcmci_plus")
    with pytest.raises(ValueError, match="does not fit"):
        gldf.run_gldf(data, method="pcmci", pattern="space")
    with pytest.raises(ValueError, match="does not fit"):
        gldf.run_gldf(data, method="pc", pattern="space")
    with pytest.raises(ValueError, match="pattern"):
        gldf.run_gldf(data, pattern="periodic")
    with pytest.raises(ValueError, match="reproject_blocks"):
        gldf.run_gldf(data, pattern=object())
    with pytest.raises(ValueError, match="ordering key"):
        gldf.run_gldf(data, pattern=np.arange(10))
    with pytest.raises(ValueError, match="block_shape"):
        gldf.run_gldf(np.zeros((50, 5, 5, 3)) + np.random.default_rng(0).standard_normal((50, 5, 5, 3)),
                      pattern="space-time", block_shape=(5, 5))
    with pytest.raises(ValueError, match="either"):
        gldf.run_gldf(data, block_size=20, block_shape=20)
    with pytest.raises(ValueError, match="min_regime_fraction"):
        gldf.run_gldf(data, min_regime_fraction=0.6)
    with pytest.raises(ValueError, match="block_size"):
        gldf.run_gldf(data, block_size=1)
    with pytest.raises(ValueError, match=r"\(T, N\)"):
        gldf.run_gldf(np.zeros((10, 2, 2, 2, 2)))


# ------------------------------------------------- missing values, masks, keys

def _holes(shape, fraction, seed):
    return np.random.default_rng(100 + seed).random(shape) < fraction


@pytest.mark.parametrize("seed", [0, 1])
def test_missing_values_time_series(seed):
    data, _ = _ts_regime(seed)
    data = data.copy()
    data[_holes(data.shape, 0.05, seed)] = np.nan
    results = gldf.run_gldf(data)
    assert results["changing_links"] == [((0, -1), (1, 0))]
    # samples with a missing value at any lag up to 2 * tau_max are left out
    assert results["n_samples"] < len(data) - 2
    stationary, _ = _ts_regime(seed, regime=False)
    stationary = stationary.copy()
    stationary[_holes(stationary.shape, 0.05, seed)] = np.nan
    results = gldf.run_gldf(stationary)
    assert results["changing_links"] == []
    assert results["graph"][0, 1, 1] == "-->"


def test_masks_equal_missing_values():
    data, _ = _ts_regime(1)
    mask = _holes(data.shape, 0.05, 1)
    with_nan = data.copy()
    with_nan[mask] = np.nan
    a = gldf.run_gldf(with_nan)
    b = gldf.run_gldf(data, mask=mask)
    c = gldf.run_gldf(pp.DataFrame(data, mask=mask))
    flagged = data.copy()
    flagged[mask] = 999.
    d = gldf.run_gldf(pp.DataFrame(flagged, missing_flag=999.))
    for other in (b, c, d):
        assert np.array_equal(a["graph"], other["graph"])
        assert a["changing_links"] == other["changing_links"]
        assert a["n_samples"] == other["n_samples"]
    with pytest.raises(ValueError, match="either"):
        gldf.run_gldf(pp.DataFrame(data, mask=mask), mask=mask)
    with pytest.raises(ValueError, match="shape"):
        gldf.run_gldf(data, mask=mask[:10])


@pytest.mark.parametrize("context,pattern,block_shape", [
    ("time", "time", None), ("space", "space", None), ("space-time", "space-time", (30, 3, 3))])
def test_missing_values_spatiotemporal(context, pattern, block_shape):
    ctx = {"time": _TIME, "space": _WEST, "space-time": _TIME & _WEST}[context]
    data = _spatiotemporal(0, ctx).copy()
    data[_holes(data.shape, 0.002, 0)] = np.nan
    results = gldf.run_gldf(data, pattern=pattern, block_shape=block_shape)
    assert results["changing_links"] == [((0, -1), (1, 0))]
    assert _corr(results["indicators"][0].resolve(), ctx) > 0.75


def test_irregular_spatial_domain():
    """Only a disc of the grid is observed: blocks outside are left out."""
    data, A, B = _spatial()
    yy, xx = np.mgrid[:100, :100]
    data = data.copy()
    data[(yy - 50) ** 2 + (xx - 50) ** 2 > 48 ** 2] = np.nan
    results = gldf.run_gldf(data, method="fci", pattern="space")
    assert sorted(results["changing_links"]) == [(0, 2), (2, 3)]
    assert results["block_sizes"]["n_blocks"] < 256
    for indicator in results["indicators"]:
        truth = A if tuple(indicator.undirected_link()) == (0, 2) else B
        assert _corr(indicator.resolve(), truth) > 0.8


def test_hilbert_order():
    side = 32
    yy, xx = np.mgrid[:side, :side]
    coords = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(float)
    order = gldf.hilbert_order(coords)
    assert sorted(order) == list(range(side * side))
    # neighbours along the curve are neighbours on the grid
    path = coords[np.argsort(order)]
    assert np.all(np.abs(np.diff(path, axis=0)).sum(axis=1) == 1)
    with pytest.raises(ValueError):
        gldf.hilbert_order(np.zeros((5, 3)))


def test_scattered_locations_with_hilbert_key():
    rng = np.random.default_rng(0)
    S = 6000
    coords = rng.random((S, 2)) * 100
    north, west = coords[:, 1] > 50, coords[:, 0] < 50
    X, Y, L = rng.standard_normal((3, S))
    Z = rng.standard_normal(S) + north * X + L
    W = rng.standard_normal(S) + Y + west * L
    data = np.array([X, Y, Z, W]).T
    results = gldf.run_gldf(data, method="fci", pattern=gldf.hilbert_order(coords))
    assert sorted(results["changing_links"]) == [(0, 2), (2, 3)]
    for indicator in results["indicators"]:
        truth = north if tuple(indicator.undirected_link()) == (0, 2) else west
        assert _corr(indicator.resolve(), truth) > 0.8
    # without an order the blocks mix the contexts
    assert gldf.run_gldf(data, method="fci", pattern="time")["changing_links"] == []


def test_test_kwargs():
    from tigramite.gldf import interface
    config = interface._ConfigureGLDF(
        is_timeseries=True, pattern=gldf.data_management.CIT_DataPatterned_PersistentInTime,
        homogeneity_test_kwargs=dict(alpha_error_control=0.05, quantile=0.2, min_block_count=8, block_size=40),
        weak_regime_test_kwargs=dict(alpha=0.1, cutoff=0.3, block_size=50))
    config._data = _ts_regime(1, N=400)[0]
    backend = config.finalize().get_backend_config()
    homogeneity = backend.get_homogeneity_test().hyperparams
    assert (homogeneity.alpha, homogeneity.quantile, homogeneity.min_block_count,
            homogeneity.block_size) == (0.05, 0.2, 8, 40)
    weak = backend.get_weak_test().hyperparams
    assert (weak.alpha, weak.cutoff, weak.block_size) == (0.1, 0.3, 50)
    assert backend.get_implication_test().hyperparams.cutoff == 0.3
    # through run_gldf and get_block_sizes
    blocks = gldf.get_block_sizes((1000, 3), homogeneity_test_kwargs=dict(block_size=40),
                                  weak_regime_test_kwargs=dict(block_size=50, cutoff=0.3))
    assert blocks["homogeneity"] == 40 and blocks["weak_regime"] == 50
    assert np.isclose(blocks["weak_regime_cutoff"], 0.3)
    # the cutoff keeps its number of standard deviations for larger conditioning sets
    blocks2 = gldf.get_block_sizes((1000, 3), dim_z=3, weak_regime_test_kwargs=dict(block_size=50, cutoff=0.3))
    assert np.isclose(blocks2["weak_regime_cutoff"] * np.sqrt(blocks2["weak_regime"] - 6), 0.3 * np.sqrt(47))
    data, _ = _ts_regime(1)
    results = gldf.run_gldf(data, homogeneity_test_kwargs=dict(alpha=0.05, quantile=0.15),
                            weak_regime_test_kwargs=dict(alpha=0.05, cutoff=0.25))
    assert results["changing_links"] == [((0, -1), (1, 0))]
    assert np.isclose(results["block_sizes"]["weak_regime_cutoff"], 0.25)
    with pytest.raises(ValueError, match="unknown keys beta"):
        gldf.run_gldf(data, homogeneity_test_kwargs=dict(beta=0.1))
    with pytest.raises(ValueError, match="weak_regime_test_kwargs"):
        gldf.run_gldf(data, weak_regime_test_kwargs=dict(quantile=0.1))


def test_missing_values_need_known_pattern():
    data, _ = _ts_regime(1, N=300)
    data = data.copy()
    data[5, 0] = np.nan
    with pytest.raises(ValueError, match="Missing or masked"):
        gldf.run_gldf(data, pattern=gldf.data_management.CIT_DataPatterned_PersistentInTime)


# ----------------------------------------------------------- review findings

def test_box_blocks_aligned_across_tests():
    """Box blocks start at 2 * tau_max for every test, whatever its maximal
    lag, so that the blocks of different tests coincide."""
    from tigramite.gldf import interface
    from tigramite.gldf.data_management import CI_Identifier_TimeSeries
    data = _spatiotemporal(0, _TIME)[:60]
    pattern, spatiotemporal, _ = interface._resolve_pattern(
        "time", data.shape[:-1], (56, _H, _W), True, None, tau_max=2)
    manager = interface._DataManagerSpatioTemporal(data, pattern)
    views = [manager.get_patterned_data(CI_Identifier_TimeSeries(idx_x=x, idx_y=(1, 0), idx_list_z=z)).view_blocks(30)
             for x, z in [((0, 0), []), ((0, -1), [(2, -2)]), ((0, -2), [(1, -4)])]]
    assert len({v.block_count() for v in views}) == 1
    # block 0 of every test is time step 4 (= 2 * tau_max) of the data
    assert all(np.array_equal(v.y_blocks[0], data[4, :, :, 1].ravel()) for v in views)


def test_missing_values_on_spatial_grids():
    """Missing values on grids without lags: blocks of consecutive valid
    samples in box order (no block is dropped, no crash)."""
    data = _spatiotemporal(0, _WEST)[:120].copy()
    data[[10, 50, 51], :, :, :] = np.nan
    results = gldf.run_gldf(data, method="pc", pattern="space")
    assert results["n_samples"] == (120 - 3) * _H * _W
    rng = np.random.default_rng(1)
    grid, _, _ = _spatial()
    grid = grid[:40, :40].copy()
    grid[rng.random((40, 40)) < 0.1] = np.nan
    results = gldf.run_gldf(grid, method="fci", pattern="space")
    # blocks of consecutive valid samples: none is dropped
    blocks = results["block_sizes"]
    assert blocks["n_blocks"] == results["n_samples"] // blocks["homogeneity"]
    assert blocks["n_blocks"] > 30


def test_variable_constant_within_blocks():
    """A condition that is the same in all grid cells of a time step makes the
    block regression singular; the pseudo-inverse is used then."""
    rng = np.random.default_rng(0)
    T, H, W = 200, 6, 7
    # e.g. precipitation: dry everywhere for ten time steps
    P = np.maximum(rng.standard_normal((T, H, W)), 0)
    P[50:60] = 0
    Y = rng.standard_normal((T, H, W))
    Y[1:] += 0.8 * P[:-1]
    X = rng.standard_normal((T, H, W))
    X[1:] += 0.8 * Y[:-1]
    for pattern in ("time", "space-time"):
        results = gldf.run_gldf(np.stack([P, Y, X], axis=-1), pattern=pattern)
        assert results["graph"][0, 1, 1] == "-->" and results["graph"][1, 2, 1] == "-->"
    G = np.repeat(rng.standard_normal(T)[:, None, None], H * W, axis=1).reshape(T, H, W)
    X = rng.standard_normal((T, H, W))
    Y = rng.standard_normal((T, H, W))
    # with several time steps per block the common variable can be tested
    G2 = G.copy()
    Y2 = Y.copy()
    Y2[1:] += 0.8 * G[:-1]
    results = gldf.run_gldf(np.stack([X, Y2, G2], axis=-1), pattern="space-time", block_shape=(10, 3, 3))
    assert results["graph"][2, 1, 1] == "-->"


def test_hilbert_order_keeps_proportions():
    rng = np.random.default_rng(0)
    coords = np.stack([rng.random(2000) * 1000, rng.random(2000)], axis=1)
    path = coords[np.argsort(gldf.hilbert_order(coords))]
    # an elongated region: consecutive locations are close in kilometres
    assert np.mean(np.abs(np.diff(path[:, 0]))) < 5


def test_too_few_samples():
    data, _ = _ts_regime(1, N=15)
    with pytest.raises(ValueError, match="Too few samples"):
        gldf.run_gldf(data)


def test_parcorr_pvalue_of_mean_global_regression():
    """pvalue_of_mean returns a p-value also with force_regression_global."""
    from tigramite.gldf.cit import ParCorr
    for force in [False, True]:
        cit = ParCorr(force_regression_global=force)
        p_dep = cit.pvalue_of_mean(0.1, block_size=20, block_count=10, dim_Z=1)
        p_ind = cit.pvalue_of_mean(0.0, block_size=20, block_count=10, dim_Z=1)
        assert 0. < p_dep < p_ind <= 1.
