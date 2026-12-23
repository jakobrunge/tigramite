"""Tests for PAC-PCMCI+ and SAC-PCMCI+ (EndogenousContextPCMCIplus)."""
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.endogenous_contexts import (
    EndogenousContextPCMCIplus,
    _ContextAdaptiveTest,
)
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.regressionCI import RegressionCI
from tigramite.pcmciplus import PCMCIplus


def fast_context(T=1500, seed=0):
    """Context C(t) = 1(X(t-1) + Y(t) + noise > 0) switches Y(t-1) -> Z(t).

    Splitting by C(t) conditions on a common effect of X(t-1) and Y(t).
    """
    rng = np.random.default_rng(seed)
    X, Y, Z, C = (np.zeros(T) for _ in range(4))
    for t in range(1, T):
        X[t] = 0.6 * X[t - 1] + rng.normal()
        Y[t] = 0.6 * Y[t - 1] + rng.normal()
        C[t] = float(X[t - 1] + Y[t] + 0.5 * rng.normal() > 0)
        Z[t] = (0.5 * Z[t - 1] + (C[t - 1] == 1) * 0.8 * Y[t - 1]
                + 0.5 * C[t - 1] + rng.normal())
    return np.column_stack([X, Y, Z, C])[100:]


def persistent_context(T=2000, seed=0):
    """Persistent context (Markov switching driven by X(t-1) + W(t-1)) that
    switches X(t-1) -> Y(t). Variables X, W, Y, C."""
    rng = np.random.default_rng(seed)
    X, W, Y, C = (np.zeros(T) for _ in range(4))
    for t in range(1, T):
        X[t] = 0.7 * X[t - 1] + rng.normal()
        W[t] = 0.7 * W[t - 1] + rng.normal()
        drive = X[t - 1] + W[t - 1]
        if C[t - 1] == 0:
            C[t] = float(rng.random() < (0.15 if drive > 1.5 else 0.005))
        else:
            C[t] = float(rng.random() > (0.15 if drive < -1.5 else 0.005))
        Y[t] = (0.5 * Y[t - 1] + (C[t - 1] == 1) * 0.8 * X[t - 1]
                + 0.5 * C[t - 1] + rng.normal())
    return np.column_stack([X, W, Y, C])[100:]


def dataframe(data, context=3, **kwargs):
    data_type = np.zeros(data.shape, dtype=int)
    data_type[:, context] = 1
    return pp.DataFrame(data, data_type=data_type, **kwargs)


def system_links(graph, context=3):
    return {(int(i), int(j), int(tau))
            for i, j, tau in zip(*np.where(graph != ''))
            if (tau > 0 or i < j) and context not in (i, j)}


TRUTH = {0.0: {(0, 0, 1), (1, 1, 1), (2, 2, 1)},
         1.0: {(0, 0, 1), (1, 1, 1), (2, 2, 1), (1, 2, 1)}}


@pytest.fixture(scope='module')
def fast_data():
    return fast_context(seed=1)


def test_sac_fast_context(fast_data):
    model = EndogenousContextPCMCIplus(dataframe(fast_data), ParCorr(),
                                       context_vars=3)
    results = model.run_sac_pcmciplus(tau_max=2, pc_alpha=0.01)
    assert set(results['graphs']) == {0.0, 1.0}
    assert results['assumption'] == 'sparsity'
    for c, graph in results['graphs'].items():
        assert system_links(graph) == TRUTH[c]
        assert results['val_matrices'][c].shape == graph.shape
        # The context is found as a parent of Z and as a child of X
        assert graph[3, 2, 1] == '-->'
        assert graph[0, 3, 1] == '-->'


@pytest.mark.parametrize('method', ['run_pac_pcmciplus', 'run_sac_pcmciplus'])
def test_persistent_context(method):
    data = persistent_context()
    model = EndogenousContextPCMCIplus(dataframe(data), ParCorr(),
                                       context_vars=3)
    results = getattr(model, method)(tau_max=2, pc_alpha=0.01)
    truth = {0.0: {(0, 0, 1), (1, 1, 1), (2, 2, 1)},
             1.0: {(0, 0, 1), (1, 1, 1), (2, 2, 1), (0, 2, 1)}}
    for c, graph in results['graphs'].items():
        assert system_links(graph) == truth[c]
        # X and W drive the context
        assert graph[0, 3, 1] == '-->' and graph[1, 3, 1] == '-->'
    # Pooled PCMCI+ finds X(t-1) -> Y(t) in both contexts
    pooled = model.run_pcmciplus(tau_max=2, pc_alpha=0.01)['graph']
    assert (0, 2, 1) in system_links(pooled)


def test_naive_split_has_selection_bias(fast_data):
    # Masking the samples by context links X and Y: the reason for the
    # adaptive tests
    C = fast_data[:, 3]
    mask = np.repeat((C != 0.0)[:, None], 4, axis=1)
    graph = PCMCIplus(pp.DataFrame(fast_data, mask=mask),
                      ParCorr(mask_type='y')).run_pcmciplus(
                      tau_max=2, pc_alpha=0.01)['graph']
    assert any(link[:2] in [(0, 1), (1, 0)] for link in system_links(graph))


def test_pc1_phase_pools_and_mci_phase_splits(fast_data, monkeypatch):
    model = EndogenousContextPCMCIplus(dataframe(fast_data), ParCorr(),
                                       context_vars=3)
    calls = []
    original = _ContextAdaptiveTest._context_specific_test

    def spy(self, X, Y, Z, fixed, **kwargs):
        calls.append(fixed)
        return original(self, X, Y, Z, fixed, **kwargs)

    monkeypatch.setattr(_ContextAdaptiveTest, '_context_specific_test', spy)
    model.run_pc1_phase(tau_max=2, pc_alpha=0.01)
    assert calls == []
    model.run_sac_pcmciplus(tau_max=2, pc_alpha=0.01)
    assert calls and all(var == 3 for fixed in calls for var, _ in fixed)
    assert not model.cond_ind_test.use_context


@pytest.mark.parametrize('assumption', ['persistence', 'sparsity'])
def test_context_specific_test_uses_the_right_samples(fast_data, assumption):
    df = dataframe(fast_data)
    test = _ContextAdaptiveTest(ParCorr(), RegressionCI(), [3])
    test.set_dataframe(df)
    test.use_context = True
    test.assumption = assumption
    test.context_values = {3: 1.0}
    tau_max = 2
    X, Y, Z = [(1, -1)], [(2, 0)], [(2, -1), (3, -1)]
    val, pval = test.run_test(X, Y, Z, tau_max=tau_max)

    # By hand: samples t with C(t-1) = 1 (sparsity) or C(t), C(t-1), C(t-2)
    # = 1 (persistence); the context is removed from Z
    T = len(fast_data)
    t = np.arange(2 * tau_max, T)
    C = fast_data[:, 3]
    if assumption == 'sparsity':
        keep = C[t - 1] == 1
    else:
        keep = (C[t] == 1) & (C[t - 1] == 1) & (C[t - 2] == 1)
    t = t[keep]
    x, y, z = fast_data[t - 1, 1:2], fast_data[t, 2:3], fast_data[t - 1, 2:3]
    expected = ParCorr().run_test_raw(x, y, z)
    if assumption == 'persistence':
        # Only lagged context nodes in Z: also the test on all samples
        # (Algorithm 1, line 10); the larger p-value counts
        pooled = ParCorr()
        pooled.set_dataframe(df)
        pooled = pooled.run_test(X, Y, Z, tau_max=tau_max)
        if pooled[1] > expected[1]:
            expected = pooled
    np.testing.assert_allclose((val, pval), expected)


def test_pac_without_pooled_test_if_context_is_contemporaneous(fast_data):
    df = dataframe(fast_data)
    test = _ContextAdaptiveTest(ParCorr(), RegressionCI(), [3])
    test.set_dataframe(df)
    test.use_context = True
    test.assumption = 'persistence'
    test.context_values = {3: 0.0}
    tau_max = 2
    X, Y, Z = [(1, -1)], [(2, 0)], [(3, 0), (2, -1)]
    val, pval = test.run_test(X, Y, Z, tau_max=tau_max)
    T = len(fast_data)
    t = np.arange(2 * tau_max, T)
    C = fast_data[:, 3]
    t = t[(C[t] == 0) & (C[t - 1] == 0) & (C[t - 2] == 0)]
    x, y, z = fast_data[t - 1, 1:2], fast_data[t, 2:3], fast_data[t - 1, 2:3]
    np.testing.assert_allclose((val, pval), ParCorr().run_test_raw(x, y, z))


def test_context_persistence():
    data = np.zeros((12, 2))
    data[:, 0] = np.arange(12)
    data[:, 1] = [0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1]
    model = EndogenousContextPCMCIplus(dataframe(data, context=1), ParCorr(),
                                       context_vars=1)
    persistence = model.get_context_persistence(window=3)
    # Windows of 3 steps: 10; constant 0: 1 + 2, constant 1: 1
    assert persistence[0.0]['delta'] == pytest.approx(3 / 10)
    assert persistence[1.0]['delta'] == pytest.approx(1 / 10)
    assert persistence[0.0]['run_lengths'].tolist() == [3, 4]
    assert persistence[1.0]['run_lengths'].tolist() == [2, 3]
    with pytest.raises(ValueError, match="window"):
        model.get_context_persistence()


def test_tests_with_context_in_x_or_y_use_mixed_test(fast_data):
    df = dataframe(fast_data)
    test = _ContextAdaptiveTest(ParCorr(), RegressionCI(), [3])
    test.set_dataframe(df)
    test.use_context = True
    test.context_values = {3: 1.0}
    expected = RegressionCI()
    expected.set_dataframe(df)
    for X, Y, Z in [([(3, -1)], [(2, 0)], [(2, -1)]),
                    ([(0, -1)], [(3, 0)], [(3, -1)])]:
        np.testing.assert_allclose(test.run_test(X, Y, Z, tau_max=2),
                                   expected.run_test(X, Y, Z, tau_max=2))


def test_several_context_variables():
    rng = np.random.default_rng(1)
    T = 800
    data = rng.normal(size=(T, 4))
    data[:, 2] = (data[:, 0] > 0).astype(float)
    data[:, 3] = (rng.random(T) > 0.5).astype(float)
    data_type = np.zeros(data.shape, dtype=int)
    data_type[:, 2:] = 1
    model = EndogenousContextPCMCIplus(
        pp.DataFrame(data, data_type=data_type), ParCorr(),
        context_vars=[2, 3])
    assert model.get_context_values() == [(0.0, 0.0), (0.0, 1.0),
                                          (1.0, 0.0), (1.0, 1.0)]
    results = model.run_sac_pcmciplus(context_values=[(0.0, 1.0)],
                                      tau_max=1, pc_alpha=0.01)
    assert list(results['graphs']) == [(0.0, 1.0)]
    with pytest.raises(ValueError, match="one value per context variable"):
        model.run_sac_pcmciplus(context_values=[0.0], tau_max=1)


def test_missing_values(fast_data):
    data = fast_data.copy()
    data[200:230, 1] = 999.
    df = dataframe(data, missing_flag=999.)
    model = EndogenousContextPCMCIplus(df, ParCorr(), context_vars=3)
    results = model.run_sac_pcmciplus(tau_max=2, pc_alpha=0.01)
    for c, graph in results['graphs'].items():
        assert system_links(graph) == TRUTH[c]


def test_errors(fast_data):
    with pytest.raises(ValueError, match="data_type"):
        EndogenousContextPCMCIplus(pp.DataFrame(fast_data), ParCorr(),
                                   context_vars=3)
    with pytest.raises(ValueError, match="not discrete"):
        EndogenousContextPCMCIplus(dataframe(fast_data, context=0),
                                   ParCorr(), context_vars=3)
    model = EndogenousContextPCMCIplus(dataframe(fast_data), ParCorr(),
                                       context_vars=3)
    with pytest.raises(ValueError, match="single value"):
        model.run_pac_pcmciplus(tau_max=1, pc_alpha=[0.01, 0.05])
    # A context value that does not occur leaves too few samples
    with pytest.raises(ValueError, match="too few"):
        model.run_sac_pcmciplus(context_values=[5.0], tau_max=2,
                                pc_alpha=0.01)
    assert not model.cond_ind_test.use_context
    vector_df = pp.DataFrame(fast_data, data_type=np.ones(fast_data.shape),
                             vector_vars={0: [(0, 0), (1, 0)], 1: [(2, 0)],
                                          2: [(3, 0)]})
    with pytest.raises(NotImplementedError, match="vector_vars"):
        EndogenousContextPCMCIplus(vector_df, ParCorr(), context_vars=2)
