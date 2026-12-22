"""Tests of SVAR-FCI and SVAR-RFCI (tigramite.further_methods)."""
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.independence_tests.oracle_conditional_independence import OracleCI
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.lpcmci import LPCMCI
from tigramite.further_methods.svarfci import SVARFCI
from tigramite.further_methods.svarrfci import SVARRFCI
from tigramite.toymodels import structural_causal_processes as toys

METHODS = [(SVARFCI, 'run_svarfci'), (SVARRFCI, 'run_svarrfci')]


def lin(x):
    return x


def _run(cls, method, dataframe, test, **kwargs):
    return getattr(cls(dataframe, test), method)(**kwargs)


@pytest.mark.parametrize("cls, method", METHODS)
@pytest.mark.parametrize("seed", [1, 4, 5, 6])
def test_oracle_equals_lpcmci(cls, method, seed):
    """On these models SVAR-FCI, SVAR-RFCI and LPCMCI give the same PAG with
    an oracle."""
    links, _ = toys.generate_structural_causal_process(
        N=5, L=6, contemp_fraction=0.4, max_lag=1, seed=seed, noise_seed=seed)
    if not toys.check_stationarity(links):
        pytest.skip("non-stationary model")
    df = pp.DataFrame(np.random.randn(20, 4))

    def oracle():
        return OracleCI(links=links, observed_vars=[0, 1, 2, 3], tau_max=2)

    expected = LPCMCI(df, oracle()).run_lpcmci(tau_max=2)['graph']
    graph = _run(cls, method, df, oracle(), tau_max=2)['graph']
    np.testing.assert_array_equal(graph, expected)


# X0(t-1) -> X1 <- L -> X2 with latent L = X3, and autodependencies
LINKS = {0: [((0, -1), 0.5, lin)],
         1: [((1, -1), 0.4, lin), ((0, -1), 0.6, lin), ((3, 0), 0.6, lin)],
         2: [((2, -1), 0.4, lin), ((3, 0), 0.6, lin)],
         3: [((3, -1), 0.5, lin)]}


def _data(T=5000, seed=1):
    data, _ = toys.structural_causal_process(LINKS, T=T, seed=seed)
    return pp.DataFrame(data[:, :3])


def _true_pag(tau_max=1):
    oracle = OracleCI(links=LINKS, observed_vars=[0, 1, 2], tau_max=2)
    return LPCMCI(pp.DataFrame(np.random.randn(20, 3)),
                  oracle).run_lpcmci(tau_max=tau_max)['graph']


@pytest.mark.parametrize("cls, method", METHODS)
def test_parcorr_recovers_pag(cls, method):
    res = _run(cls, method, _data(), ParCorr(), tau_max=1)
    graph = res['graph']
    true_pag = _true_pag()
    np.testing.assert_array_equal(graph, true_pag)
    # X0(t-1) o-> X1 <-o X2: the collider at X1 is oriented
    assert graph[0, 1, 1] == 'o->' and graph[2, 1, 0] == 'o->'
    assert res['p_matrix'].shape == res['val_matrix'].shape == graph.shape
    assert res['p_matrix'][0, 1, 1] < 0.01
    assert res['p_matrix'][0, 2, 1] > 0.01


def _assumptions(N=3, tau_max=1):
    return {j: {(i, -tau): ('o?o' if tau == 0 else 'o?>')
                for i in range(N) for tau in range(tau_max + 1)
                if not (i == j and tau == 0)} for j in range(N)}


@pytest.mark.parametrize("cls, method", METHODS)
def test_link_assumptions(cls, method):
    la = _assumptions()
    # absent link: X0(t-1) -> X1 is not in the graph
    del la[1][(0, -1)]
    # known link: X0(t-1) -> X2 exists although independent
    la[2][(0, -1)] = '-->'
    la_copy = {j: dict(links) for j, links in la.items()}
    graph = _run(cls, method, _data(), ParCorr(), tau_max=1,
                 link_assumptions=la)['graph']
    assert graph[0, 1, 1] == ''
    assert graph[0, 2, 1] == '-->'
    # the dictionary passed is not modified
    assert la == la_copy


@pytest.mark.parametrize("cls, method", METHODS)
def test_link_assumptions_contemporaneous(cls, method):
    la = _assumptions()
    # known contemporaneous link X0 o-o X2 (independent in the data) and the
    # absent link X1 - X2
    la[0][(2, 0)] = la[2][(0, 0)] = 'o-o'
    del la[1][(2, 0)]
    del la[2][(1, 0)]
    graph = _run(cls, method, _data(), ParCorr(), tau_max=1,
                 link_assumptions=la)['graph']
    assert graph[0, 2, 0] != '' and graph[2, 0, 0] != ''
    assert graph[1, 2, 0] == '' and graph[2, 1, 0] == ''


@pytest.mark.parametrize("cls, method", METHODS)
def test_tau_min(cls, method):
    res = _run(cls, method, _data(), ParCorr(), tau_min=1, tau_max=1)
    assert np.all(res['graph'][:, :, 0] == '')
    assert res['graph'][0, 1, 1].endswith('->')
    offdiag = ~np.eye(3, dtype=bool)
    assert np.all(res['p_matrix'][:, :, 0][offdiag] == 1.)


@pytest.mark.parametrize("cls, method", METHODS)
def test_bootstrap_and_sliding_windows(cls, method):
    model = cls(_data(T=600), ParCorr())
    boot = model.run_bootstrap_of(method, {'tau_max': 1}, boot_samples=4,
                                  seed=2)
    assert boot['summary_results']['most_frequent_links'].shape == (3, 3, 2)
    win = model.run_sliding_window_of(method, {'tau_max': 1},
                                      window_step=200, window_length=300)
    assert win['window_results']['graph'].shape[1:] == (3, 3, 2)


@pytest.mark.parametrize("cls, method", METHODS)
@pytest.mark.parametrize("kwargs", [{'tau_min': 2, 'tau_max': 1},
                                    {'pc_alpha': 1.5},
                                    {'pc_alpha': [0.01, 0.05]}])
def test_invalid_arguments(cls, method, kwargs):
    with pytest.raises(ValueError):
        _run(cls, method, _data(T=200), ParCorr(), **kwargs)


@pytest.mark.parametrize("cls, method", METHODS)
def test_wrong_method_name(cls, method):
    with pytest.raises(ValueError, match="run_lpcmci in LPCMCI"):
        cls(_data(T=200), ParCorr()).run_bootstrap_of(
            'run_lpcmci', {'tau_max': 1})
