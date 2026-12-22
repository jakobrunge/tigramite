"""Tests of TS-BOSS (tigramite.further_methods.tsboss)."""
import itertools

import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.further_methods.tsboss import TSBOSS, _BIC, _QRBIC
from tigramite.toymodels import structural_causal_processes as toys


def lin(x):
    return x


def var_data(N, T, a, seed, coup=0.4):
    """Chain X0 -> X1 -> ... at lag 1 with autodependence a."""
    rng = np.random.default_rng(seed)
    X = np.zeros((T + 2000, N))
    e = rng.standard_normal(X.shape)
    for t in range(1, len(X)):
        X[t] = a * X[t - 1] + e[t]
        X[t, 1:] += coup * X[t - 1, :-1]
    return X[2000:]


def scp_data(seed, N=4, L=5, T=500, max_lag=1, contemp_fraction=0.6):
    links, noises = toys.generate_structural_causal_process(
        N=N, L=L, contemp_fraction=contemp_fraction, max_lag=max_lag,
        seed=seed, noise_seed=seed)
    if not toys.check_stationarity(links):
        pytest.skip("non-stationary model")
    data, _ = toys.structural_causal_process(links, T=T, noises=noises,
                                             seed=seed)
    return links, data


# True model: X0 -> X1 -> X2 contemporaneously, X3(t-1) -> X2, and
# autodependencies of X2 and X3. X0 - X1 is unoriented in the CPDAG.
LINKS = {0: [],
         1: [((0, 0), 0.6, lin)],
         2: [((2, -1), 0.5, lin), ((1, 0), 0.6, lin), ((3, -1), 0.5, lin)],
         3: [((3, -1), 0.5, lin)]}


def _model_data(T=3000, seed=1):
    data, _ = toys.structural_causal_process(LINKS, T=T, seed=seed)
    return data


def test_qr_and_cholesky_scores_agree():
    data = TSBOSS(pp.DataFrame(var_data(4, 3000, 0.5, 0)))._window_data(2)
    bic, qrbic = _BIC(data), _QRBIC(data)
    p = data.shape[1]
    diff = max(abs(bic.score(p - 1, list(Z)) - qrbic.score(p - 1, list(Z)))
               for k in range(5)
               for Z in itertools.combinations(range(p - 1), k))
    assert diff < 1e-10


def test_qrbic_is_gaussian_bic():
    """The score is -1/2 log(residual variance) - |Z| pd/4 log(n)/n."""
    data = TSBOSS(pp.DataFrame(var_data(3, 500, 0.5, 1)))._window_data(1)
    std = (data - data.mean(0)) / data.std(0)
    n = len(data)
    Z = [0, 2, 4]
    beta = np.linalg.lstsq(std[:, Z], std[:, 5], rcond=None)[0]
    res = std[:, 5] - std[:, Z] @ beta
    expected = -0.5 * np.log(res @ res / n) - 3 * 1.5 / 4 * np.log(n) / n
    assert np.isclose(_QRBIC(data, 1.5).score(5, Z), expected)


@pytest.mark.parametrize("seed", range(5))
def test_same_graph_for_both_scores(seed):
    data = var_data(5, 1000, 0.5, seed)
    graphs = [TSBOSS(pp.DataFrame(data)).run_tsboss(
        tau_max=2, score=score, seed=seed)['graph']
        for score in ('cholesky', 'qr')]
    np.testing.assert_array_equal(graphs[0], graphs[1])


def test_near_unit_root():
    data = var_data(5, 8000, 0.999, 100)
    res = TSBOSS(pp.DataFrame(data)).run_tsboss(tau_max=3, seed=0)
    for j in range(1, 5):
        assert res['graph'][j - 1, j, 1] == '-->'


def test_recovers_cpdag():
    model = TSBOSS(pp.DataFrame(_model_data()))
    res = model.run_tsboss(tau_max=1, seed=0)
    true_dag = toys.links_to_graph(LINKS, tau_max=1)
    np.testing.assert_array_equal(model.dag, true_dag)
    cpdag = res['graph']
    np.testing.assert_array_equal(cpdag, model.get_cpdag_from_dag(true_dag))
    # X0 - X1 is unoriented, X1 -> X2 is compelled by X3(t-1) -> X2
    assert cpdag[0, 1, 0] == 'o-o' and cpdag[1, 0, 0] == 'o-o'
    assert cpdag[1, 2, 0] == '-->' and cpdag[2, 1, 0] == '<--'
    assert sorted(model.all_parents[2]) == [(1, 0), (2, -1), (3, -1)]
    # val_matrix: partial correlations of the links, symmetric at lag 0
    val = res['val_matrix']
    assert np.all(val[cpdag == ''] == 0.)
    assert np.all(val[cpdag != ''] > 0.2)
    np.testing.assert_allclose(val[:, :, 0], val[:, :, 0].T)


def test_dag_output():
    res = TSBOSS(pp.DataFrame(_model_data())).run_tsboss(
        tau_max=1, output='dag', seed=0)
    np.testing.assert_array_equal(res['graph'],
                                  toys.links_to_graph(LINKS, tau_max=1))


def _best_score(scorer, N, n_lagged):
    """Maximal score over all orders of the contemporaneous nodes and all
    parent sets (brute force)."""
    best = -np.inf
    for perm in itertools.permutations(range(n_lagged, n_lagged + N)):
        total = 0.
        for k, v in enumerate(perm):
            cand = list(range(n_lagged)) + list(perm[:k])
            total += max(scorer.score(v, list(Z))
                         for r in range(len(cand) + 1)
                         for Z in itertools.combinations(cand, r))
        best = max(best, total)
    return best


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5])
def test_score_is_optimal_on_small_windows(seed):
    _, data = scp_data(seed, T=200)
    model = TSBOSS(pp.DataFrame(data))
    res = model.run_tsboss(tau_max=1, output='dag', seed=seed)
    scorer = _QRBIC(model._window_data(1))
    assert np.isclose(res['score'], _best_score(scorer, 4, 4))
    # the returned score is the score of the returned DAG
    total = 0.
    for j in range(4):
        parents = [(1 + lag) * 4 + i for (i, lag) in model.all_parents[j]]
        total += scorer.score(4 + j, parents)
    assert np.isclose(res['score'], total)


def test_penalty_discount():
    data = var_data(4, 300, 0.5, 1)
    n_links = []
    for pd_ in (0.5, 2., 20.):
        res = TSBOSS(pp.DataFrame(data)).run_tsboss(
            tau_max=2, penalty_discount=pd_, seed=0)
        n_links.append((res['graph'] != '').sum())
    assert n_links[0] >= n_links[1] >= n_links[2]
    assert n_links[0] > n_links[2]


def test_seed_reproducible():
    _, data = scp_data(3, N=6, L=9)
    graphs = [TSBOSS(pp.DataFrame(data)).run_tsboss(tau_max=1, seed=5)['graph']
              for _ in range(2)]
    np.testing.assert_array_equal(graphs[0], graphs[1])


def _assumptions(tau_max, N=4, drop=(), set_links=None):
    la = {j: {} for j in range(N)}
    for j in range(N):
        for i in range(N):
            for tau in range(tau_max + 1):
                if i == j and tau == 0:
                    continue
                la[j][(i, -tau)] = 'o?o' if tau == 0 else '-?>'
    for (i, j, tau) in drop:
        del la[j][(i, -tau)]
        if tau == 0:
            del la[i][(j, 0)]
    for (i, j, tau), link in (set_links or {}).items():
        la[j][(i, -tau)] = link
        if tau == 0:
            la[i][(j, 0)] = {'-->': '<--', '-?>': '<?-', 'o-o': 'o-o',
                             'o?o': 'o?o'}[link]
    return la


def test_link_assumptions_absent_links():
    model = TSBOSS(pp.DataFrame(_model_data()))
    la = _assumptions(1, drop=[(3, 2, 1), (0, 1, 0)])
    res = model.run_tsboss(tau_max=1, link_assumptions=la, seed=0)
    assert res['graph'][3, 2, 1] == ''
    assert res['graph'][0, 1, 0] == '' and res['graph'][1, 0, 0] == ''


def test_link_assumptions_required_links():
    """Links with middle mark '-' are in the graph even without dependence."""
    model = TSBOSS(pp.DataFrame(_model_data()))
    la = _assumptions(1, set_links={(0, 3, 1): '-->', (3, 0, 0): 'o-o',
                                    (1, 3, 0): '-->'})
    res = model.run_tsboss(tau_max=1, link_assumptions=la, seed=0)
    graph = res['graph']
    assert graph[0, 3, 1] == '-->'
    assert graph[3, 0, 0] != ''
    assert graph[1, 3, 0] == '-->' and graph[3, 1, 0] == '<--'
    assert (1, 0) in model.all_parents[3]


def test_link_assumptions_orientation_kept():
    """X0 - X1 is unoriented without knowledge; '-?>' orients it, and the
    orientation is in the DAG and kept in the CPDAG."""
    data = _model_data()
    for link, (tail, head) in (('-?>', (0, 1)), ('-->', (0, 1))):
        model = TSBOSS(pp.DataFrame(data))
        la = _assumptions(1, set_links={(0, 1, 0): link})
        graph = model.run_tsboss(tau_max=1, link_assumptions=la,
                                 seed=0)['graph']
        assert graph[tail, head, 0] == '-->' and graph[head, tail, 0] == '<--'
    # reversed knowledge X1 -> X0 gives a DAG with X1 -> X0 (same class)
    model = TSBOSS(pp.DataFrame(data))
    la = _assumptions(1, set_links={(1, 0, 0): '-?>'})
    graph = model.run_tsboss(tau_max=1, link_assumptions=la, seed=0)['graph']
    assert graph[1, 0, 0] == '-->'
    assert model.dag[1, 0, 0] == '-->' and model.dag[1, 2, 0] == '-->'


def test_knowledge_ordering_respected_in_search():
    """With a chain of known orientations the search never visits orders that
    contradict them."""
    _, data = scp_data(3, N=6, L=9)
    la = _assumptions(1, N=6, set_links={(5, 0, 0): '-->', (0, 3, 0): '-->'})
    model = TSBOSS(pp.DataFrame(data))
    res = model.run_tsboss(tau_max=1, link_assumptions=la, seed=0,
                           output='dag')
    assert res['graph'][5, 0, 0] == '-->' and res['graph'][0, 3, 0] == '-->'


def test_tau_min():
    model = TSBOSS(pp.DataFrame(_model_data()))
    res = model.run_tsboss(tau_min=1, tau_max=1, seed=0)
    assert np.all(res['graph'][:, :, 0] == '')
    assert res['graph'][3, 2, 1] == '-->'


def test_tau_max_zero():
    res = TSBOSS(pp.DataFrame(_model_data())).run_tsboss(tau_max=0, seed=0)
    assert res['graph'].shape == (4, 4, 1)
    assert res['graph'][0, 1, 0] != '' and res['graph'][1, 2, 0] != ''


def test_missing_values_and_mask():
    data = _model_data()
    data_missing = data.copy()
    data_missing[100:110, 1] = 999.
    df = pp.DataFrame(data_missing, missing_flag=999.)
    res = TSBOSS(df).run_tsboss(tau_max=1, seed=0)
    assert res['graph'][1, 2, 0] == '-->'
    mask = np.zeros(data.shape, dtype=bool)
    mask[100:110, 1] = True
    model = TSBOSS(pp.DataFrame(data, mask=mask), mask_type='xy')
    assert len(model._window_data(1)) < len(data) - 1
    model_nomask = TSBOSS(pp.DataFrame(data, mask=mask))
    assert len(model_nomask._window_data(1)) == len(data) - 1


def test_multiple_datasets():
    data = {0: _model_data(T=1500, seed=1), 1: _model_data(T=1500, seed=2)}
    df = pp.DataFrame(data, analysis_mode='multiple')
    model = TSBOSS(df)
    model.run_tsboss(tau_max=1, seed=0)
    np.testing.assert_array_equal(model.dag,
                                  toys.links_to_graph(LINKS, tau_max=1))


def test_bootstrap_and_sliding_windows():
    model = TSBOSS(pp.DataFrame(_model_data(T=1000)))
    boot = model.run_bootstrap_of(
        'run_tsboss', {'tau_max': 1, 'seed': 0}, boot_samples=5, seed=1)
    assert boot['summary_results']['most_frequent_links'][1, 2, 0] == '-->'
    win = model.run_sliding_window_of(
        'run_tsboss', {'tau_max': 1, 'seed': 0}, window_step=400,
        window_length=500)
    assert win['window_results']['graph'].shape[1:] == (4, 4, 2)


@pytest.mark.parametrize("kwargs, match", [
    ({'tau_min': 2, 'tau_max': 1}, 'tau_min'),
    ({'penalty_discount': -1}, 'penalty_discount'),
    ({'score': 'bdeu'}, 'score'),
    ({'output': 'pag'}, 'output'),
])
def test_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        TSBOSS(pp.DataFrame(_model_data(T=100))).run_tsboss(**kwargs)


def test_invalid_mask_type_and_constant_variable():
    with pytest.raises(ValueError, match='mask_type'):
        TSBOSS(pp.DataFrame(_model_data(T=100)), mask_type='z')
    data = _model_data(T=100)
    data[:, 2] = 1.
    with pytest.raises(ValueError, match='non-constant'):
        TSBOSS(pp.DataFrame(data)).run_tsboss(tau_max=1)


def test_get_cpdag_from_dag_with_knowledge():
    model = TSBOSS(pp.DataFrame(_model_data(T=100)))
    dag = toys.links_to_graph(LINKS, tau_max=1)
    la = _assumptions(1, set_links={(0, 1, 0): '-?>'})
    cpdag = model.get_cpdag_from_dag(dag, link_assumptions=la)
    assert cpdag[0, 1, 0] == '-->'
    la = _assumptions(1, set_links={(1, 0, 0): '-?>'})
    with pytest.raises(ValueError, match='contradicts'):
        model.get_cpdag_from_dag(dag, link_assumptions=la)
