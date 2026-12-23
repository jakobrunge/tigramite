"""Tests for the result object (tigramite.results) and the coded warnings
(tigramite.warning_codes)."""
import ast
import copy
import json
import os
import pickle
import re
import warnings

import numpy as np
import pytest

import tigramite
import tigramite.data_processing as pp
from tigramite import warning_codes
from tigramite.warning_codes import (REGISTRY, TigramiteWarning, DataWarning,
                                     ParameterWarning, AssumptionWarning,
                                     InterpretationWarning,
                                     TigramiteDeprecationWarning,
                                     TooFewSamplesWarning, PrecisionWarning)
from tigramite.results import CausalDiscoveryResult, DEFAULT_PC_ALPHA_GRID
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.oracle_conditional_independence import \
    OracleCI
from tigramite.pcmci import PCMCI, FullCI, BivCI
from tigramite.pcmciplus import PCMCIplus
from tigramite.pcalg import PCalg
from tigramite.lpcmci import LPCMCI
from tigramite.further_methods.svarfci import SVARFCI
from tigramite.further_methods.svarrfci import SVARRFCI
from tigramite.further_methods.tsboss import TSBOSS
from tigramite.further_methods.pcmci_omega import PCMCIOmega
from tigramite import plotting as tp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lin(x):
    return x


def _data(T=300, seed=3):
    rng = np.random.default_rng(seed)
    d = rng.standard_normal((T, 4))
    for t in range(2, T):
        d[t, 0] += 0.6 * d[t - 1, 0]
        d[t, 1] += 0.5 * d[t - 1, 1] + 0.6 * d[t, 0]
        d[t, 2] += 0.4 * d[t - 1, 2] + 0.5 * d[t, 1] + 0.5 * d[t, 3]
        d[t, 3] += 0.5 * d[t - 1, 3]
    return d


def _df(data=None, **kwargs):
    return pp.DataFrame(_data() if data is None else data,
                        var_names=['A', 'B', 'C', 'D'][:(4 if data is None
                                                         else data.shape[1])],
                        **kwargs)


def _codes(result):
    return [w['code'] for w in result.warnings]


def _run_quietly(run):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        result = run()
    return result, record


def _issued(record, code):
    return [w for w in record if str(w.message).startswith('[%s]' % code)]


# -- keys, type and compatibility --------------------------------------------

BASE = {'graph', 'p_matrix', 'val_matrix', 'conf_matrix', 'untestable_links'}
CPDAG = {'graph', 'p_matrix', 'val_matrix', 'sepsets', 'ambiguous_triples',
         'untestable_links'}

KEY_CASES = [
    ('run_mci', lambda: PCMCI(_df(), ParCorr()).run_mci(tau_max=2), BASE),
    ('run_mci val_only', lambda: PCMCI(_df(), ParCorr()).run_mci(
        tau_max=2, val_only=True), {'val_matrix', 'conf_matrix'}),
    ('get_lagged_dependencies', lambda: PCMCI(_df(), ParCorr()
                                               ).get_lagged_dependencies(
        tau_max=2), BASE),
    ('run_pcmci', lambda: PCMCI(_df(), ParCorr()).run_pcmci(tau_max=2), BASE),
    ('run_fullci', lambda: FullCI(_df(), ParCorr()).run_fullci(tau_max=2),
     BASE),
    ('run_bivci', lambda: BivCI(_df(), ParCorr()).run_bivci(tau_max=2), BASE),
    ('run_pcmciplus', lambda: PCMCIplus(_df(), ParCorr()).run_pcmciplus(
        tau_max=2), CPDAG | {'conf_matrix'}),
    ('run_pcmciplus list', lambda: PCMCIplus(_df(), ParCorr()).run_pcmciplus(
        tau_max=2, pc_alpha=[0.01, 0.05]),
     CPDAG | {'conf_matrix', 'optimal_alpha'}),
    ('run_pcalg', lambda: PCalg(_df(), ParCorr()).run_pcalg(tau_max=1),
     CPDAG),
    ('run_non_timeseries_version_of', lambda: PCalg(_df(), ParCorr()
                                                     ).run_non_timeseries_version_of(
        'run_pcalg', dict(pc_alpha=0.01)), CPDAG),
    ('run_optimize_alpha_of', lambda: PCalg(_df(), ParCorr()
                                             ).run_optimize_alpha_of(
        'run_pcalg', tau_max=1, pc_alpha=[0.01, 0.1], return_score=True),
     CPDAG | {'optimal_alpha', 'score'}),
    ('run_lpcmci', lambda: LPCMCI(_df(), ParCorr()).run_lpcmci(tau_max=2),
     {'graph', 'p_matrix', 'val_matrix', 'untestable_links'}),
    ('run_svarfci', lambda: SVARFCI(_df(), ParCorr()).run_svarfci(tau_max=2),
     {'graph', 'p_matrix', 'val_matrix', 'untestable_links'}),
    ('run_svarrfci', lambda: SVARRFCI(_df(), ParCorr()).run_svarrfci(
        tau_max=2), {'graph', 'p_matrix', 'val_matrix', 'untestable_links'}),
    ('run_tsboss', lambda: TSBOSS(_df()).run_tsboss(tau_max=2),
     {'graph', 'val_matrix', 'score'}),
    ('run_pcmciomega', lambda: PCMCIOmega(_df(), ParCorr()).run_pcmciomega(
        tau_max=2),
     {'omega', 'phase_graph', 'phase_p_matrix', 'phase_val_matrix', 'graph',
      'p_matrix', 'val_matrix', 'omega_scores', 'superset_results',
      'superset', 'untestable_links'}),
    ('run_bootstrap_of', lambda: PCMCIplus(_df(), ParCorr()).run_bootstrap_of(
        'run_pcmciplus', dict(tau_max=1), boot_samples=3, seed=1),
     {'summary_results', 'boot_results'}),
    ('run_sliding_window_of', lambda: PCMCI(_df(), ParCorr()
                                             ).run_sliding_window_of(
        'run_pcmci', dict(tau_max=1), window_step=100, window_length=200),
     {'summary_results', 'window_results'}),
]


@pytest.mark.parametrize('name, run, keys', KEY_CASES,
                         ids=[c[0] for c in KEY_CASES])
def test_keys_unchanged_and_type(name, run, keys):
    """The keys are those returned before 6.0 (inventory of the run
    methods); the type is a dict subclass."""
    result, _ = _run_quietly(run)
    assert set(result.keys()) == keys
    assert isinstance(result, dict)
    assert type(result) is CausalDiscoveryResult
    assert result.method.endswith(name.split()[0])
    assert result.schema_version == 1


def test_graph_types_per_method():
    cases = [(lambda: PCMCI(_df(), ParCorr()).run_pcmci(tau_max=1), 'ts-mci'),
             (lambda: PCMCIplus(_df(), ParCorr()).run_pcmciplus(tau_max=1),
              'ts-cpdag'),
             (lambda: LPCMCI(_df(), ParCorr()).run_lpcmci(tau_max=1),
              'ts-pag'),
             (lambda: TSBOSS(_df()).run_tsboss(tau_max=1), 'ts-cpdag'),
             (lambda: TSBOSS(_df()).run_tsboss(tau_max=1, output='dag'),
              'ts-dag'),
             (lambda: PCMCIOmega(_df(), ParCorr()).run_pcmciomega(tau_max=1),
              'ts-lagged'),
             (lambda: PCMCIplus(_df(), ParCorr()).run_bootstrap_of(
                 'run_pcmciplus', dict(tau_max=1), boot_samples=2, seed=1),
              'ts-cpdag')]
    for run, graph_type in cases:
        result, _ = _run_quietly(run)
        assert result.graph_type == graph_type


def test_methods_built_on_other_methods_unchanged():
    """PAC/SAC-PCMCI+ keep plain dictionaries in 6.0, also inside."""
    from tigramite.endogenous_contexts import EndogenousContextPCMCIplus
    rng = np.random.default_rng(0)
    data = rng.standard_normal((400, 3))
    data[:, 2] = (data[:, 2] > 0).astype(float)
    data_type = np.zeros(data.shape, dtype=int)
    data_type[:, 2] = 1
    model = EndogenousContextPCMCIplus(
        pp.DataFrame(data, data_type=data_type), ParCorr(), context_vars=2)
    result, _ = _run_quietly(lambda: model.run_sac_pcmciplus(
        tau_max=1, pc_alpha=0.01))
    assert type(result) is dict
    assert all(type(r) is dict for r in result['context_results'].values())


def test_nested_results_are_plain():
    result, _ = _run_quietly(lambda: PCMCIOmega(_df(), ParCorr()
                                                ).run_pcmciomega(tau_max=1))
    assert type(result['superset_results']) is dict
    result, _ = _run_quietly(lambda: PCMCIplus(_df(), ParCorr()
                                               ).run_bootstrap_of(
        'run_pcmciplus', dict(tau_max=1), boot_samples=2, seed=1))
    with pytest.raises(ValueError, match='summary_results'):
        result.links()


def test_results_on_instance_are_the_returned_object():
    model = PCMCIplus(_df(), ParCorr())
    result = model.run_pcmciplus(tau_max=1)
    assert model.results is result
    model = PCalg(_df(), ParCorr())
    result = model.run_pcalg(tau_max=1)
    assert model.pc_results is result


def test_pickle_and_deepcopy_keep_attributes():
    result, _ = _run_quietly(lambda: PCMCIplus(_df(), ParCorr()
                                               ).run_pcmciplus(tau_max=2))
    for copied in (pickle.loads(pickle.dumps(result)), copy.deepcopy(result)):
        assert type(copied) is CausalDiscoveryResult
        for attribute in ('method', 'graph_type', 'var_names', 'settings',
                          'provenance', 'warnings', 'schema_version'):
            assert getattr(copied, attribute) == getattr(result, attribute)
        assert list(copied) == list(result)
        assert (copied['graph'] == result['graph']).all()


def test_plotting_and_printing_take_the_result():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    model = PCMCI(_df(), ParCorr())
    result, _ = _run_quietly(lambda: model.run_pcmci(tau_max=2))
    tp.plot_graph(graph=result['graph'], val_matrix=result['val_matrix'],
                  var_names=result.var_names)
    tp.plot_time_series_graph(graph=result['graph'],
                              val_matrix=result['val_matrix'])
    tp.plot_lagfuncs(val_matrix=result['val_matrix'])
    plt.close('all')
    model.print_results(result)
    model.print_significant_links(p_matrix=result['p_matrix'],
                                  val_matrix=result['val_matrix'])
    graph, val = result['graph'], result['val_matrix']
    assert graph is result.get('graph') and val is result.get('val_matrix')
    assert {**result}.keys() == result.keys()


# -- settings and provenance ---------------------------------------------------

def test_settings_resolved():
    result, _ = _run_quietly(lambda: PCMCIplus(_df(), ParCorr()
                                               ).run_pcmciplus(
        tau_max=2, pc_alpha=[0.01, 0.05, 0.2]))
    assert result.settings['pc_alpha'] == result['optimal_alpha']
    assert result.settings['pc_alpha_grid'] == [0.01, 0.05, 0.2]
    assert result.settings['tau_max'] == 2
    assert result.settings['cond_ind_test']['class'] == 'ParCorr'
    assert result.settings['cond_ind_test']['significance'] == 'analytic'
    result, _ = _run_quietly(lambda: PCMCIplus(_df(), ParCorr()
                                               ).run_pcmciplus(
        tau_max=1, pc_alpha=None))
    assert result.settings['pc_alpha_grid'] == list(DEFAULT_PC_ALPHA_GRID)
    # 'automatic' falls back to True for the 'none' collider rule
    result, _ = _run_quietly(lambda: PCMCIplus(_df(), ParCorr()
                                               ).run_pcmciplus(
        tau_max=1, contemp_collider_rule='none',
        conflict_resolution='automatic'))
    assert result.settings['conflict_resolution'] is True
    # link assumptions are summarized
    la = {j: {(i, -1): '-?>' for i in range(4)} for j in range(4)}
    la[1][(0, 0)] = '-->'
    la[0][(1, 0)] = '<--'
    result, _ = _run_quietly(lambda: PCMCI(_df(), ParCorr()).run_pcmci(
        tau_max=1, link_assumptions=la))
    assert result.settings['link_assumptions'] == {
        'n_specified': 18, 'n_fixed': 2, 'n_undetermined': 16,
        'n_absent': 4 * 4 * 2 - 4 - 18}


def test_provenance():
    data = _data()
    r1, _ = _run_quietly(lambda: PCMCI(_df(data), ParCorr()).run_pcmci(
        tau_max=1))
    r2, _ = _run_quietly(lambda: PCMCI(_df(data.copy()), ParCorr()
                                       ).run_pcmci(tau_max=2))
    changed = data.copy()
    changed[0, 0] += 1e-12
    r3, _ = _run_quietly(lambda: PCMCI(_df(changed), ParCorr()).run_pcmci(
        tau_max=1))
    assert r1.provenance['data_sha256'] == r2.provenance['data_sha256']
    assert r1.provenance['data_sha256'] != r3.provenance['data_sha256']
    assert r1.provenance['data_shapes'] == {'0': [300, 4]}
    assert r1.provenance['tigramite'] == tigramite.__version__
    assert r1.provenance['timestamp'] is None
    assert r1.provenance['mask_sha256'] is None
    mask = np.zeros(data.shape, dtype=bool)
    mask[::5] = True
    r4, _ = _run_quietly(lambda: PCMCI(_df(data, mask=mask),
                                       ParCorr(mask_type='y')).run_pcmci(
        tau_max=1))
    assert r4.provenance['mask_type'] == 'y'
    assert len(r4.provenance['mask_sha256']) == 64


# -- serialization -------------------------------------------------------------

def _random_result(seed):
    rng = np.random.default_rng(seed)
    N, n_lags = 3, 3
    p = rng.random((N, N, n_lags))
    p[0, 1, 1] = np.nan
    p[1, 2, 2] = np.inf
    p[2, 0, 1] = -np.inf
    graph = np.full((N, N, n_lags), '', dtype='<U3')
    graph[0, 1, 1] = '-->'
    graph[0, 2, 0], graph[2, 0, 0] = 'o-o', 'o-o'
    result = CausalDiscoveryResult({
        'graph': graph, 'p_matrix': p, 'val_matrix': rng.standard_normal(
            (N, N, n_lags)),
        'conf_matrix': None,
        'sepsets': {((0, -1), 2): [(1, -1)], ((1, 0), 0): []},
        'ambiguous_triples': [((0, -1), 1, 2)],
        'untestable_links': [(0, 1, 2)],
        'optimal_alpha': np.float64(0.05),
        'score': float('nan'),
        'nested': {'a': {3: (1, 2)}, 'b': [np.inf, -np.inf, 1.5]},
        'flags': np.array([True, False]),
        'counts': np.arange(4, dtype=np.int32).reshape(2, 2)})
    result.method = 'Test.run'
    result.graph_type = 'ts-cpdag'
    result.var_names = ['x', 'y', 'z']
    result.settings = {'pc_alpha': 0.05, 'grid': [0.01, 0.05]}
    result.provenance = {'data_sha256': 'abc', 'timestamp': None}
    result.warnings = [{'code': 'TG201', 'category': 'ParameterWarning',
                        'message': 'm', 'remedy': 'r',
                        'context': {'links': [(0, 1, 2, '-->')],
                                    'tau_max': 2}}]
    return result


def _assert_same(a, b):
    assert type(a) is type(b), (a, b)
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == 'f')
    elif isinstance(a, dict):
        assert list(a.keys()) == list(b.keys())
        for key in a:
            _assert_same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_same(x, y)
    elif isinstance(a, float) and np.isnan(a):
        assert np.isnan(b)
    else:
        assert a == b


@pytest.mark.parametrize('seed', range(5))
def test_json_round_trip_is_exact(seed):
    result = _random_result(seed)
    text = result.to_json()
    assert 'NaN' not in text and 'Infinity' not in text
    decoded = json.loads(text)
    assert decoded['nonfinite_encoding'] == {'nan': None, 'inf': 'inf',
                                             '-inf': '-inf'}
    restored = CausalDiscoveryResult.from_json(text)
    _assert_same(dict(restored), dict(result))
    for attribute in ('method', 'graph_type', 'var_names', 'settings',
                      'provenance', 'warnings', 'schema_version'):
        _assert_same(getattr(restored, attribute), getattr(result, attribute))
    # not JSON-safe: values as they are
    plain = result.to_dict(json_safe=False)
    assert plain['results']['p_matrix'] is result['p_matrix']
    _assert_same(dict(CausalDiscoveryResult.from_dict(plain)), dict(result))


def test_json_round_trip_of_runs():
    for run in (lambda: PCMCIplus(_df(), ParCorr()).run_pcmciplus(tau_max=2),
                lambda: PCMCIOmega(_df(), ParCorr()).run_pcmciomega(tau_max=1),
                lambda: PCMCI(_df(), ParCorr(confidence='analytic')
                              ).run_pcmci(tau_max=1)):
        result, _ = _run_quietly(run)
        restored = CausalDiscoveryResult.from_json(result.to_json())
        _assert_same(dict(restored), dict(result))
        assert restored.warnings == result.warnings


def test_unrepresentable_values_raise():
    result = _random_result(0)
    result['object'] = object()
    with pytest.raises(TypeError, match='cannot be represented'):
        result.to_json()


# -- links against an independent oracle ----------------------------------------

def _reverse_oracle(mark):
    return mark[::-1].translate(str.maketrans('<>', '><'))


MARKS = {
    'ts-mci': ['-->', 'o-o', 'x-x'],
    'ts-cpdag': ['-->', 'o-o', 'x-x'],
    'ts-dag': ['-->'],
    'ts-pag': ['-->', 'o->', 'o-o', '<->', 'x->', 'x-x', 'x-o', 'o--', '---'],
    'ts-lagged': ['-->'],
}


def _random_graph(graph_type, seed, N=4, n_lags=3):
    rng = np.random.default_rng(seed)
    graph = np.full((N, N, n_lags), '', dtype='<U3')
    marks = MARKS[graph_type]
    for i in range(N):
        for j in range(N):
            for tau in range(n_lags):
                if rng.random() < 0.5:
                    continue
                if tau == 0:
                    if i == j or graph_type == 'ts-lagged':
                        continue
                    mark = marks[rng.integers(len(marks))]
                    if rng.random() < 0.5:
                        mark = _reverse_oracle(mark)
                    graph[i, j, 0] = mark
                    graph[j, i, 0] = _reverse_oracle(mark)
                elif graph_type in ('ts-pag',):
                    # lagged PAG marks never have an arrowhead at the
                    # earlier node, except '<->'
                    graph[i, j, tau] = rng.choice(['-->', 'o->', '<->'])
                else:
                    graph[i, j, tau] = '-->'
    return graph


@pytest.mark.parametrize('graph_type', sorted(MARKS))
@pytest.mark.parametrize('seed', range(8))
def test_links_reconstruct_the_graph(graph_type, seed):
    graph = _random_graph(graph_type, seed)
    rng = np.random.default_rng(100 + seed)
    val = rng.standard_normal(graph.shape)
    pval = rng.random(graph.shape)
    conf = rng.random(graph.shape + (2,))
    result = CausalDiscoveryResult({'graph': graph, 'val_matrix': val,
                                    'p_matrix': pval, 'conf_matrix': conf})
    result.graph_type = graph_type
    result.var_names = ['a', 'b', 'c', 'd']
    rebuilt = np.full(graph.shape, '', dtype='<U3')
    pairs = set()
    for link in result.links():
        s, t, lag = link.source, link.target, link.lag
        assert rebuilt[s, t, lag] == ''
        rebuilt[s, t, lag] = link.mark
        if lag == 0:
            rebuilt[t, s, 0] = _reverse_oracle(link.mark)
            assert frozenset((s, t)) not in pairs
            pairs.add(frozenset((s, t)))
            if link.mark != '-->':
                assert s < t
        assert link.mark == graph[s, t, lag]
        assert link.adjacent
        assert link.oriented == (link.mark == '-->')
        assert link.conflict == ('x' in (link.mark[0], link.mark[2]))
        assert link.val == val[s, t, lag] and link.pval == pval[s, t, lag]
        assert link.conf == (conf[s, t, lag, 0], conf[s, t, lag, 1])
        assert (link.source_name, link.target_name) == ('abcd'[s], 'abcd'[t])
    assert (rebuilt == graph).all()
    n_all = len(result.links(include_absent=True))
    N, _, n_lags = graph.shape
    assert n_all == N * N * (n_lags - 1) + N * (N - 1) // 2


def test_links_without_matrices_and_errors():
    graph = np.full((2, 2, 2), '', dtype='<U3')
    graph[0, 1, 0], graph[1, 0, 0] = '<--', '-->'
    result = CausalDiscoveryResult({'graph': graph})
    result.graph_type = 'ts-cpdag'
    (link,) = result.links()
    assert (link.source, link.target, link.mark) == (1, 0, '-->')
    assert link.val is None and link.pval is None and link.conf is None
    graph[1, 0, 0] = 'o-o'                       # not mirrored
    with pytest.raises(ValueError, match='mirrored'):
        result.links()
    graph[0, 1, 0], graph[1, 0, 0] = 'o->', '<-o'
    with pytest.raises(ValueError, match='not defined'):
        result.links()                           # PAG mark in a CPDAG
    result.graph_type = None
    with pytest.raises(ValueError, match='graph type'):
        result.links()
    with pytest.raises(ValueError, match="no 'graph'"):
        CausalDiscoveryResult({'val_matrix': 1}).links()


def test_summary():
    result, _ = _run_quietly(lambda: PCMCI(_df(), ParCorr()).run_pcmci(
        tau_max=2))
    text = result.summary()
    assert text.startswith('PCMCI.run_pcmci (graph type: ts-mci)')
    assert 'tau_max=2' in text and 'warnings:' in text
    n_links = len(result.links())
    counts = re.findall(r"'[^']*': (\d+)", text.splitlines()[2])
    assert sum(int(c) for c in counts) == n_links


# -- coded warnings --------------------------------------------------------------

def _oracle_run(cls, method, links, N, **kwargs):
    model = cls(pp.DataFrame(np.zeros((50, N))),
                OracleCI(links=links, tau_max=kwargs.get('tau_max')))
    return _run_quietly(lambda: getattr(model, method)(**kwargs))


def test_tg101_constant_variable():
    data = _data()
    data[:, 3] = 2.5
    result, record = _run_quietly(lambda: PCMCI(_df(data), ParCorr()
                                                ).run_pcmci(tau_max=1))
    assert _codes(result).count('TG101') == 1
    assert result.warnings[0]['context']['variables'] == [3]
    assert len(_issued(record, 'TG101')) == 1
    assert issubclass(_issued(record, 'TG101')[0].category, DataWarning)
    # constant only in the unmasked samples, with mask_type
    data = _data()
    mask = np.zeros(data.shape, dtype=bool)
    data[:100, 2] = 1.
    mask[100:] = True
    result, _ = _run_quietly(lambda: PCMCI(
        _df(data, mask=mask), ParCorr(mask_type='y')).run_pcmci(tau_max=1))
    assert 'TG101' in _codes(result)
    result, _ = _run_quietly(lambda: PCMCI(_df(data, mask=mask), ParCorr()
                                           ).run_pcmci(tau_max=1))
    assert 'TG101' not in _codes(result)
    # constant within each dataset but not across datasets: no warning
    datasets = {0: _data(seed=1), 1: _data(seed=2)}
    datasets[0][:, 1] = 0.
    datasets[1][:, 1] = 1.
    result, _ = _run_quietly(lambda: PCMCI(pp.DataFrame(
        datasets, analysis_mode='multiple'), ParCorr()).run_pcmci(tau_max=1))
    assert 'TG101' not in _codes(result)
    # control
    result, _ = _run_quietly(lambda: PCMCI(_df(), ParCorr()).run_pcmci(
        tau_max=1))
    assert 'TG101' not in _codes(result)


def test_tg102_infinite_values():
    data = _data()
    data[10, 1] = np.inf
    result, record = _run_quietly(lambda: PCMCI(_df(data), ParCorr()
                                                ).run_pcmci(tau_max=1))
    assert _codes(result).count('TG102') == 1
    assert result.warnings[_codes(result).index('TG102')]['context'][
        'variables'] == [1]
    assert len(_issued(record, 'TG102')) == 1
    result, record = _run_quietly(lambda: PCMCI(_df(), ParCorr()).run_pcmci(
        tau_max=1))
    assert 'TG102' not in _codes(result) and not _issued(record, 'TG102')


def test_tg103_tg104_too_few_samples():
    data = np.random.default_rng(0).standard_normal((10, 4))
    result, record = _run_quietly(lambda: FullCI(pp.DataFrame(data), ParCorr()
                                                 ).run_fullci(tau_max=3))
    assert _codes(result).count('TG103') == 1
    assert len(_issued(record, 'TG103')) == 1
    context = result.warnings[_codes(result).index('TG103')]['context']
    assert context['links'] == result['untestable_links']
    with pytest.warns(TooFewSamplesWarning, match=r'^\[TG104\]'):
        ParCorr().run_test_raw(data[:3, :1], data[:3, 1:2], data[:3, 2:])
    result, _ = _run_quietly(lambda: FullCI(_df(), ParCorr()).run_fullci(
        tau_max=1))
    assert 'TG103' not in _codes(result)


def _chain(T, N, phi, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((T + 1000, N))
    for t in range(1, T + 1000):
        x[t, 0] = phi * x[t - 1, 0] + rng.standard_normal()
        for j in range(1, N):
            x[t, j] = (phi * x[t - 1, j] + x[t - 1, j - 1]
                       + rng.standard_normal())
    return x[1000:]


def test_tg105_tg106_tg107_precision():
    data = _chain(600, 8, 0.995)
    result, record = _run_quietly(lambda: PCMCIplus(pp.DataFrame(data),
                                                    ParCorr()).run_pcmciplus(
        tau_max=2))
    assert _codes(result).count('TG105') == 1
    assert len(_issued(record, 'TG105')) == 1
    result, record = _run_quietly(lambda: TSBOSS(pp.DataFrame(data)
                                                 ).run_tsboss(tau_max=2))
    assert _codes(result).count('TG107') == 1
    assert _issued(record, 'TG107')[0].category is PrecisionWarning
    # a direct test call with X equal to a condition up to 1e-14
    rng = np.random.default_rng(1)
    v = rng.standard_normal(300)
    test = ParCorr()
    test.set_dataframe(pp.DataFrame(np.c_[
        v + 1e-14 * rng.standard_normal(300), rng.standard_normal(300), v,
        rng.standard_normal(300)]))
    with pytest.warns(PrecisionWarning, match=r'^\[TG106\]'):
        test.run_test([(0, 0)], [(1, 0)], [(2, 0), (3, 0)])
    result, _ = _run_quietly(lambda: PCMCIplus(pp.DataFrame(_chain(
        600, 4, 0.9)), ParCorr()).run_pcmciplus(tau_max=2))
    assert 'TG105' not in _codes(result)


def test_tg108_regression_with_few_samples():
    from tigramite.models import _warn_few_samples
    with pytest.warns(TooFewSamplesWarning, match=r'^\[TG108\]') as record:
        _warn_few_samples(5, 5)
    assert record[0].message.context == {'n_regressors': 5, 'n_samples': 5}
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _warn_few_samples(5, 50)


def test_tg109_bootstrap_with_few_samples():
    data = np.random.default_rng(0).standard_normal((12, 4))
    result, record = _run_quietly(lambda: FullCI(pp.DataFrame(data), ParCorr()
                                                 ).run_bootstrap_of(
        'run_fullci', {'tau_max': 3}, boot_samples=3, seed=0))
    assert _codes(result) == ['TG109']
    assert len(_issued(record, 'TG109')) == 1


LAGGED = {0: [((0, -1), 0.5, lin)], 1: [((1, -1), 0.5, lin),
                                        ((0, -1), 0.5, lin)], 2: []}


def test_tg201_links_at_tau_max():
    result, record = _oracle_run(PCMCIplus, 'run_pcmciplus', LAGGED, 3,
                                 tau_max=1)
    assert _codes(result).count('TG201') == 1
    context = result.warnings[_codes(result).index('TG201')]['context']
    assert sorted(context['links']) == [(0, 0, 1, '-->'), (0, 1, 1, '-->'),
                                        (1, 1, 1, '-->')]
    assert len(_issued(record, 'TG201')) == 1
    assert issubclass(_issued(record, 'TG201')[0].category, ParameterWarning)
    result, record = _oracle_run(PCMCIplus, 'run_pcmciplus', LAGGED, 3,
                                 tau_max=2)
    assert 'TG201' not in _codes(result) and not _issued(record, 'TG201')


def test_tg202_grid_edge():
    from tigramite.results import _result_checks
    from tigramite.warning_codes import _run_state, _RunState
    # strong links: all pc_alpha give the same graph and score, argmin
    # takes the first (smallest) value
    result, record = _run_quietly(lambda: PCMCIplus(_df(), ParCorr()
                                                    ).run_pcmciplus(
        tau_max=1, pc_alpha=[0.001, 0.01, 0.1]))
    assert result['optimal_alpha'] == 0.001
    assert _codes(result).count('TG202') == 1
    assert result.warnings[_codes(result).index('TG202')]['context'][
        'edge'] == 'smallest'
    # two grid values: no check
    result, _ = _run_quietly(lambda: PCMCIplus(_df(), ParCorr()
                                               ).run_pcmciplus(
        tau_max=1, pc_alpha=[0.001, 0.01]))
    assert 'TG202' not in _codes(result)
    # control: optimum inside the grid (checked on a constructed result)
    fake = CausalDiscoveryResult({'graph': np.full((2, 2, 1), '', '<U3'),
                                  'optimal_alpha': 0.01})
    fake.settings = {'pc_alpha': 0.01, 'pc_alpha_grid': [0.001, 0.01, 0.1]}
    state = _RunState()
    token = _run_state.set(state)
    try:
        _result_checks(None, fake)
    finally:
        _run_state.reset(token)
    assert state.records == []


def _conflict_data(T=4000, seed=0):
    """X -> Z <- L -> W <- Y with L latent: Z and W are adjacent with
    colliders at both ends."""
    rng = np.random.default_rng(seed)
    X, L, Y = rng.standard_normal((3, T))
    Z = X + L + 0.5 * rng.standard_normal(T)
    W = L + Y + 0.5 * rng.standard_normal(T)
    return np.column_stack([X, Z, W, Y])


def test_tg203_tg402_fixed_threshold_conflicts():
    data = _conflict_data()
    result, record = _run_quietly(lambda: PCMCIplus(
        pp.DataFrame(data), ParCorr(significance='fixed_thres')
    ).run_pcmciplus(tau_max=0, pc_alpha=0.05,
                    conflict_resolution='automatic'))
    assert result['graph'][1, 2, 0] == 'x-x'
    assert _codes(result).count('TG203') == 1
    assert _codes(result).count('TG402') == 1
    assert len(_issued(record, 'TG203')) == 1
    assert not _issued(record, 'TG402')               # only recorded
    # legacy conflict marking: no TG203, still TG402
    result, record = _run_quietly(lambda: PCMCIplus(
        pp.DataFrame(data), ParCorr(significance='fixed_thres')
    ).run_pcmciplus(tau_max=0, pc_alpha=0.05, conflict_resolution=True))
    assert 'TG203' not in _codes(result)
    assert _codes(result).count('TG402') == 1
    # p-values resolve the conflict
    result, _ = _run_quietly(lambda: PCMCIplus(pp.DataFrame(data), ParCorr()
                                               ).run_pcmciplus(
        tau_max=0, pc_alpha=0.01, conflict_resolution='automatic'))
    assert 'TG203' not in _codes(result) and 'TG402' not in _codes(result)


class _NanTest(ParCorr):
    """ParCorr whose p-values are nan."""

    def get_analytic_significance(self, value, T, dim, xyz):
        return np.nan


def test_tg301_nan_p_values():
    result, record = _run_quietly(lambda: PCMCI(_df(), _NanTest()
                                                ).run_pcmci(tau_max=1))
    assert _codes(result).count('TG301') == 1
    assert len(_issued(record, 'TG301')) == 1
    assert issubclass(_issued(record, 'TG301')[0].category, AssumptionWarning)
    assert len(result.warnings[_codes(result).index('TG301')]['context'][
        'links']) > 0
    result, record = _run_quietly(lambda: PCMCI(_df(), ParCorr()).run_pcmci(
        tau_max=1))
    assert 'TG301' not in _codes(result) and not _issued(record, 'TG301')


CONTEMP = {0: [], 1: [((0, 0), 0.5, lin)], 2: []}


def test_tg401_unoriented_pcmci():
    result, record = _oracle_run(PCMCI, 'run_pcmci', CONTEMP, 3, tau_min=0,
                                 tau_max=1)
    assert result['graph'][0, 1, 0] == 'o-o'
    assert _codes(result).count('TG401') == 1
    assert not _issued(record, 'TG401')
    assert result.warnings[_codes(result).index('TG401')]['category'] == \
        'InterpretationWarning'
    result, _ = _oracle_run(PCMCI, 'run_pcmci', CONTEMP, 3, tau_min=1,
                            tau_max=1)
    assert 'TG401' not in _codes(result)


def test_tg403_unoriented_cpdag_and_pag():
    result, record = _oracle_run(PCMCIplus, 'run_pcmciplus', CONTEMP, 3,
                                 tau_max=1)
    assert result['graph'][0, 1, 0] == 'o-o'
    assert _codes(result).count('TG403') == 1
    assert not _issued(record, 'TG403')
    result, _ = _oracle_run(LPCMCI, 'run_lpcmci', CONTEMP, 3, tau_max=1)
    assert 'o' in result['graph'][0, 1, 0]
    assert 'TG403' in _codes(result)
    result, _ = _oracle_run(PCMCIplus, 'run_pcmciplus', LAGGED, 3, tau_max=2)
    assert 'TG403' not in _codes(result)


def test_tg901_deprecated_entry_points():
    model = PCMCI(_df(), ParCorr())
    with pytest.warns(TigramiteDeprecationWarning,
                      match=r'^\[TG901\] PCMCI.run_pcmciplus') as record:
        model.run_pcmciplus(tau_max=1)
    warning = record[0].message
    assert isinstance(warning, DeprecationWarning)
    assert warning.code == 'TG901' and 'PCMCIplus' in warning.remedy
    with pytest.warns(DeprecationWarning, match=r'\[TG901\] run_pc_stable'):
        model.run_pc_stable(tau_max=1)


def test_warning_filters_by_code_and_category():
    data = _data()
    data[:, 3] = 1.
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message=r'\[TG101\]')
        with pytest.raises(DataWarning, match=r'^\[TG101\]'):
            PCMCI(_df(data), ParCorr()).run_pcmci(tau_max=1)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        warnings.filterwarnings('ignore', category=TigramiteWarning)
        result = PCMCI(_df(data), ParCorr()).run_pcmci(tau_max=1)
    assert not [w for w in record if issubclass(w.category,
                                                TigramiteWarning)]
    assert 'TG101' in _codes(result)        # recorded also when ignored


def test_warning_objects_carry_code_remedy_context():
    data = _data()
    data[:, 3] = 1.
    _, record = _run_quietly(lambda: PCMCI(_df(data), ParCorr()).run_pcmci(
        tau_max=1))
    warning = _issued(record, 'TG101')[0].message
    assert warning.code == 'TG101'
    assert warning.remedy == REGISTRY['TG101'].remedy
    assert warning.context['names'] == 'D'
    assert str(warning).endswith('Remedy: ' + warning.remedy)


# -- registry ------------------------------------------------------------------

def _calls_in_package():
    calls = []
    for root, _, files in os.walk(os.path.join(REPO, 'tigramite')):
        for name in files:
            if not name.endswith('.py'):
                continue
            path = os.path.join(root, name)
            tree = ast.parse(open(path).read())
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id in ('_warn', '_note')
                        and node.args
                        and isinstance(node.args[0], ast.Constant)):
                    calls.append((path, node))
    return calls


def test_registry_consistency():
    calls = _calls_in_package()
    used = set()
    for path, node in calls:
        code = node.args[0].value
        assert code in REGISTRY, (path, code)
        used.add(code)
        keywords = {k.arg for k in node.keywords} - {'stacklevel'}
        assert warning_codes.template_fields(code) <= keywords, (path, code)
        is_note = node.func.id == '_note'
        assert is_note == code.startswith('TG4'), (path, code)
    assert used == {c for c, e in REGISTRY.items() if not e.retired}
    families = {'1': DataWarning, '2': ParameterWarning,
                '3': AssumptionWarning, '4': InterpretationWarning,
                '9': TigramiteDeprecationWarning}
    source = open(os.path.join(REPO, 'tigramite', 'warning_codes.py')).read()
    for code, entry in REGISTRY.items():
        assert re.fullmatch(r'TG\d{3}', code)
        assert source.count("'%s': _code(" % code) == 1      # unique
        assert issubclass(entry.category, families[code[2]])
        context = {name: 1 for name in warning_codes.template_fields(code)}
        entry.template.format(**context)
        entry.remedy.format(**context)
    assert issubclass(TooFewSamplesWarning, DataWarning)
    assert issubclass(PrecisionWarning, DataWarning)


def test_docs_page_is_generated():
    path = os.path.join(REPO, 'docs', 'warning_codes.md')
    assert open(path).read() == warning_codes.codes_markdown() + "\n"


def test_records_once_per_run_with_nesting():
    """run_pcmci calls run_pc1_phase and run_mci; the checks run once."""
    result, record = _oracle_run(PCMCI, 'run_pcmci', LAGGED, 3, tau_max=1)
    assert _codes(result).count('TG201') == 1
    assert len(_issued(record, 'TG201')) == 1
