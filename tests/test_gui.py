"""Tests of the tigramite GUI (tigramite.gui).

The core (scripts, runs, effects) needs no user interface. The app tests
use Streamlit's AppTest and are skipped without Streamlit.
"""
import io
import os

import numpy as np
import pytest

from tigramite.gui import browser, chooser, core, registry


def config_for(method, example='linear', method_params=None, special=None,
               test='ParCorr', link_assumptions=None, ensemble=None):
    _, names = core.example_data(example)
    return {'data': {'source': 'example', 'example': example,
                     'var_names': names},
            'method': method,
            'method_params': {'tau_max': 2, **(method_params or {})},
            'test': test, 'test_params': {}, 'special': special or {},
            'link_assumptions': link_assumptions or [],
            'ensemble': ensemble}


def run_script(script):
    """Run a downloaded script; returns its namespace."""
    namespace = {'__name__': '__main__'}
    import matplotlib.pyplot as plt
    show = plt.show
    plt.show = lambda *a, **k: None
    try:
        exec(compile(script, 'script.py', 'exec'), namespace)  # noqa: S102
    finally:
        plt.show = show
        plt.close('all')
    return namespace


METHOD_CASES = [
    ('PCMCI+', 'linear', {}, {}),
    ('PCMCI', 'linear', {'pc_alpha': 0.05}, {}),
    ('LPCMCI', 'linear', {}, {}),
    ('PC algorithm', 'linear', {}, {}),
    ('J-PCMCI+', 'datasets', {'tau_max': 1},
     {'node_classification': {0: 'system', 1: 'system', 2: 'system',
                              3: 'space_context'}}),
    ('PCMCI-Omega', 'linear', {'omega_max': 2}, {}),
    ('PAC-PCMCI+', 'context', {}, {'context_vars': [3]}),
    ('SAC-PCMCI+', 'context', {}, {'context_vars': [3]}),
    ('TS-BOSS', 'linear', {}, {}),
    ('SVAR-FCI', 'linear', {}, {}),
    ('SVAR-RFCI', 'linear', {}, {}),
    ('GLDF', 'linear', {'tau_max': 1}, {}),
]


@pytest.mark.parametrize('method, example, params, special', METHOD_CASES)
def test_method_runs_and_script_reproduces_it(method, example, params,
                                              special):
    data, names = core.example_data(example)
    config = config_for(method, example, params, special)
    output = core.run(config, data)
    assert output['graphs']
    for g in output['graphs']:
        assert g['graph'].shape[:2] == (len(names), len(names))
    namespace = run_script(output['script'])
    expected = core.extract_graphs(config, namespace['results'])
    assert len(expected) == len(output['graphs'])
    for a, b in zip(expected, output['graphs']):
        np.testing.assert_array_equal(a['graph'], b['graph'])


NON_TIMESERIES_CASES = [c for c in METHOD_CASES
                        if registry.METHODS[c[0]].non_timeseries]


@pytest.mark.parametrize('method, example, params, special',
                         NON_TIMESERIES_CASES)
def test_non_timeseries_runs_and_script_reproduces_it(method, example,
                                                      params, special):
    data, names = core.example_data(example)
    config = config_for(method, example, params, special)
    config['data']['non_timeseries'] = True
    output = core.run(config, data)
    assert "run_non_timeseries_version_of(%r" % registry.METHODS[
        method].run in output['script']
    assert 'tau_max' not in output['script'].split('# Plots')[0].split(
        'model = ')[-1]
    for g in output['graphs']:
        assert g['graph'].shape == (len(names), len(names), 1)
    namespace = run_script(output['script'])
    expected = core.extract_graphs(config, namespace['results'])
    for a, b in zip(expected, output['graphs']):
        np.testing.assert_array_equal(a['graph'], b['graph'])


def test_non_timeseries_mode():
    assert {name for name, spec in registry.METHODS.items()
            if spec.non_timeseries} == {
        'PCMCI+', 'LPCMCI', 'PC algorithm', 'J-PCMCI+', 'TS-BOSS',
        'SVAR-FCI', 'SVAR-RFCI', 'PAC-PCMCI+', 'SAC-PCMCI+'}
    data, _ = core.example_data('linear')
    # Bootstrap, and a link assumption at lag 0.
    config = config_for('PC algorithm', ensemble={
        'kind': 'bootstrap', 'boot_samples': 3, 'seed': 1},
        link_assumptions=[{'source': 3, 'lag': 0, 'target': 2,
                           'type': '-->'}])
    config['data']['non_timeseries'] = True
    output = core.run(config, data)
    assert "method='run_non_timeseries_version_of'" in output['script']
    graph = output['graphs'][0]['graph']
    assert graph.shape == (4, 4, 1) and graph[3, 2, 0] == '-->'
    with pytest.raises(ValueError, match='lag outside'):
        bad = config_for('PC algorithm', link_assumptions=[
            {'source': 0, 'lag': 1, 'target': 2, 'type': '-->'}])
        bad['data']['non_timeseries'] = True
        core.make_script(bad)
    with pytest.raises(ValueError, match='needs time series'):
        bad = config_for('PCMCI')
        bad['data']['non_timeseries'] = True
        core.make_script(bad)
    with pytest.raises(ValueError, match='Sliding windows need'):
        bad = config_for('PC algorithm', ensemble={
            'kind': 'sliding_window', 'window_length': 100,
            'window_step': 50})
        bad['data']['non_timeseries'] = True
        core.make_script(bad)


def test_linear_example_is_recovered():
    data, names = core.example_data('linear')
    output = core.run(config_for('PCMCI+'), data)
    links = {(r['source'], r['lag'], r['target'])
             for r in core.link_table(output['graphs'][0]['graph'], names)}
    assert links == {('X0', -1, 'X0'), ('X1', -1, 'X0'), ('X1', -1, 'X1'),
                     ('X3', -1, 'X1'), ('X2', -1, 'X2'), ('X1', -2, 'X2'),
                     ('X2', 0, 'X3'), ('X3', -1, 'X3')}


def test_regime_pcmci_runs():
    pytest.importorskip('ortools')
    rng = np.random.default_rng(0)
    T = 300
    x = np.zeros((T, 2))
    for t in range(1, T):
        coupling = 0.7 if t < T // 2 else 0.0
        x[t, 0] = 0.5 * x[t - 1, 0] + rng.normal()
        x[t, 1] = 0.3 * x[t - 1, 1] + coupling * x[t - 1, 0] + rng.normal()
    config = {'data': {'source': 'file', 'file_name': 'data.npy',
                       'format': 'npy', 'var_names': ['A', 'B']},
              'method': 'Regime-PCMCI',
              'method_params': {'tau_max': 1, 'num_regimes': 2,
                                'max_transitions': 2, 'num_iterations': 3,
                                'max_anneal': 2},
              'test': 'ParCorr', 'test_params': {},
              'special': {'seed': 1}, 'link_assumptions': [],
              'ensemble': None}
    output = core.run(config, x)
    assert [g['title'] for g in output['graphs']] == ['Regime 0',
                                                      'Regime 1']


def test_read_array_formats(tmp_path):
    data = np.arange(12.).reshape(6, 2)
    text = 'a;b\n' + '\n'.join('%g;%g' % tuple(row) for row in data)
    text = text.replace('\n6;7', '\n6;')     # an empty field: NaN
    arr, names, fmt = core.read_array(text.encode(), 'x.csv', ';', True)
    assert fmt == 'csv' and names == ['a', 'b'] and arr.shape == (6, 2)
    assert np.isnan(arr[3, 1]) and np.isnan(arr).sum() == 1
    arr, names, fmt = core.read_array(b'1 2\n3 4\n', 'x.txt', None, False)
    assert names is None and arr.tolist() == [[1, 2], [3, 4]]
    buffer = io.BytesIO()
    np.save(buffer, data)
    arr, _, fmt = core.read_array(buffer.getvalue(), 'x.npy')
    assert fmt == 'npy' and np.array_equal(arr, data)
    buffer = io.BytesIO()
    np.savez(buffer, first=data, second=data[:4])
    arr, _, fmt = core.read_array(buffer.getvalue(), 'x.npz')
    assert fmt == 'npz' and sorted(arr) == [0, 1] and arr[1].shape == (4, 2)
    buffer = io.BytesIO()
    np.savez(buffer, first=data, second=data[:, :1])
    with pytest.raises(ValueError, match="same number of variables"):
        core.read_array(buffer.getvalue(), 'x.npz')


def test_file_data_with_nan_discrete_mask_and_assumptions(tmp_path):
    data, names = core.example_data('context')
    data = data.copy()
    data[50:60, 1] = np.nan
    path = tmp_path / 'data.csv'
    with open(path, 'w') as f:
        f.write(','.join(names) + '\n')
        np.savetxt(f, data, delimiter=',')
    mask = np.zeros(data.shape)
    mask[:20] = 1
    mask_path = tmp_path / 'mask.csv'
    with open(mask_path, 'w') as f:
        f.write(','.join(names) + '\n')
        np.savetxt(f, mask, delimiter=',')
    arr, var_names, fmt = core.read_array(path.read_bytes(), 'data.csv')
    mask_arr = core.read_array(mask_path.read_bytes(), 'mask.csv')[0] != 0
    config = {'data': {'source': 'file', 'file_name': 'data.csv',
                       'format': fmt, 'delimiter': ',', 'header': True,
                       'var_names': var_names, 'discrete': [3],
                       'mask_file': 'mask.csv'},
              'method': 'PCMCI+', 'method_params': {'tau_max': 2},
              'test': 'ParCorr', 'test_params': {}, 'special': {},
              'link_assumptions': [
                  {'source': 3, 'lag': 1, 'target': 2, 'type': '-->'},
                  {'source': 0, 'lag': 0, 'target': 1, 'type': 'absent'}],
              'ensemble': None}
    output = core.run(config, arr, mask=mask_arr)
    graph = output['graphs'][0]['graph']
    assert graph[3, 2, 1] == '-->'
    assert graph[0, 1, 0] == '' and graph[1, 0, 0] == ''
    script = output['script']
    assert "missing_flag=999999.0" in script and "data_type[:, [3]] = 1" in \
        script and "mask=mask" in script
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        namespace = run_script(script)
    finally:
        os.chdir(cwd)
    np.testing.assert_array_equal(namespace['results']['graph'], graph)

    config['link_assumptions'] = [{'source': 0, 'lag': 5, 'target': 1,
                                   'type': '-->'}]
    with pytest.raises(ValueError, match="lag outside"):
        core.make_script(config)


@pytest.mark.parametrize('ensemble', [
    {'kind': 'bootstrap', 'boot_samples': 5, 'boot_blocklength': 1,
     'seed': 1},
    {'kind': 'sliding_window', 'window_length': 400, 'window_step': 300}])
def test_ensembles(ensemble):
    data, names = core.example_data('linear')
    output = core.run(config_for('PCMCI+', ensemble=ensemble), data)
    graph = output['graphs'][0]
    assert graph['link_width'].shape == graph['graph'].shape
    assert np.all((graph['link_width'] >= 0) & (graph['link_width'] <= 1))
    rows = core.link_table(graph['graph'], names, graph['val_matrix'],
                           link_width=graph['link_width'])
    assert rows and 'frequency' in rows[0]
    namespace = run_script(output['script'])
    np.testing.assert_array_equal(
        namespace['results']['summary_results']['most_frequent_links'],
        graph['graph'])


def test_graph_editing_and_effects():
    data, names = core.example_data('linear')
    output = core.run(config_for('PCMCI+'), data)
    graph = output['graphs'][0]['graph']
    rows = core.link_table(graph, names)
    edited = core.graph_from_rows(rows, names, 2)
    np.testing.assert_array_equal(edited, graph)
    rows_undirected = [dict(r, link='o-o') if r['lag'] == 0 else r
                       for r in rows]
    problem_graph = core.graph_from_rows(rows_undirected, names, 2)
    assert core.graph_problems(problem_graph, names) == ['X2 o-o X3 (lag 0)']
    with pytest.raises(ValueError, match="forward in time"):
        core.graph_from_rows([{'source': 'X0', 'lag': -1, 'link': '<--',
                               'target': 'X1'}], names, 2)

    X, Y = [(1, -2)], [(2, 0)]
    adjust = core.run_effect(output['dataframe'], core.effect_script(
        graph, names, X, Y, method='adjustment'))
    wright = core.run_effect(output['dataframe'], core.effect_script(
        graph, names, X, Y, method='wright'))
    np.testing.assert_allclose(np.ravel(adjust['effect']),
                               np.ravel(wright['effect']), atol=0.05)
    np.testing.assert_allclose(np.ravel(wright['effect']), 0.5, atol=0.1)
    direct = core.run_effect(output['dataframe'], core.effect_script(
        graph, names, X, Y, method='wright', mediation='direct'))
    np.testing.assert_allclose(np.ravel(direct['effect']), 0.5, atol=0.1)
    knn = core.run_effect(output['dataframe'], core.effect_script(
        graph, names, X, Y, method='adjustment', estimator='knn'))
    assert np.isfinite(np.ravel(knn['effect'])).all()
    nde = core.run_effect(output['dataframe'], core.effect_script(
        graph, names, X, Y, method='mediation'))
    assert np.isfinite(np.ravel(nde['effect'])).all()


def test_effect_bootstrap():
    data, names = core.example_data('linear')
    output = core.run(config_for('PCMCI+'), data)
    graph = output['graphs'][0]['graph']
    X, Y = [(1, -2)], [(2, 0)]
    boot = {'boot_samples': 30, 'boot_blocklength': 1, 'conf_lev': 0.9}
    for kwargs in [dict(method='adjustment'),
                   dict(method='adjustment', estimator='knn'),
                   dict(method='wright'),
                   dict(method='wright', mediation='direct')]:
        plain = core.run_effect(output['dataframe'], core.effect_script(
            graph, names, X, Y, **kwargs))
        lines = core.effect_script(graph, names, X, Y, bootstrap=boot,
                                   **kwargs)
        assert "seed=42" in '\n'.join(lines)
        ns = core.run_effect(output['dataframe'], lines)
        # The estimate is the one without bootstrap; the interval holds it.
        np.testing.assert_allclose(np.ravel(ns['effect']),
                                   np.ravel(plain['effect']))
        lower, upper = np.ravel(ns['interval'])
        assert lower < np.ravel(ns['effect'])[0] < upper
    # No causal path: effect and interval are 0.
    ns = core.run_effect(output['dataframe'], core.effect_script(
        graph, names, [(2, -1)], [(0, 0)], bootstrap=boot))
    np.testing.assert_array_equal(np.ravel(ns['interval']), [0., 0.])
    with pytest.raises(ValueError, match="bootstrap"):
        core.effect_script(graph, names, X, Y, method='mediation',
                           bootstrap=boot)


def test_drawing_a_graph():
    graph = core.empty_graph(3, 2)
    # Different times: the earlier node is the source, whatever the order.
    graph, tau = core.edit_link(graph, (0, 0), (1, 2))
    assert tau == 2 and graph[1, 0, 2] == '-->'
    # Same time: from the first to the second node; reversing works.
    graph, _ = core.edit_link(graph, (0, 0), (2, 0))
    assert (graph[0, 2, 0], graph[2, 0, 0]) == ('-->', '<--')
    graph, _ = core.edit_link(graph, (2, 1), (0, 1))
    assert (graph[0, 2, 0], graph[2, 0, 0]) == ('<--', '-->')
    graph, _ = core.edit_link(graph, (0, 1), (1, 1), '<->')
    assert graph[0, 1, 0] == graph[1, 0, 0] == '<->'
    graph, _ = core.edit_link(graph, (1, 0), (0, 0), '')
    assert graph[0, 1, 0] == graph[1, 0, 0] == ''
    with pytest.raises(ValueError, match='two different'):
        core.edit_link(graph, (1, 1), (1, 1))
    with pytest.raises(ValueError, match='forward in time'):
        core.edit_link(graph, (0, 1), (1, 0), 'o-o')

    # Clicks: first end, second end, X and Y.
    first = core.apply_click(graph, 'Add link', (2, 1))
    assert first['pending'] == (2, 1) and first['graph'] is None
    second = core.apply_click(graph, 'Add link', (2, 0), first['pending'])
    assert second['pending'] is None and second['graph'][2, 2, 1] == '-->'
    removed = core.apply_click(second['graph'], 'Remove link', (2, 0),
                               (2, 1))
    assert removed['graph'][2, 2, 1] == ''
    same = core.apply_click(graph, 'Add link', (2, 1), (2, 1))
    assert same['graph'] is None and same['pending'] is None
    bad = core.apply_click(graph, 'Add link', (2, 1), (2, 1 + 5))
    assert bad['graph'] is None and 'tau_max' in bad['message']
    assert core.apply_click(graph, 'Set X', (1, 2))['X'] == (1, 2)
    set_y = core.apply_click(graph, 'Set Y', (1, 2))
    assert set_y['Y'] == (1, 2) and 'time t' in set_y['message']

    # tau_max can grow, and shrink only above the largest used lag.
    assert core.resize_graph(graph, 4).shape == (3, 3, 5)
    with pytest.raises(ValueError, match='larger than 1'):
        core.resize_graph(graph, 1)
    assert core.resize_graph(graph, 1, complete=True).shape == (3, 3, 2)

    # Layout: nodes, link copies at all times, arrow angles, bends.
    layout = core.graph_layout(graph, ['a', 'b', 'c'], X=[(1, 2)],
                               Y=[(0, 0)], pending=(2, 1))
    nodes = {n['node']: n for n in layout['nodes']}
    assert len(nodes) == 9
    assert nodes['1,2']['role'] == 'X' and nodes['0,0']['role'] == 'Y'
    assert nodes['2,1']['pending'] and not nodes['0,0']['pending']
    edges = {e['edge'] for e in layout['edges']}
    # Lag-0 links are stored once (a <-- c), lagged ones at all times.
    assert {'1-0-2-0', '0-2-0-0', '0-2-0-1', '0-2-0-2'} <= edges
    near_a = [e for e in layout['ends'] if e['main']
              and e['shape'] == 'triangle-up'
              and abs(e['x'] - nodes['0,0']['x']) < 20
              and abs(e['y'] - nodes['0,0']['y']) < 20]
    # Arrows at a(t): from b(t-2) (right and up) and from c(t) (bent, up).
    assert len(near_a) == 2
    assert any(0 < e['angle'] < 90 for e in near_a)
    # c(t) --> a(t) passes b(t): the line is bent away from b.
    bent = [e for e in layout['edges'] if e['edge'] == '0-2-0-0']
    assert max(e['x'] for e in bent) > nodes['1,0']['x'] + 14


def test_suggestions():
    data, names = core.example_data('linear')
    from tigramite import data_processing as pp
    suggestion = core.suggest(pp.DataFrame(data, var_names=names),
                              tau_max_probe=5)
    assert 1 <= suggestion['tau_max'] <= 5
    assert suggestion['test'] in ('ParCorr', 'GPDC', 'CMIknn')


@pytest.mark.parametrize("n_discrete, tests", [
    (1, ['RegressionCI', 'CMIknnMixed']), (3, ['Gsquared', 'CMIsymb'])])
def test_app_suggestion_for_discrete_variables(app, n_discrete, tests):
    """The suggestion ignored which variables are discrete."""
    app.selectbox(key='data.example').select('random').run()
    for key, value in (('N', 3), ('L', 2), ('T', 300),
                       ('discrete', n_discrete)):
        app.number_input(key='data.random.' + key).set_value(value).run()
    app.number_input(key='suggest.probe').set_value(3).run()
    app.button(key='suggest.run').click().run()
    assert not app.exception and not app.error
    assert any(s.value.endswith('test: ' + ' or '.join(tests))
               for s in app.success)
    app.button(key='suggest.use.1').click().run()
    assert not app.exception and not app.error
    assert app.selectbox(key='test.name').value == tests[1]


@pytest.mark.parametrize("method, n_discrete, params", [
    ('PCMCI+', 1, {'tau_max': 1}), ('PCMCI+', 0, {'tau_max': 1}),
    ('LPCMCI', 1, {'tau_max': 1}), ('PC algorithm', 1, {})])
def test_cmiknn_mixed(method, n_discrete, params):
    example = {'N': 3, 'L': 1, 'max_lag': 1 if params else 0, 'T': 100,
               'n_discrete': n_discrete}
    data, names = core.example_data('random', example)
    config = config_for(method, test='CMIknnMixed', method_params=params)
    config['test_params'] = {'sig_samples': 20, 'knn': 0.1}
    config['data'].update({
        'example': 'random', 'example_params': example, 'var_names': names,
        'discrete': list(range(3 - n_discrete, 3)),
        'non_timeseries': not params})
    output = core.run(config, data)
    assert 'CMIknnMixed(' in output['script']
    assert output['graphs'][0]['graph'].shape[:2] == (3, 3)
    marked = output['dataframe'].data_type[0]
    assert marked[:, 3 - n_discrete:].all()
    assert not marked[:, :3 - n_discrete].any()


def test_suggestion_leaves_out_context_variables():
    # S is constant within each dataset, so it is dependent at every lag;
    # with it, the probe suggested the probe horizon.
    data, names = core.example_data('datasets')
    from tigramite import data_processing as pp
    suggestion = core.suggest(pp.DataFrame(data, var_names=names,
                                           analysis_mode='multiple'),
                              tau_max_probe=8)
    assert suggestion['tau_max'] <= 3
    assert any(note.startswith('S is constant') for note in
               suggestion['notes'])


def test_mixed_test_without_discrete_variables():
    data, _ = core.example_data('linear')
    output = core.run(config_for('PC algorithm', test='RegressionCI',
                                 method_params={'tau_max': 1}), data)
    assert 'data_type = np.zeros(data.shape, dtype=int)' in output['script']
    assert 'data_type=data_type' in output['script']


def test_random_example():
    params = {'N': 6, 'L': 7, 'max_lag': 3, 'dependencies': 'both',
              'n_discrete': 2, 'seed': 3, 'T': 400}
    data, names = core.example_data('random', params)
    again, _ = core.example_data('random', params)
    assert data.shape == (400, 6) and names[-1] == 'X5'
    np.testing.assert_array_equal(data, again)
    assert core.example_discrete('random', params) == ['X4', 'X5']
    assert set(np.unique(data[:, 4])) <= {0., 1., 2.}
    assert core.example_true_graph('random', params).shape == (6, 6, 4)
    assert core.example_true_graph('linear') is None
    # The downloaded script generates the same data and results.
    config = config_for('PCMCI+', method_params={'tau_max': 3})
    config['data'].update({'example': 'random', 'example_params': params,
                           'var_names': names})
    output = core.run(config, data)
    namespace = run_script(output['script'])
    np.testing.assert_array_equal(namespace['data'], data)
    np.testing.assert_array_equal(namespace['results']['graph'],
                                  output['graphs'][0]['graph'])


def test_random_example_without_lags():
    params = {'N': 4, 'L': 5, 'max_lag': 0, 'T': 2000}
    assert 'contemp_fraction=1.0' in core.example_code('random', params)
    data, names, graph = core.example('random', params)
    assert graph.shape == (4, 4, 1) and (graph == '-->').sum() == 5
    for k in range(4):              # no autodependencies
        assert abs(np.corrcoef(data[1:, k], data[:-1, k])[0, 1]) < 0.08
    # PC finds the links of the independent samples.
    config = config_for('PC algorithm', method_params={'pc_alpha': 0.001})
    config['data'].update({'example': 'random', 'example_params': params,
                           'var_names': names, 'non_timeseries': True})
    output = core.run(config, data)
    np.testing.assert_array_equal(output['graphs'][0]['graph'] != '',
                                  graph != '')


def test_app_random_example_without_lags(app):
    app.selectbox(key='data.example').select('random').run()
    app.number_input(key='data.random.L').set_value(15).run()
    app.number_input(key='data.random.max_lag').set_value(0).run()
    assert not app.exception and not app.error
    # At most one contemporaneous link per pair of the five variables
    assert app.number_input(key='data.random.L').value == 10
    share = next(n for n in app.number_input
                 if n.label == 'Share contemporaneous')
    assert share.value == 1. and share.disabled
    state = app.session_state['tigramite']
    params = state['data_cfg']['example_params']
    assert params['max_lag'] == 0 and params['contemp_fraction'] == 1.
    assert core.example_true_graph('random', params).shape == (5, 5, 1)
    app.checkbox(key='data.non_timeseries').check().run()
    assert not app.exception and not app.error
    assert app.session_state['tigramite']['effects.graph'].shape == (5, 5, 1)
    # and back to lags
    app.number_input(key='data.random.max_lag').set_value(2).run()
    assert not app.exception and not app.error
    share = next(n for n in app.number_input
                 if n.label == 'Share contemporaneous')
    assert not share.disabled


def test_link_assumption_types():
    data, _ = core.example_data('linear')
    # 'no -->' at lag 0: X3 does not cause X2, so the link is X2 --> X3.
    output = core.run(config_for('PCMCI+', link_assumptions=[
        {'source': 3, 'lag': 0, 'target': 2, 'type': 'no -->'}]), data)
    assert "link_assumptions[2][(3, 0)] = '<?-'" in output['script']
    graph = output['graphs'][0]['graph']
    assert graph[3, 2, 0] == '<--' and graph[2, 3, 0] == '-->'
    # For PAG methods, '<?o' and the start dictionary does not claim
    # ancestors: a true assumption leaves the result unchanged.
    plain = core.run(config_for('LPCMCI'), data)['graphs'][0]['graph']
    output = core.run(config_for('LPCMCI', link_assumptions=[
        {'source': 0, 'lag': 1, 'target': 0, 'type': '-->'}]), data)
    assert "'o?>' if tau > 0" in output['script']
    np.testing.assert_array_equal(output['graphs'][0]['graph'], plain)
    output = core.run(config_for('LPCMCI', link_assumptions=[
        {'source': 3, 'lag': 0, 'target': 2, 'type': 'no -->'},
        {'source': 1, 'lag': 1, 'target': 0, 'type': '<->'}]), data)
    assert "link_assumptions[2][(3, 0)] = '<?o'" in output['script']
    assert output['graphs'][0]['graph'][1, 0, 1] == '<->'
    with pytest.raises(ValueError, match='hidden common|hidden confounder'):
        core.make_script(config_for('PCMCI+', link_assumptions=[
            {'source': 1, 'lag': 1, 'target': 0, 'type': '<->'}]))
    # PCMCI-Omega has no contemporaneous links.
    output = core.run(config_for('PCMCI-Omega', link_assumptions=[
        {'source': 1, 'lag': 2, 'target': 2, 'type': 'absent'}]), data)
    assert 'range(1, 3)' in output['script']


def test_registry():
    # Specs whose extra packages are missing are not imported.
    for name, spec in registry.METHODS.items():
        if not spec.is_available():
            continue
        params = {p.name for p in spec.params()}
        assert set(spec.basic) <= params, name
    for name, spec in registry.TESTS.items():
        if not spec.is_available():
            continue
        params = spec.params()
        assert {p.name for p in params} >= set(spec.basic), name
        significance = next(p for p in params if p.name == 'significance')
        assert significance.kind == 'choice'
    if registry.METHODS['Regime-PCMCI'].is_available():
        rpcmci = {p.name: p
                  for p in registry.METHODS['Regime-PCMCI'].params()}
        assert rpcmci['num_regimes'].required \
            and rpcmci['num_regimes'].default == 2
    assert registry.format_value(np.inf) == 'np.inf'


def _follow(*labels, start='start'):
    """The node or leaf reached by answering with ``labels``."""
    key = start
    for label in labels:
        node = chooser.NODES[key]
        key = next(a['next'] for a in node['answers'] if a['label'] == label)
    return key


def test_chooser_tree():
    from tigramite.gui import app as gui_app
    keys = set(chooser.NODES) | set(chooser.LEAVES)
    for node in chooser.NODES.values():
        assert all(a['next'] in keys for a in node['answers'])
    found = chooser.paths()
    reached = {leaf for _, leaf, _, _ in found}
    assert reached == {k for k, v in chooser.LEAVES.items()
                       if v['kind'] != 'step'}
    assert {k for trail, _, _, _ in found for k, _ in trail} >= set(
        chooser.NODES)
    for trail, leaf, facts, settings in found:
        for item in chooser.LEAVES[leaf]['items']:
            item_settings = {**settings, **item['settings']}
            if 'estimator' in item:
                assert item['estimator'] in gui_app.ESTIMATORS
                continue
            name = item['method']
            spec = registry.METHODS[name]
            # The method allows every answer on its path.
            for fact, value in chooser.item_assumptions(item).items():
                if fact in facts:
                    assert facts[fact] == value, (trail, name, fact)
            if facts.get('timeseries') is False:
                assert spec.non_timeseries and item_settings.get(
                    'non_timeseries'), (trail, name)
            if facts.get('multiple'):
                assert spec.multiple_datasets != 'no', (trail, name)
            if item_settings.get('test'):
                assert item_settings['test'] in registry.TESTS

    discovery = ('Yes', 'Yes', 'The causal graph (causal discovery)')
    # The case reported from the phone: observed context, hidden
    # confounders, endogenous context -> no method (yet).
    assert _follow(*discovery, 'Yes', 'No', 'Yes', 'Yes', 'No') == \
        'L_none_ctx'
    # Exogenous context with hidden confounders: LPCMCI per context value.
    leaf = _follow(*discovery, 'Yes', 'No', 'Yes', 'Yes', 'Yes')
    assert [i['method'] for i in chooser.LEAVES[leaf]['items']] == ['LPCMCI']
    # Data without time order and hidden confounders: FCI-type methods.
    leaf = _follow(*discovery, 'No', 'No', 'No', 'Yes')
    assert {i['method'] for i in chooser.LEAVES[leaf]['items']} == {
        'SVAR-FCI', 'SVAR-RFCI', 'LPCMCI'}
    # Without time order, with an endogenous context: SAC-PCMCI+.
    leaf = _follow(*discovery, 'No', 'No', 'Yes', 'No')
    assert [i['method'] for i in chooser.LEAVES[leaf]['items']] == [
        'SAC-PCMCI+']
    # ... with hidden confounders: FCI per value of an exogenous context,
    # no method for an endogenous one.
    assert _follow(*discovery, 'No', 'No', 'Yes', 'Yes', 'Yes') == \
        'L_iid_ctx_fci'
    assert _follow(*discovery, 'No', 'No', 'Yes', 'Yes', 'No') == \
        'L_none_iid_ctx'
    # A changing noise variance selects ParCorrWLS.
    trail, leaf, _, settings = next(
        p for p in found if [label for _, label in p[0]] == [
            *discovery, 'Yes', 'Yes', 'Yes', 'No', 'No', 'No', 'Yes'])
    assert leaf == 'L_pcmciplus' and settings['test'] == 'ParCorrWLS'
    text = chooser.flowchart()
    assert text.startswith('flowchart TD') and 'L_none_ctx' in text


def test_browser_page(tmp_path):
    wheel = tmp_path / 'tigramite-6.0.0.0-py3-none-any.whl'
    wheel.write_bytes(b'wheel')
    page = browser.write_site(str(tmp_path / 'site'), wheel=str(wheel))
    with open(page) as f:
        text = f.read()
    assert '@stlite/browser@%s' % browser.STLITE_VERSION in text
    assert '"tigramite-6.0.0.0-py3-none-any.whl"' in text
    assert (tmp_path / 'site' / wheel.name).exists()
    page = browser.write_site(str(tmp_path / 'site2'),
                              requirement='tigramite==6.0.0.0')
    with open(page) as f:
        assert '"tigramite==6.0.0.0"' in f.read()


def test_job_runs_in_another_process(monkeypatch):
    """The GUI runs methods in a separate process that returns the output."""
    import time
    from tigramite.gui import jobs
    monkeypatch.delenv('TIGRAMITE_GUI_SYNC', raising=False)
    data, _ = core.example_data('linear')
    job = jobs.Job('run_detached', (config_for('PCMCI+'), data))
    assert job.process is not None
    while job.poll() is None and job.seconds < 300:
        time.sleep(0.2)
    status, output = job.poll()
    assert status == 'ok', output
    assert 'model' not in output and output['graphs'][0]['graph'].shape[2] == 3


def test_job_can_be_stopped(monkeypatch):
    """Stop ends the process of a long run."""
    import time
    from tigramite.gui import jobs
    monkeypatch.delenv('TIGRAMITE_GUI_SYNC', raising=False)
    data = np.random.default_rng(0).standard_normal((2000, 6))
    config = config_for('PCMCI+', test='CMIknn',
                        method_params={'tau_max': 5})
    config['test_params'] = {'sig_samples': 5000}
    job = jobs.Job('run_detached', (config, data))
    time.sleep(1.)
    assert job.poll() is None
    job.stop()
    assert job.poll() == ('error', 'stopped')
    assert not job.process.is_alive()


# --------------------------------------------------------------------------
# App (Streamlit)
# --------------------------------------------------------------------------

APP = os.path.join(os.path.dirname(core.__file__), 'app.py')


@pytest.fixture
def app(monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    # runs in this process (AppTest does not wait for other processes)
    monkeypatch.setenv('TIGRAMITE_GUI_SYNC', '1')
    at = testing.AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    return at


def test_app_default_run_and_effect(app):
    app.number_input(key='method.PCMCI+.tau_max').set_value(2)
    app.button(key='run').click().run()
    assert not app.exception and not app.error
    assert [s.value for s in app.success] == ['Done. See the tab Results.']
    # The effects tab starts from the new result.
    state = app.session_state['tigramite']
    np.testing.assert_array_equal(state['effects.graph'],
                                  state['output']['graphs'][0]['graph'])
    _selectbox(app, 'Cause X').set_value('X1')
    app.number_input(key='effects.xlag').set_value(2)
    _selectbox(app, 'Effect Y (at time t)').set_value('X2')
    app.radio(key='effects.method').set_value("Wright's path method (linear)")
    app.button(key='effects.run').click().run()
    assert not app.exception and not app.error
    assert app.success[-1].value.startswith('Effect on X2 of changing X1(t-2)')
    # With a bootstrap confidence interval
    app.checkbox(key='effects.bootstrap').check().run()
    app.number_input(key='effects.boot_samples').set_value(20)
    app.button(key='effects.run').click().run()
    assert not app.exception and not app.error
    assert '90% confidence interval' in app.success[-1].value


def _selectbox(app, label):
    return next(s for s in app.selectbox if s.label == label)


def test_app_draw_graph(app):
    from tigramite.gui import app as gui_app
    # Without a result the graph is drawn from scratch.
    assert _selectbox(app, 'Start from').value == 'empty'
    state = app.session_state['tigramite']
    assert not np.any(state['effects.graph'] != '')
    # Two clicks as the drawing callback does them: X0(t-1) --> X1(t).
    for node in [(0, 1), (1, 0)]:
        result = core.apply_click(state['effects.graph'], 'Add link', node,
                                  state.get('effects.pending'))
        state['effects.pending'] = result['pending']
        if result['graph'] is not None:
            gui_app._set_graph(state, result['graph'])
    app.session_state['tigramite'] = state
    app.run()
    assert not app.exception and not app.error
    # The link table does not undo the drawn link.
    state = app.session_state['tigramite']
    assert state['effects.graph'][0, 1, 1] == '-->'
    _selectbox(app, 'Cause X').set_value('X0')
    app.number_input(key='effects.xlag').set_value(1)
    _selectbox(app, 'Effect Y (at time t)').set_value('X1')
    app.button(key='effects.run').click().run()
    assert not app.exception and not app.error
    assert app.success[-1].value.startswith('Effect on X1 of changing X0(t-1)')
    # A larger tau_max keeps the links.
    app.number_input(key='effects.taumax').set_value(4).run()
    state = app.session_state['tigramite']
    assert state['effects.graph'].shape == (4, 4, 5)
    assert state['effects.graph'][0, 1, 1] == '-->'


def _draw_link(app, first, second):
    """Two clicks on nodes (variable, lag), as the drawing callback does."""
    from tigramite.gui import app as gui_app
    state = app.session_state['tigramite']
    for node in (first, second):
        result = core.apply_click(state['effects.graph'], 'Add link', node,
                                  state.get('effects.pending'))
        state['effects.pending'] = result['pending']
        if result['graph'] is not None:
            gui_app._set_graph(state, result['graph'])
    app.session_state['tigramite'] = state
    app.run()
    assert not app.exception and not app.error


def test_app_draw_graph_without_lags(app):
    """tau_max = 0 for time series: only links at the same time."""
    app.number_input(key='effects.taumax').set_value(0).run()
    assert not app.exception and not app.error
    state = app.session_state['tigramite']
    assert state.get('output') is None              # no causal discovery
    assert state['effects.graph'].shape == (4, 4, 1)
    assert 'effects.xlag' not in {n.key for n in app.number_input}
    _draw_link(app, (0, 0), (1, 0))
    _selectbox(app, 'Cause X').set_value('X0')
    _selectbox(app, 'Effect Y (at time t)').set_value('X1')
    app.button(key='effects.run').click().run()
    assert not app.exception and not app.error
    assert app.success[-1].value.startswith('Effect on X1 of changing X0(t) ')
    # Reset removes the links and keeps tau_max
    app.button(key='effects.reset').click().run()
    graph = app.session_state['tigramite']['effects.graph']
    assert graph.shape == (4, 4, 1) and not np.any(graph != '')
    # and a larger tau_max is possible again.
    app.number_input(key='effects.taumax').set_value(1).run()
    assert not app.exception and not app.error
    assert app.session_state['tigramite']['effects.graph'].shape == (4, 4, 2)


def test_app_tau_max_of_the_fully_connected_graph(app):
    _selectbox(app, 'Start from').set_value('complete').run()
    for tau_max in (0, 3):
        app.number_input(key='effects.taumax').set_value(tau_max).run()
        assert not app.exception and not app.error
        np.testing.assert_array_equal(
            app.session_state['tigramite']['effects.graph'],
            core.complete_graph(4, tau_max))


def test_app_draw_graph_for_other_data_than_the_run(app):
    """A drawn graph kept the variables and the data of the last run."""
    app.button(key='run').click().run()
    assert _selectbox(app, 'Start from').value == 0
    next(m for m in app.multiselect if m.label == 'Variables to use'
         ).set_value(['X1', 'X2', 'X3']).run()
    assert not app.exception and not app.error
    assert _selectbox(app, 'Start from').value == 'empty'
    state = app.session_state['tigramite']
    assert state['effects.graph'].shape[0] == 3
    _draw_link(app, (0, 1), (1, 0))
    _selectbox(app, 'Cause X').set_value('X1')
    app.number_input(key='effects.xlag').set_value(1)
    _selectbox(app, 'Effect Y (at time t)').set_value('X2')
    app.button(key='effects.run').click().run()
    assert not app.exception and not app.error
    assert app.success[-1].value.startswith('Effect on X2 of changing X1(t-1)')
    # The effect in the data of the variables X1 and X2
    data = state['data']
    slope = np.polyfit(data[:-1, 0], data[1:, 1], 1)[0]
    assert float(app.success[-1].value.split(': ')[-1].split()[0].rstrip('.')
                 ) == pytest.approx(slope, abs=0.02)
    # The result of the run can still be chosen, with its variables
    _selectbox(app, 'Start from').set_value(0).run()
    assert not app.exception and not app.error
    assert app.session_state['tigramite']['effects.graph'].shape[0] == 4


def test_app_reset_graph_of_a_result(app):
    app.number_input(key='method.PCMCI+.tau_max').set_value(2)
    app.button(key='run').click().run()
    app.number_input(key='effects.taumax').set_value(4).run()
    app.button(key='effects.reset').click().run()
    assert not app.exception and not app.error
    state = app.session_state['tigramite']
    np.testing.assert_array_equal(state['effects.graph'],
                                  state['output']['graphs'][0]['graph'])


def test_app_context_method_and_chooser(app):
    app.selectbox(key='data.example').set_value('context').run()
    # The variable names follow the new data.
    assert 'C' in app.session_state['tigramite']['data_cfg']['var_names']
    # Click through the chooser: observed endogenous context that
    # persists, no hidden confounders.
    for label in ('Yes', 'Yes', 'The causal graph (causal discovery)',
                  'Yes', 'No', 'Yes', 'No', 'One graph per context', 'No',
                  'Yes'):
        next(b for b in app.button if b.key and b.key.startswith(
            'choose.answer.') and b.label == label).click().run()
    app.button(key='choose.use.L_pac.0').click().run()
    assert app.selectbox(key='method.name').value == 'PAC-PCMCI+'
    assert any('Selected PAC-PCMCI+' in s.value for s in app.success)
    app.button(key='choose.back').click().run()
    app.button(key='choose.answer.n_persist.1').click().run()
    assert any(b.key == 'choose.use.L_sac.0' for b in app.button)
    app.button(key='choose.restart').click().run()
    assert any(b.key == 'choose.answer.start.0' for b in app.button)
    next(m for m in app.multiselect
         if m.label == 'Context variables (discrete)').set_value(['C']).run()
    app.number_input(key='method.PAC-PCMCI+.tau_max').set_value(2)
    app.button(key='run').click().run()
    assert not app.exception and not app.error
    titles = _selectbox(app, 'Graph').options
    assert titles == ['PAC-PCMCI+, context 0.0', 'PAC-PCMCI+, context 1.0']


def test_app_multiple_datasets(app):
    app.selectbox(key='method.name').set_value('J-PCMCI+').run()
    assert any('needs several datasets' in w.value for w in app.warning)
    app.selectbox(key='data.example').set_value('datasets').run()
    app.selectbox(key='method.class.S').set_value('space_context')
    app.button(key='run').click().run()
    assert not app.exception and not app.error
    assert app.success[-1].value == 'Done. See the tab Results.'


def test_app_example_defaults_and_sample_caption(app):
    app.selectbox(key='data.example').select('context').run()
    assert [m.value for m in app.multiselect
            if m.label == 'Discrete variables'] == [['C']]
    app.selectbox(key='data.example').select('datasets').run()
    app.checkbox(key='data.non_timeseries').check().run()
    assert any(c.value.endswith('samples in 5 datasets.')
               for c in app.caption)
    assert not app.exception


def test_app_non_timeseries(app):
    app.checkbox(key='data.non_timeseries').check().run()
    assert not app.exception
    names = {o.split(' (')[0] for o in app.selectbox(key='method.name').options}
    assert names == {n for n, s in registry.METHODS.items()
                     if s.non_timeseries}
    assert not any(n.key and n.key.endswith('.tau_max')
                   for n in app.number_input)
    app.selectbox(key='method.name').set_value('PC algorithm').run()
    app.button(key='run').click().run()
    assert not app.exception and not app.error
    state = app.session_state['tigramite']
    assert state['output']['graphs'][0]['graph'].shape == (4, 4, 1)
    assert 'run_non_timeseries_version_of' in state['output']['script']
    # Causal effects on the lag-0 graph: no tau_max and no lag of X.
    assert state['effects.graph'].shape == (4, 4, 1)
    keys = {n.key for n in app.number_input}
    assert 'effects.taumax' not in keys and 'effects.xlag' not in keys


def test_app_data_plots(app):
    pytest.importorskip('seaborn')
    app.toggle(key='data.plot').set_value(True).run()
    assert not app.exception and not app.error
    cached = app.session_state['tigramite']['data.plots']
    assert cached['series'] and cached['density']
    # Reused on the next run; renewed for other data.
    app.run()
    assert app.session_state['tigramite']['data.plots'] is cached
    app.selectbox(key='data.example').set_value('context').run()
    assert not app.exception
    assert app.session_state['tigramite']['data.plots']['key'] != cached['key']


def test_directed_and_bidirected_link():
    """'+->' (both a directed and a bidirected link) can be drawn, edited
    in the table and is used for the effects."""
    names = ['X', 'M', 'Y']
    graph = core.empty_graph(3, 1)
    graph, _ = core.edit_link(graph, (0, 1), (2, 0), '+->')
    assert graph[0, 2, 1] == '+->'
    graph, _ = core.edit_link(graph, (2, 0), (1, 0), '+->')   # Y => M at t
    assert (graph[2, 1, 0], graph[1, 2, 0]) == ('+->', '<-+')
    assert core.graph_problems(graph, names) == []
    rows = core.link_table(graph, names)
    np.testing.assert_array_equal(core.graph_from_rows(rows, names, 1),
                                  graph)
    # Drawn as two lines: directed and bidirected (bent aside).
    layout = core.graph_layout(graph, names)
    kinds = {(e['edge'], e['kind']) for e in layout['edges'] if e['main']}
    assert {('0-2-1-0', 'oriented'), ('0-2-1-0-1', 'bidirected')} <= kinds
    # The graph is an ADMG; X -> Y with X <-> Y has no adjustment set.
    lines = core.effect_script(graph, names, [(0, -1)], [(2, 0)])
    assert any("graph_type='stationary_admg'" in line for line in lines)
    data = np.random.default_rng(0).standard_normal((300, 3))
    from tigramite import data_processing as pp
    with pytest.raises(ValueError, match='not identifiable'):
        core.run_effect(pp.DataFrame(data, var_names=names), lines)


def test_graph_semantics_for_effects():
    """PAG results are MAGs after orientation: graph type stationary_mag,
    adjustment only, ancestrality checked; drawn graphs are DAGs/ADMGs."""
    assert core.is_pag_method(config_for('LPCMCI'))
    assert core.is_pag_method(config_for('SVAR-FCI'))
    assert not core.is_pag_method(config_for('PCMCI+'))
    assert core.is_pag_method(config_for('GLDF', method_params={
        'method': 'lpcmci'}))
    data, names = core.example_data('linear')
    output = core.run(config_for('LPCMCI'), data)
    assert all(g['pag'] for g in output['graphs'])
    names = ['X', 'M', 'Y']
    graph = core.empty_graph(3, 1)
    graph, _ = core.edit_link(graph, (0, 1), (2, 0), '-->')
    lines = core.effect_script(graph, names, [(0, -1)], [(2, 0)],
                               semantics='ancestral')
    assert any("graph_type='stationary_mag'" in line for line in lines)
    with pytest.raises(ValueError, match='only adjustment'):
        core.effect_script(graph, names, [(0, -1)], [(2, 0)],
                           method='wright', semantics='ancestral')
    # X(t-1) --> Y(t) alone is invisible in a MAG: not amenable.
    from tigramite import data_processing as pp
    dataframe = pp.DataFrame(np.random.default_rng(0).standard_normal(
        (300, 3)), var_names=names)
    with pytest.raises(ValueError, match='not identifiable'):
        core.run_effect(dataframe, lines)
    # As a DAG the same graph is fine.
    ns = core.run_effect(dataframe, core.effect_script(
        graph, names, [(0, -1)], [(2, 0)]))
    assert ns['optimal_set'] == []
    # A link into X from a node not adjacent to Y makes the edge visible.
    visible, _ = core.edit_link(graph, (1, 1), (0, 0), '-->')
    ns = core.run_effect(dataframe, core.effect_script(
        visible, names, [(0, -1)], [(2, 0)], semantics='ancestral'))
    assert ns['optimal_set'] is not False
    # '+->' is not ancestral: valid in an ADMG, not in a MAG.
    both, _ = core.edit_link(graph, (0, 0), (2, 0), '+->')
    assert core.check_graph(both, 'causal') is None
    assert 'not a stationary MAG' in core.check_graph(both, 'ancestral')


def test_app_effects_on_a_pag(app):
    app.selectbox(key='method.name').set_value('LPCMCI').run()
    app.button(key='run').click().run()
    assert not app.exception and not app.error
    semantics = next(r for r in app.radio if r.label == 'Links mean')
    assert semantics.value == 'ancestral'
    assert any('PAG' in i.value for i in app.info)
    # An oriented MAG in which X(t-1) --> Y(t) is invisible.
    from tigramite.gui import app as gui_app
    state = app.session_state['tigramite']
    graph = core.empty_graph(4, 2)
    graph, _ = core.edit_link(graph, (0, 1), (2, 0), '-->')
    gui_app._set_graph(state, graph)
    app.session_state['tigramite'] = state
    app.run()
    assert not app.exception
    estimator = next(r for r in app.radio if r.label == 'Estimator')
    assert estimator.options == gui_app.ESTIMATORS[:3]
    _selectbox(app, 'Cause X').set_value('X0')
    app.number_input(key='effects.xlag').set_value(1)
    _selectbox(app, 'Effect Y (at time t)').set_value('X2')
    app.button(key='effects.run').click().run()
    assert not app.exception and not app.error
    assert any('not amenable' in w.value for w in app.warning)
    # As direct causes (a DAG) the effect is estimated.
    next(r for r in app.radio if r.label == 'Links mean').set_value(
        'causal').run()
    app.button(key='effects.run').click().run()
    assert app.success[-1].value.startswith('Effect on X2 of changing X0(t-1)')


def test_tsboss_uses_the_uploaded_mask(tmp_path):
    """TS-BOSS has no test that takes mask_type; the GUI passed none, so an
    uploaded mask was ignored."""
    rng = np.random.default_rng(3)
    data = rng.standard_normal((300, 3))
    mask = np.zeros(data.shape, dtype=bool)
    mask[:100] = True
    config = {'data': {'source': 'file', 'file_name': 'data.npy',
                       'var_names': ['A', 'B', 'C'], 'mask_file': 'mask.csv'},
              'method': 'TS-BOSS', 'method_params': {'tau_max': 1},
              'test': None, 'test_params': {},
              'special': {'mask_type': 'y'}, 'link_assumptions': [],
              'ensemble': None}
    output = core.run(config, data, mask=mask)
    assert "TSBOSS(dataframe=dataframe, mask_type='y')" in output['script']
    # the same as the library with the mask
    from tigramite import data_processing as pp
    from tigramite.further_methods.tsboss import TSBOSS
    expected = TSBOSS(pp.DataFrame(data, mask=mask), mask_type='y'
                      ).run_tsboss(tau_max=1)['graph']
    np.testing.assert_array_equal(output['graphs'][0]['graph'], expected)


def test_optimal_adjustment_set_is_marked_in_the_graph():
    """The effects tab marks the optimal adjustment set (computed from the
    graph alone) in the drawing."""
    from tigramite.causal_effects import CausalEffects
    graph = np.full((3, 3, 2), '', dtype='<U3')
    graph[0, 1, 0], graph[1, 0, 0] = '-->', '<--'   # Z(t) --> X(t)
    graph[0, 2, 0], graph[2, 0, 0] = '-->', '<--'   # Z(t) --> Y(t)
    graph[1, 2, 1] = '-->'                          # X(t-1) --> Y(t)
    graph[0, 0, 1] = '-->'
    X, Y = [(1, -1)], [(2, 0)]
    opt = core.optimal_adjustment_set(graph, X, Y)
    expected = CausalEffects(graph, graph_type='stationary_dag', X=X, Y=Y
                             ).get_optimal_set()
    assert sorted(opt) == sorted(expected) and (0, 0) in opt
    layout = core.graph_layout(graph, ['Z', 'X', 'Y'], X=[(1, 1)],
                               Y=[(2, 0)],
                               Z=[(i, -lag) for i, lag in opt])
    roles = {n['node']: n['role'] for n in layout['nodes']}
    assert roles['1,1'] == 'X' and roles['2,0'] == 'Y'
    assert roles['0,0'] == 'Z'
    # Not identifiable by adjustment (hidden confounder of X and Y).
    admg = np.full((2, 2, 1), '', dtype='<U3')
    admg[0, 1, 0], admg[1, 0, 0] = '+->', '<-+'
    assert core.optimal_adjustment_set(admg, [(0, 0)], [(1, 0)]) is None
    # A cyclic graph is not valid: no set, and no error.
    cyclic = np.full((2, 2, 1), '', dtype='<U3')
    cyclic[0, 1, 0], cyclic[1, 0, 0] = '-->', '-->'
    assert core.optimal_adjustment_set(cyclic, [(0, 0)], [(1, 0)]) is None


def test_app_quick_guide(app):
    """A short guide on the start page."""
    from tigramite.gui import app as gui_app
    assert any(e.label == 'Quick guide' for e in app.expander)
    assert 'Help me choose' in gui_app.GUIDE
    # no mask, no hint about the mask
    assert not any('does not use the mask' in i.value for i in app.info)


def test_default_effect_nodes():
    """The effects tab starts with a cause and an effect that a causal path
    connects (an effect of 0 as first result looks like an error)."""
    graph = np.full((4, 4, 3), '', dtype='<U3')
    for i in range(4):
        graph[i, i, 1] = '-->'
    graph[3, 1, 1] = '-->'                          # X3(t-1) --> X1(t)
    graph[1, 0, 1] = '-->'                          # X1(t-1) --> X0(t)
    graph[1, 2, 2] = '-->'                          # X1(t-2) --> X2(t)
    graph[3, 2, 0], graph[2, 3, 0] = '-->', '<--'   # X3(t) --> X2(t)
    # X3 has no parents but itself; X3(t-1) --> X3(t) --> X2(t)
    assert core.default_effect_nodes(graph, 1) == (3, 2)
    # at lag 2 X1 reaches X2 directly
    assert core.default_effect_nodes(graph, 2) == (1, 2)
    # without links no pair
    assert core.default_effect_nodes(core.empty_graph(3, 2), 1) is None
    # only an autodependency: the variable itself
    auto = core.empty_graph(2, 1)
    auto[0, 0, 1] = '-->'
    assert core.default_effect_nodes(auto, 1) == (0, 0)


def test_app_default_effect_has_a_causal_path(app):
    app.button(key='run').click().run()
    assert not app.exception and not app.error
    app.button(key='effects.run').click().run()
    assert not app.exception and not app.error
    effect = float(app.success[-1].value.rsplit(':', 1)[1])
    assert effect != 0
    assert not any('no causal path' in i.value for i in app.info)
    # A pair without a causal path says so: X3 of the example has no
    # parents but itself (this was the default pair before).
    _selectbox(app, 'Cause X').set_value('X0')
    app.number_input(key='effects.xlag').set_value(1)
    _selectbox(app, 'Effect Y (at time t)').set_value('X3')
    app.button(key='effects.run').click().run()
    assert not app.exception and not app.error
    assert any('no causal path' in i.value for i in app.info)


def test_complete_graph():
    graph = core.complete_graph(3, 2)
    assert graph.shape == (3, 3, 3)
    assert (graph[:, :, 1:] == '-->').all()
    assert (graph[0, 1, 0], graph[1, 0, 0]) == ('-->', '<--')
    assert (graph[1, 2, 0], graph[2, 1, 0]) == ('-->', '<--')
    assert core.check_graph(graph, 'causal') is None


@pytest.mark.parametrize('example, columns', [('linear', [0, 1, 3]),
                                              ('datasets', [0, 1, 3])])
def test_script_keeps_the_chosen_columns(example, columns):
    data, names = core.example_data(example)
    config = config_for('PCMCI+', example)
    config['data']['columns'] = columns
    config['data']['var_names'] = [names[k] for k in columns]
    subset = ({m: x[:, columns] for m, x in data.items()}
              if isinstance(data, dict) else data[:, columns])
    output = core.run(config, subset)
    assert "columns = %r" % columns in output['script']
    namespace = run_script(output['script'])
    assert namespace['var_names'] == config['data']['var_names']
    expected = core.extract_graphs(config, namespace['results'])
    for a, b in zip(expected, output['graphs']):
        assert a['graph'].shape[0] == len(columns)
        np.testing.assert_array_equal(a['graph'], b['graph'])


def test_effect_curve_and_mediators():
    data, names = core.example_data('linear')
    output = core.run(config_for('PCMCI+'), data)
    graph = output['graphs'][0]['graph']
    dataframe = output['dataframe']
    boot = {'boot_samples': 30, 'boot_blocklength': 1, 'conf_lev': 0.9}
    X, Y = [(1, -2)], [(2, 0)]
    for kwargs in [dict(method='adjustment'), dict(method='wright')]:
        ns = core.run_effect(dataframe, core.effect_script(
            graph, names, X, Y, curve=(-2., 2.), bootstrap=boot, **kwargs))
        # The linear curve has the slope of the effect (x from 0 to 1).
        assert ns['y_grid'].shape == (50, 1)
        slope = (ns['y_grid'][-1, 0] - ns['y_grid'][0, 0]) / 4.
        np.testing.assert_allclose(slope, np.ravel(ns['effect'])[0],
                                   rtol=1e-6)
        np.testing.assert_allclose(np.diff(ns['y_marks'][:, 0]),
                                   np.ravel(ns['effect']))
        # The bootstrap band contains the curve.
        assert (ns['y_band'][0] <= ns['y_grid'] + 1e-9).all()
        assert (ns['y_band'][1] >= ns['y_grid'] - 1e-9).all()
        assert ns['fig'].axes[0].get_ylabel() == 'E[X2 | do(X1(t-2) = x)]'
        import matplotlib.pyplot as plt
        plt.close(ns['fig'])
    # X3(t-1) acts on X2(t) through X3(t) (0.4 * 0.6) and through X2(t-1)
    # (0.6 * 0.5), not through X1(t).
    X, Y = [(3, -1)], [(2, 0)]
    effect = {}
    for name, mediation in [('total', None), ('X3', [(3, 0)]),
                            ('X2', [(2, -1)]), ('X1', [(1, 0)])]:
        effect[name] = np.ravel(core.run_effect(dataframe, core.effect_script(
            graph, names, X, Y, method='wright',
            mediation=mediation))['effect'])[0]
    np.testing.assert_allclose(effect['total'], 0.54, atol=0.08)
    np.testing.assert_allclose(effect['X3'], 0.24, atol=0.06)
    np.testing.assert_allclose(effect['X2'], 0.30, atol=0.06)
    np.testing.assert_allclose(effect['X3'] + effect['X2'], effect['total'])
    assert effect['X1'] == 0


def test_app_variable_subset_and_effects(app):
    next(m for m in app.multiselect if m.label == 'Variables to use'
         ).set_value(['X0', 'X1', 'X2']).run()
    assert not app.exception and not app.error
    app.number_input(key='method.PCMCI+.tau_max').set_value(2)
    app.button(key='run').click().run()
    assert not app.exception and not app.error
    state = app.session_state['tigramite']
    assert state['output_config']['data']['columns'] == [0, 1, 2]
    assert 'columns = [0, 1, 2]' in state['output']['script']
    assert state['output']['graphs'][0]['graph'].shape[0] == 3
    # Fully connected start graph, Wright's method through mediators
    _selectbox(app, 'Start from').set_value('complete').run()
    state = app.session_state['tigramite']
    assert (state['effects.graph'][:, :, 1:] == '-->').all()
    app.radio(key='effects.method').set_value(
        "Wright's path method (linear)").run()
    app.radio(key='effects.mediation').set_value('through mediators').run()
    assert any('Choose at least one mediator' in i.value for i in app.info)
    mediators = next(m for m in app.multiselect if m.label == 'Mediators')
    mediators.set_value([mediators.options[0]]).run()
    n_images = len(app.get('image'))
    app.button(key='effects.run').click().run()
    assert not app.exception and not app.error
    assert app.success[-1].value.startswith('Effect on')
    # The plot of E[Y | do(X = x)]
    assert len(app.get('image')) == n_images + 1


def test_app_nonlinear_hint(app):
    app.run()
    assert not any('linear approximation' in w.value for w in app.warning)
    app.selectbox(key='data.example').set_value('nonlinear').run()
    assert any('linear approximation' in w.value for w in app.warning)
    app.radio(key='effects.method').set_value(
        'adjustment (nearest neighbours)').run()
    assert not any('linear approximation' in w.value for w in app.warning)


def test_sklearn_model():
    for text in core.REGRESSORS + core.CLASSIFIERS:
        import_line, code, kind = core.sklearn_model(text)
        assert code == text
        assert kind == ('classifier' if text in core.CLASSIFIERS
                        else 'regressor')
        namespace = {}
        exec(import_line, namespace)  # noqa: S102 (fixed import line)
        assert text.split('(')[0] in namespace
    assert core.sklearn_model('sklearn.ensemble.ExtraTreesRegressor('
                              'n_estimators=50)') == (
        'from sklearn.ensemble import ExtraTreesRegressor',
        'ExtraTreesRegressor(n_estimators=50)', 'regressor')
    for text, match in [('Foo()', 'not a scikit-learn'),
                        ('os.system("ls")', 'not a scikit-learn'),
                        ('RandomForestRegressor(n_estimators=np.inf)',
                         'must be numbers'),
                        ('RandomForestRegressor(n_estimators="a")',
                         'n_estimators'),
                        ('SVC()', 'probability=True'),
                        ('Ridge(', 'not Python code')]:
        with pytest.raises(ValueError, match=match):
            core.sklearn_model(text)


def test_effect_with_a_classifier():
    from tigramite import data_processing as pp
    # Binary Y with P(Y = 1 | X, Z) = logistic(X + Z): the probabilities
    # of the two classes change in opposite directions.
    rng = np.random.default_rng(1)
    T = 3000
    Z = rng.normal(size=T)
    X = 0.8 * Z + rng.normal(size=T)
    Y = (rng.random(T) < 1. / (1. + np.exp(-(X + Z)))).astype(float)
    dataframe = pp.DataFrame(np.column_stack([Z, X, Y]))
    graph = core.empty_graph(3, 0)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        graph[i, j, 0], graph[j, i, 0] = '-->', '<--'
    names = ['Z', 'X', 'Y']
    boot = {'boot_samples': 20, 'boot_blocklength': 1, 'conf_lev': 0.9}
    ns = core.run_effect(dataframe, core.effect_script(
        graph, names, [(1, 0)], [(2, 0)], estimator='LogisticRegression()',
        bootstrap=boot, curve=(-2., 2.)))
    assert list(ns['classes']) == [0., 1.]
    effect = np.ravel(ns['effect'])
    np.testing.assert_allclose(effect.sum(), 0., atol=1e-9)
    # Truth: E_Z[logistic(1 + Z) - logistic(Z)] (Z standard normal)
    z = rng.normal(size=200000)
    truth = np.mean(1. / (1. + np.exp(-(1 + z))) - 1. / (1. + np.exp(-z)))
    np.testing.assert_allclose(effect[1], truth, atol=0.04)
    lower, upper = np.reshape(ns['interval'], (2, -1))
    assert lower[1] < effect[1] < upper[1]
    np.testing.assert_allclose(ns['y_grid'].sum(axis=1), 1., atol=1e-9)
    assert ns['fig'].axes[0].get_ylabel() == 'P(Y = class | do(X = x))'
    import matplotlib.pyplot as plt
    plt.close(ns['fig'])
    # A regressor of a typed model
    ns = core.run_effect(dataframe, core.effect_script(
        graph, names, [(1, 0)], [(2, 0)],
        estimator='MLPRegressor(max_iter=500, random_state=0)'))
    assert 'classes' not in ns
    assert np.isfinite(np.ravel(ns['effect'])).all()


def test_app_classifier_for_a_discrete_effect(app):
    app.selectbox(key='data.example').set_value('context').run()
    next(m for m in app.multiselect if m.label == 'Discrete variables'
         ).set_value(['C']).run()
    _selectbox(app, 'Start from').set_value('complete').run()
    _selectbox(app, 'Cause X').set_value('X')
    app.number_input(key='effects.xlag').set_value(1)
    _selectbox(app, 'Effect Y (at time t)').set_value('C').run()
    assert any('C is discrete' in c.value for c in app.caption)
    app.radio(key='effects.method').set_value(
        'adjustment (other scikit-learn model)').run()
    assert app.selectbox(key='effects.model').value == 'LogisticRegression()'
    app.button(key='effects.run').click().run()
    assert not app.exception and not app.error
    assert 'P(C = 0):' in app.success[-1].value
    assert 'P(C = 1):' in app.success[-1].value
    # A typed model; an invalid one gives an error, not an exception
    app.selectbox(key='effects.model').set_value(
        'other (type the model)').run()
    app.text_input(key='effects.model_text').set_value('Foo()').run()
    assert not app.exception
    assert any('not a scikit-learn' in e.value for e in app.error)


def test_value_caption_follows_method_and_test():
    """The explanation of the link values names the right statistic."""
    tsboss = core.value_caption({'method': 'TS-BOSS'})
    assert 'partial correlation' in tsboss and 'no p-values' in tsboss
    cmi = core.value_caption({'method': 'PCMCI+', 'test': 'CMIknn'})
    assert 'conditional mutual information' in cmi
    boot = core.value_caption({'method': 'PCMCI', 'test': 'ParCorr',
                               'ensemble': {'kind': 'bootstrap'}})
    assert 'mean over all runs' in boot and 'p-value' not in boot
    assert core.value_caption({'method': 'GLDF'}) is None


def test_non_integer_variables():
    data = np.array([[0., 1.5, np.nan], [1., 2., 3.], [999., 0.25, 2.]])
    assert core.non_integer_variables(data, missing_flag=999.) == [1]
    assert core.non_integer_variables({0: data[:2], 1: data[2:]}) == [1]


def test_effect_curve_has_the_chosen_range():
    graph = np.array([[['', '-->'], ['', '']], [['', ''], ['', '']]],
                     dtype='<U3')
    graph[0, 0, 1] = '-->'
    graph[1, 1, 1] = '-->'
    lines = core.effect_script(graph, ['A', 'B'], [(0, -1)], [(1, 0)],
                               values=(-3., 3.), curve=(-4., 5., 20))
    assert "x_grid = np.linspace(-4.0, 5.0, 20)" in lines


def test_layout_of_graph_without_lags_is_circular():
    N = 5
    graph = np.full((N, N, 1), '', dtype='<U3')
    graph[0, 1, 0], graph[1, 0, 0] = '-->', '<--'
    layout = core.graph_layout(graph, list('ABCDE'))
    xy = np.array([[n['x'], n['y']] for n in layout['nodes']])
    radii = np.hypot(*(xy - xy.mean(axis=0)).T)
    assert np.allclose(radii, radii[0])
    assert not any(label['text'] == 't' for label in layout['labels'])


def test_names_in_the_nodes_of_a_circular_graph():
    """The names were beside the nodes, and black on black in dark mode."""
    names = ['X0', 'Temp', 'Precipitation in mm', 'Pressure']
    layout = core.graph_layout(core.empty_graph(4, 0), names)
    nodes = {n['node']: n for n in layout['nodes']}
    inside = [lab for lab in layout['labels'] if lab['node'] is not None]
    assert len(inside) == 4
    for i, label in enumerate(inside):
        node = nodes[core.node_id(i, 0)]
        assert (label['x'], label['y']) == (node['x'], node['y'])
        assert (len(label['text']) * 0.6 * label['fontsize']
                <= 2 * layout['radius'])
    assert [lab['text'] for lab in inside if '\u2026' not in lab['text']] == [
        'X0', 'Temp', 'Pressure']
    # The full name is beside the node only where it was cut.
    beside = [lab['text'] for lab in layout['labels'] if lab['node'] is None]
    assert beside == ['Precipitation in mm']
    # The nodes do not touch each other.
    for N in (3, 12):
        layout = core.graph_layout(core.empty_graph(N, 0), ['long name'] * N)
        xy = np.array([[n['x'], n['y']] for n in layout['nodes']])
        assert np.hypot(*(xy[1] - xy[0])) > 2 * layout['radius'] + 30
    # With lags the names are at the rows, as before.
    layout = core.graph_layout(core.empty_graph(4, 1), names)
    assert all(lab['node'] is None for lab in layout['labels'])


def test_sklearn_estimators_are_listed_once_with_threads(monkeypatch):
    """Two sessions listed them at the same time, which could fail."""
    import threading
    import time
    import sklearn.utils
    calls = []

    def slow(type_filter):
        calls.append(1)
        time.sleep(0.2)
        return [('Model', int)]
    monkeypatch.setattr(sklearn.utils, 'all_estimators', slow)
    core._all_sklearn_estimators.cache_clear()
    try:
        threads = [threading.Thread(target=core._sklearn_estimators)
                   for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(calls) == 1
    finally:
        core._all_sklearn_estimators.cache_clear()


def test_drawn_graph_has_a_white_background():
    pytest.importorskip('altair')
    from tigramite.gui import app as gui_app
    for tau_max in (0, 2):
        layout = core.graph_layout(core.complete_graph(4, tau_max),
                                   ['X0', 'X1', 'X2', 'X3'])
        chart = gui_app.graph_chart(layout).to_dict()
        assert chart['background'] == '#ffffff'


def test_regime_pcmci_without_solution_raises_a_clear_error():
    pytest.importorskip('ortools')
    x = np.random.default_rng(0).standard_normal((100, 2))
    config = {'data': {'source': 'file', 'file_name': 'data.npy',
                       'format': 'npy', 'var_names': ['A', 'B']},
              'method': 'Regime-PCMCI',
              'method_params': {'tau_max': 1, 'num_regimes': 4,
                                'max_transitions': 1, 'num_iterations': 2,
                                'max_anneal': 1},
              'test': 'ParCorr', 'test_params': {},
              'special': {'seed': 1}, 'link_assumptions': [],
              'ensemble': None}
    with pytest.raises(ValueError, match='no annealing'):
        core.run(config, x)


# --------------------------------------------------------------------------
# Regression tests of the final review
# --------------------------------------------------------------------------

def test_suggestion_keeps_variables_with_missing_values():
    """A variable with a missing value counted as constant within each
    dataset (the DataFrame stores missing values as NaN) and was left out
    of the suggestion."""
    from tigramite import data_processing as pp
    data, names = core.example_data('linear')
    data[10, 1] = data[20, 2] = 999.
    frame = pp.DataFrame(data, var_names=names, missing_flag=999.)
    assert core._constant_variables(frame) == []
    suggestion = core.suggest(frame, tau_max_probe=5)
    assert not any('constant' in note for note in suggestion['notes'])


def test_script_with_nan_and_a_missing_flag():
    """With NaN in the data, a missing value flag given by the user was
    ignored: the flagged samples were analysed as values."""
    data, names = core.example_data('linear')
    data[5, 0] = np.nan
    data[100:130, 1] = 999.
    config = config_for('PCMCI+')
    config['data']['missing_flag'] = 999.
    output = core.run(config, data)
    used = output['dataframe'].values[0]
    assert not (used == 999.).any() and np.isnan(used).sum() == 31
    assert "np.isnan(data) | (data == 999.0)" in output['script']
    # The script shown before the run has the same lines.
    shown = core.script_text(core.make_script(
        core.complete_config(config, data)))
    assert "np.isnan(data) | (data == 999.0)" in shown


def test_value_captions_of_special_methods():
    caption = core.value_caption(config_for('Regime-PCMCI'))
    assert 'MCI test' in caption and 'largest p-value' not in caption
    caption = core.value_caption(config_for('PCMCI-Omega'))
    assert 'phase with the smallest p-value' in caption
    assert 'context test' in core.value_caption(config_for('PAC-PCMCI+'))


def test_plot_of_an_empty_graph_leaves_it_unchanged():
    """plot_time_series_graph wrote a dummy link into the graph array of
    the caller if the graph was empty."""
    import matplotlib.pyplot as plt
    from tigramite import plotting as tp
    graph = np.full((3, 3, 2), '', dtype='<U3')
    tp.plot_time_series_graph(graph=graph)
    plt.close('all')
    assert (graph == '').all()


def test_job_is_not_a_daemon_process(monkeypatch):
    """A daemon process cannot start processes, so joblib ran bootstrap
    samples and Regime-PCMCI annealings one after another."""
    from tigramite.gui import jobs
    monkeypatch.delenv('TIGRAMITE_GUI_SYNC', raising=False)
    data = np.random.default_rng(0).standard_normal((2000, 6))
    config = config_for('PCMCI+', test='CMIknn',
                        method_params={'tau_max': 5})
    config['test_params'] = {'sig_samples': 5000}
    job = jobs.Job('run_detached', (config, data))
    process = job.process
    try:
        assert not process.daemon and process in jobs._PROCESSES
    finally:
        # a dropped job stops its process
        del job
        import gc
        gc.collect()
    process.join(10)
    assert not process.is_alive()
    # So does a job whose browser session has ended (a reloaded page),
    # while the jobs of other sessions go on.
    ended = jobs.Job('run_detached', (config, data), session='ended')
    other = jobs.Job('run_detached', (config, data), session='open')
    try:
        jobs.stop_orphans(lambda session: session == 'open')
        assert not ended.process.is_alive() and other.process.is_alive()
    finally:
        ended.stop()
        other.stop()
    assert not other.process.is_alive()


def test_app_random_example_without_stationary_process(app):
    """The random example raised an exception, and the other tabs were not
    drawn, if no stationary process was found for the settings."""
    app.selectbox(key='data.example').select('random').run()
    app.number_input(key='data.random.N').set_value(10).run()
    app.number_input(key='data.random.L').set_value(60).run()
    assert not app.exception
    assert any('no stationary process was found' in e.value
               for e in app.error)
    app.number_input(key='data.random.L').set_value(8).run()
    assert not app.exception and not app.error
    assert app.session_state['tigramite']['data'].shape[1] == 10


def test_app_renamed_example_keeps_discrete_variables(app):
    app.selectbox(key='data.example').select('context').run()
    names = next(t for t in app.text_input
                 if t.label.startswith('Variable names'))
    names.set_value(', '.join(names.value.split(', ')[:-1] + ['regime'])
                    if names.value.endswith('C')
                    else names.value.replace('C', 'regime')).run()
    assert not app.exception
    assert [m.value for m in app.multiselect
            if m.label == 'Discrete variables'] == [['regime']]


def test_app_suggestion_and_plot_range_follow_the_data(app):
    app.button(key='suggest.run').click().run()
    assert any(s.value.startswith('tau_max = ') for s in app.success)
    first = [n.value for n in app.number_input if n.label == 'x from']
    app.selectbox(key='data.example').select('nonlinear').run()
    assert not app.exception
    # the suggestion was made for other data
    assert not any(s.value.startswith('tau_max = ') for s in app.success)
    # the plot range is the range of the new data
    second = [n.value for n in app.number_input if n.label == 'x from']
    assert first and second and first != second


@pytest.fixture
def browser_app(monkeypatch):
    """The app as in the browser: no processes, one thread."""
    testing = pytest.importorskip('streamlit.testing.v1')
    from tigramite.gui import jobs
    monkeypatch.setattr(jobs, 'IN_BROWSER', True)
    at = testing.AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    return at


def test_browser_shows_that_a_run_starts(browser_app):
    """In the browser a computation blocks the page and its messages, so
    nothing showed that a run or a plot was in progress."""
    app = browser_app
    app.button(key='run').click().run()
    assert not app.exception
    assert any(i.value.startswith('Running PCMCI+') for i in app.info)
    assert not app.success and not any(b.label == 'Stop' for b in app.button)
    app.run()
    assert not app.exception and not app.error
    assert [s.value for s in app.success] == ['Done. See the tab Results.']


def test_browser_shows_that_data_are_plotted(browser_app):
    pytest.importorskip('seaborn')
    app = browser_app
    state = app.session_state['tigramite']
    app.toggle(key='data.plot').set_value(True).run()
    assert any(i.value.startswith('Plotting the data') for i in app.info)
    assert 'series' not in state['data.plots']
    # the time series are shown while the densities are computed
    app.run()
    assert any(i.value.startswith('Plotting the densities') for i in app.info)
    plots = app.session_state['tigramite']['data.plots']
    assert 'series' in plots and 'density' not in plots
    app.run()
    assert not app.exception
    assert not any(i.value.startswith('Plotting') for i in app.info)
    assert 'density' in app.session_state['tigramite']['data.plots']


def test_browser_shows_that_a_suggestion_is_computed(browser_app):
    app = browser_app
    app.button(key='suggest.run').click().run()
    assert any(i.value.startswith('Probing lags') for i in app.info)
    assert 'suggestion' not in app.session_state['tigramite']
    app.run()
    assert not app.exception and not app.error
    assert 'suggestion' in app.session_state['tigramite']
    assert not any(i.value.startswith('Probing lags') for i in app.info)

