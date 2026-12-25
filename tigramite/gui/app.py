"""Tigramite GUI (Streamlit app).

Run locally with ``tigramite-gui`` (or ``streamlit run`` on this file). The
same app runs in the browser with stlite (see ``tigramite/gui/browser``).
"""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

import ast
import io
import math
import zlib

import numpy as np

from tigramite.gui.jobs import IN_BROWSER


def _tag(*parts):
    """Short id of some values, for widget keys.

    A keyed widget keeps its value when its default or its options change.
    Widgets that depend on the data get keys with the id of the data (or of
    the variable names, or of the run), so they start fresh when it changes.
    """
    return '%08x' % zlib.crc32(repr(parts).encode())


def _parse_literal(text, param):
    """Value of a text field: empty gives the default."""
    text = (text or '').strip()
    if text == '':
        return param.default
    if text in ('inf', 'np.inf'):
        return math.inf
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def param_widget(st, param, key, value=None):
    """A widget for a registry Param; returns the value.

    Parameters
    ----------
    st : module
        streamlit.
    param : registry.Param
        The parameter.
    key : str
        Widget key.
    value : optional
        Start value (default: the default of the parameter).
    """
    label = param.name
    help_text = param.help or None
    current = param.default if value is None else value
    if param.kind == 'choice':
        options = list(param.choices)
        if current not in options:
            options = [current] + options
        return st.selectbox(label, options, index=options.index(current),
                            key=key, help=help_text,
                            format_func=lambda v: repr(v)
                            if not isinstance(v, str) else v)
    if param.kind == 'bool':
        return st.checkbox(label, value=bool(current), key=key,
                           help=help_text)
    if param.kind == 'int' and current is not None:
        return int(st.number_input(label, value=int(current), step=1,
                                   key=key, help=help_text))
    if (param.kind == 'float' and current is not None
            and math.isfinite(current)):
        return float(st.number_input(label, value=float(current),
                                     format='%g', key=key, help=help_text,
                                     step=0.01 if current < 1 else 1.0))
    shown = '' if current is None else (
        'inf' if isinstance(current, float) and math.isinf(current)
        else str(current) if isinstance(current, str) else repr(current))
    text = st.text_input(label + (' (empty: default)' if param.optional
                                  else ''),
                         value=shown, key=key, help=help_text)
    return _parse_literal(text, param)


def params_form(st, params, basic, key_prefix, overrides=None,
                nested=False):
    """Basic parameters, then the others in an expander (behind a toggle
    if the form is already inside an expander).

    Parameters
    ----------
    st : module
        streamlit.
    params : list of registry.Param
        All parameters.
    basic : tuple of str
        Names shown first.
    key_prefix : str
        Prefix of the widget keys.
    overrides : dict, optional
        Start values by name.
    nested : bool
        Whether the form is inside an expander.

    Returns
    -------
    values : dict
        Value of every shown parameter.
    """
    overrides = overrides or {}
    values = {}
    first = [p for p in params if p.name in basic]
    first.sort(key=lambda p: list(basic).index(p.name))
    rest = [p for p in params if p.name not in basic]
    cols = st.columns(2)
    for k, p in enumerate(first):
        with cols[k % 2]:
            values[p.name] = param_widget(st, p, '%s.%s' % (key_prefix,
                                                             p.name),
                                          overrides.get(p.name))
    if rest:
        if nested:
            show = st.toggle('More parameters', key=key_prefix + '.more')
            if show:
                for p in rest:
                    values[p.name] = param_widget(
                        st, p, '%s.%s' % (key_prefix, p.name),
                        overrides.get(p.name))
        else:
            with st.expander('More parameters'):
                for p in rest:
                    values[p.name] = param_widget(
                        st, p, '%s.%s' % (key_prefix, p.name),
                        overrides.get(p.name))
    return values


def _narrow(st):
    """A container of about half the page width, for dropdowns whose
    options are short (full-width boxes look empty)."""
    return st.columns([3, 2])[0]


def figure_png(fig):
    buffer = io.BytesIO()
    # high resolution, so that the images stay sharp on high-density
    # screens when the browser scales them (e.g. Safari)
    fig.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
    return buffer.getvalue()


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------

def data_tab(st, state):
    from tigramite.gui import core
    st.subheader('Data')
    st.write('Time series as rows (time steps) and columns (variables). '
             'A CSV file with a header line, a .npy file, or a .npz file '
             'with one array per dataset.')
    source = st.radio('Source', ['Example data', 'Upload a file'],
                      horizontal=True, key='data.source')
    data = names = None
    data_cfg = {}
    mask = None
    if source == 'Example data':
        example = _narrow(st).selectbox(
            'Example', list(core.EXAMPLES), key='data.example',
            format_func=lambda k: core.EXAMPLES[k][0])
        params = random_example_form(st) if example == 'random' else None
        # Cached: the page is rerun on every input. A failure is kept too,
        # as the search for a stationary model takes seconds.
        failed = state.setdefault('example_errors', {})
        example_id = _tag(example, params)
        if example_id not in failed:
            try:
                data, names, true_graph = st.cache_data(
                    core.example, show_spinner=False)(example, params)
            except Exception as e:  # noqa: BLE001
                failed[example_id] = str(e) or type(e).__name__
        if example_id in failed:
            st.error('The example could not be generated%s (%s)' % (
                ': no stationary process was found for these settings. Try '
                'fewer links or a smaller largest lag.'
                if 'stationar' in failed[example_id] else '.',
                failed[example_id]))
            return None
        data_cfg = {'source': 'example', 'example': example}
        if params is not None:
            data_cfg['example_params'] = params
        with st.expander('Code that generates the example'):
            st.code(core.example_code(example, params), language='python')
            if true_graph is not None:
                st.image(st.cache_data(_true_graph_png, show_spinner=False)(
                             true_graph, names), width=420,
                         caption='True graph (without the autodependencies)')
    else:
        upload = st.file_uploader('Data file',
                                  type=['csv', 'txt', 'npy', 'npz'],
                                  key='data.file')
        cols = st.columns(2)
        delimiter_name = cols[0].selectbox(
            'Delimiter (text files)', ['comma', 'semicolon', 'tab',
                                       'whitespace'], key='data.delimiter')
        delimiter = {'comma': ',', 'semicolon': ';', 'tab': '\t',
                     'whitespace': None}[delimiter_name]
        header = cols[1].checkbox('First line holds the variable names',
                                  value=True, key='data.header')
        mask_upload = st.file_uploader(
            'Mask (optional): same shape and format as the data; nonzero '
            'entries are masked', type=['csv', 'txt', 'npy'],
            key='data.mask')
        if upload is None:
            st.info('Upload a file, or use the example data.')
            return None
        try:
            data, names, fmt = core.read_array(upload.getvalue(),
                                               upload.name, delimiter, header)
            if mask_upload is not None:
                mask, _, _ = core.read_array(mask_upload.getvalue(),
                                             mask_upload.name, delimiter,
                                             header)
                mask = mask != 0
                if np.shape(mask) != np.shape(data):
                    st.error('The mask has shape %s, the data %s.'
                             % (np.shape(mask), np.shape(data)))
                    return None
        except Exception as e:  # noqa: BLE001 (shown to the user)
            st.error('Could not read the file: %s' % e)
            return None
        data_cfg = {'source': 'file', 'file_name': upload.name,
                    'format': fmt, 'delimiter': delimiter, 'header': header,
                    'mask_file': mask_upload.name if mask_upload else None}

    N = core.n_variables(data)
    if not names or len(names) != N:
        names = ['X%d' % k for k in range(N)]
    datasets = data if isinstance(data, dict) else {0: data}
    data_id = _tag(data_cfg.get('example'), data_cfg.get('file_name'),
                   data_cfg.get('example_params'),
                   [np.shape(v) for v in datasets.values()])
    state['data_id'] = data_id
    size_caption = st.empty()

    names_text = st.text_input('Variable names (comma-separated)',
                               ', '.join(names),
                               key='data.names.' + data_id)
    var_names = [n.strip() for n in names_text.split(',')]
    if len(var_names) != N or len(set(var_names)) != N:
        st.error('Give %d different names.' % N)
        return None
    # the discrete variables of an example, under their current names
    example_discrete = []
    if data_cfg.get('source') == 'example':
        example_discrete = [
            var_names[names.index(v)] for v in core.example_discrete(
                data_cfg.get('example'), data_cfg.get('example_params'))
            if v in names]
    use = st.multiselect(
        'Variables to use', var_names, default=var_names,
        key='data.use.' + _tag(data_id, var_names),
        help='Remove variables to analyse only a subset, e.g. one of two '
             'proxies of the same quantity.')
    columns = [k for k, v in enumerate(var_names) if v in use]
    if len(columns) < 2:
        st.error('Choose at least two variables.')
        return None
    data_cfg['columns'] = columns if len(columns) < N else None
    if len(columns) < N:
        if isinstance(data, dict):
            data = {m: x[:, columns] for m, x in data.items()}
        else:
            data = data[:, columns]
        if isinstance(mask, dict):
            mask = {m: x[:, columns] for m, x in mask.items()}
        elif mask is not None:
            mask = mask[:, columns]
        var_names = [var_names[k] for k in columns]
        datasets = data if isinstance(data, dict) else {0: data}
    cols = st.columns(2)
    discrete = cols[0].multiselect(
        'Discrete variables', var_names,
        default=[v for v in example_discrete if v in var_names],
        key='data.discrete.' + _tag(data_id, var_names),
        help='Marked as discrete in data_type (needed for context '
             'variables and mixed-data tests).')
    missing_text = cols[1].text_input(
        'Missing value flag (empty: none)', '', key='data.missing',
        help='A value that marks missing samples, e.g. 999. NaN in the '
             'data is always treated as missing.')
    missing_flag = None
    if missing_text.strip():
        try:
            missing_flag = float(missing_text)
        except ValueError:
            st.error('The missing value flag must be a number.')
            return None

    non_timeseries = st.checkbox(
        'The samples have no time order (not time series)',
        key='data.non_timeseries',
        help='E.g. measurements of independent individuals or sites. The '
             'methods then estimate only links within a sample '
             '(tau_max = 0).')
    size_caption.caption('%d variables, %s %s%s.' % (
        len(var_names), ' + '.join(str(len(v)) for v in datasets.values()),
        'samples' if non_timeseries else 'time steps',
        ' in %d datasets' % len(datasets) if len(datasets) > 1 else ''))

    data_cfg.update({'var_names': var_names,
                     'discrete': [var_names.index(v) for v in discrete],
                     'missing_flag': missing_flag,
                     'non_timeseries': non_timeseries})

    if st.toggle('Plot the data', key='data.plot',
                 help='The time series and, for up to 8 variables, the '
                      'density plots of all pairs (marginal densities on '
                      'the diagonal).'):
        data_plots(st, state, datasets, var_names, data_cfg, mask, data)

    state['data'] = data
    state['mask'] = mask
    state['data_cfg'] = data_cfg
    return data_cfg


def _true_graph_png(graph, var_names):
    """PNG of the true graph of an example."""
    from tigramite import plotting as tp
    import matplotlib.pyplot as plt
    fig, _ = tp.plot_graph(graph=graph, var_names=var_names, figsize=(5, 4))
    png = figure_png(fig)
    plt.close(fig)
    return png


def random_example_form(st):
    """Settings of the random example."""
    from tigramite.gui import core
    d = core.RANDOM_EXAMPLE
    cols = st.columns(4)
    N = int(cols[0].number_input('Variables', 2, 30, d['N'],
                                 key='data.random.N'))
    max_lag = int(cols[2].number_input(
        'Largest lag', 0, 10, d['max_lag'], key='data.random.max_lag',
        help='0: all links are contemporaneous, without autodependencies. '
             'The samples are then independent of each other.'))
    # Contemporaneous links have no cycles: at most one per pair
    most = N * (N - 1) // (1 if max_lag else 2)
    if st.session_state.get('data.random.L', 0) > most:
        st.session_state['data.random.L'] = most
    L = int(cols[1].number_input(
        'Links between variables', 0, most, min(d['L'], most),
        key='data.random.L', help='Cross-links; with a largest lag above 0 '
        'each variable also depends on its own past (lag 1).'))
    T = int(cols[3].number_input('Time steps', 50, 100000, d['T'], step=100,
                                 key='data.random.T'))
    cols = st.columns(4)
    if max_lag:
        contemp = float(cols[0].number_input(
            'Share contemporaneous', 0., 1., d['contemp_fraction'], step=0.1,
            key='data.random.contemp', help='Share of the links at lag 0.'))
    else:
        contemp = 1.
        cols[0].number_input(
            'Share contemporaneous', 0., 1., 1., disabled=True,
            key='data.random.contemp_lag0',
            help='With largest lag 0 all links are at lag 0.')
    dependencies = cols[1].selectbox(
        'Dependencies', ['linear', 'nonlinear', 'both'],
        key='data.random.dependencies')
    n_discrete = int(cols[2].number_input(
        'Discrete variables', 0, N, min(d['n_discrete'], N),
        key='data.random.discrete',
        help='The last variables get three classes (split at the '
             'terciles).'))
    seed = int(cols[3].number_input('Seed', 0, 10 ** 6, d['seed'],
                                    key='data.random.seed'))
    if not max_lag:
        st.caption('The samples are independent. You can tick "The samples '
                   'have no time order" below to analyse them as such.')
    return {'N': N, 'L': L, 'max_lag': max_lag, 'contemp_fraction': contemp,
            'dependencies': dependencies, 'T': T, 'n_discrete': n_discrete,
            'seed': seed}


def data_plots(st, state, datasets, var_names, data_cfg, mask, data):
    """Time series and density plots of one dataset (with several datasets,
    the user chooses which).

    The figures are computed once per dataset and settings and then reused,
    since the density plots take a few seconds.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    from tigramite import data_processing as pp
    from tigramite import plotting as tp
    shown = next(iter(datasets))
    if len(datasets) > 1:
        shown = _narrow(st).selectbox('Dataset to plot', list(datasets),
                             key='data.plot_dataset.' + _tag(
                                 state.get('data_id'), list(datasets)))
    first = np.array(datasets[shown], dtype=float)
    non_timeseries = bool(data_cfg.get('non_timeseries'))
    missing_flag = data_cfg.get('missing_flag')
    if missing_flag is not None:
        first[first == missing_flag] = np.nan
    first_mask = mask if mask is not None and not isinstance(
        data, dict) else None
    N = first.shape[1]
    key = _tag(state.get('data_id'), var_names, missing_flag,
               data_cfg.get('discrete'), shown, non_timeseries,
               None if first_mask is None else int(first_mask.sum()))
    def frame():
        return pp.DataFrame(np.where(np.isnan(first), 999999., first),
                            var_names=var_names, missing_flag=999999.,
                            mask=first_mask)

    def series_png():
        fig, _ = tp.plot_timeseries(
            frame(), figsize=(8, 1.2 * N + 1),
            time_label='sample (no time order)' if non_timeseries
            else 'time step',
            grey_masked_samples='fill' if first_mask is not None else False)
        png = figure_png(fig)
        plt.close(fig)
        return png

    def density_png():
        categorical = [k in (data_cfg.get('discrete') or [])
                       for k in range(N)]
        # seaborn changes the global style; keep it local. A file name (here
        # a buffer) makes it save instead of show.
        buffer = io.BytesIO()
        with matplotlib.rc_context():
            matrix = tp.plot_densityplots(
                frame(), name=buffer,
                setup_args={'figsize': (1.6 * N + 1, 1.6 * N + 1)},
                add_densityplot_args={'categorical': categorical})
            plt.close(matrix.fig)
        return buffer.getvalue()

    cached = state.get('data.plots')
    if not cached or cached['key'] != key:
        cached = state['data.plots'] = {'key': key}
    # The time series first: they are quick, the densities take much longer
    if 'series' not in cached:
        if not _may_start(st, state, key + '.series', 'Plotting the data'):
            return
        with st.spinner('Plotting the data ...'):
            cached['series'] = series_png()
    cols = st.columns([3, 2])
    cols[0].image(cached['series'], caption='Samples' if non_timeseries
                  else 'Time series')
    if N > 8:
        cols[1].caption('Density plots are shown for up to 8 variables.')
        return
    with cols[1]:
        if 'density' not in cached:
            if not _may_start(st, state, key + '.density',
                              'Plotting the densities'):
                return
            with st.spinner('Plotting the densities ...'):
                cached['density'] = density_png()
        st.image(cached['density'], caption='Densities (pairs; marginals on '
                                            'the diagonal)')


def suggestion_box(st, state):
    from tigramite.gui import core
    st.markdown('**Suggestions for tau_max and the test** '
                '(`tigramite.autoconfig`)')
    probe = st.number_input('Largest lag to probe', 2, 50, 10,
                            key='suggest.probe')
    cfg = state['data_cfg']
    suggestion_id = _tag(state.get('data_id'), cfg.get('var_names'),
                         cfg.get('missing_flag'), cfg.get('discrete'))
    if st.button('Suggest', key='suggest.run'):
        state['suggest.pending'] = suggestion_id
    # (pending while the browser version shows that it starts)
    if state.get('suggest.pending') == suggestion_id and _may_start(
            st, state, 'suggest', 'Probing lags and tests'):
        state.pop('suggest.pending')
        try:
            frame = _dataframe(state, data_type=True)
            with st.spinner('Probing lags and tests ...'):
                state['suggestion'] = (suggestion_id,
                                       core.suggest(frame, int(probe)))
        except Exception as e:  # noqa: BLE001
            state.pop('suggestion', None)
            st.error('No suggestion: %s' % e)
    suggestion = state.get('suggestion')
    if suggestion and suggestion[0] != suggestion_id:
        suggestion = None
    if suggestion:
        suggestion = suggestion[1]
        tests = [suggestion['test']] + suggestion['alternatives']
        st.success('tau_max = %d, test: %s' % (suggestion['tau_max'],
                                                ' or '.join(tests)))
        for note in suggestion['notes']:
            st.caption(note)
        def use_suggestion(test):
            st.session_state['test.name'] = test
            for name in _method_names():
                st.session_state['method.%s.tau_max' % name] = \
                    suggestion['tau_max']

        for k, test in enumerate(tests):
            st.button('Use these' if len(tests) == 1 else
                      'Use tau_max and %s' % test,
                      key='suggest.use' + ('.%d' % k if k else ''),
                      on_click=use_suggestion, args=(test,))


def _method_names():
    from tigramite.gui import registry
    return registry.method_names()


def _dataframe(state, data_type=False):
    from tigramite import data_processing as pp
    cfg = state['data_cfg']
    data = state['data']
    from tigramite.gui import core
    flag = cfg.get('missing_flag')

    def one_flag(v):
        # NaN and, if given, the user's flag get one common flag
        missing = np.isnan(v)
        if flag is not None:
            missing = missing | (v == flag)
        return np.where(missing, core.MISSING_FLAG_FOR_NAN, v)

    def types(v):
        out = np.zeros(v.shape, dtype=int)
        out[:, list(cfg['discrete'])] = 1
        return out

    marked = None
    if data_type and cfg.get('discrete'):
        marked = {m: types(v) for m, v in data.items()} if isinstance(
            data, dict) else types(data)
    if isinstance(data, dict):
        data = {m: one_flag(v) for m, v in data.items()}
        mode = 'multiple'
    else:
        data = one_flag(data)
        mode = 'single'
    return pp.DataFrame(data, var_names=cfg['var_names'],
                        missing_flag=core.MISSING_FLAG_FOR_NAN,
                        analysis_mode=mode, mask=state.get('mask'),
                        data_type=marked)


def method_tab(st, state):
    from tigramite.gui import core, registry
    st.subheader('Discovery method')
    if state.get('data_cfg') is None:
        st.info('Load data first (tab Data).')
        return _follow_run(st, state)
    data_cfg = state['data_cfg']
    var_names = data_cfg['var_names']
    multiple = isinstance(state['data'], dict)
    non_timeseries = bool(data_cfg.get('non_timeseries'))

    names = registry.method_names()
    if non_timeseries:
        names = [n for n in names if registry.METHODS[n].non_timeseries]
        st.caption('Data without time order: the methods run with '
                   'tau_max = 0 (run_non_timeseries_version_of).')
    if st.session_state.get('method.name') not in names:
        st.session_state.pop('method.name', None)

    def label(name):
        spec = registry.METHODS[name]
        note = []
        if not spec.is_available():
            note.append('needs %s' % ', '.join(spec.requires))
        return name + (' (%s)' % '; '.join(note) if note else '')

    method_name = _narrow(st).selectbox('Method', names, key='method.name',
                               format_func=label)
    spec = registry.METHODS[method_name]
    st.write(spec.description)
    st.caption('Assumptions: %s Output: %s %s' % (
        spec.assumptions, spec.output,
        ('Reference: %s.' % spec.reference) if spec.reference else ''))
    if not spec.is_available():
        st.warning('%s needs the packages %s%s.' % (
            method_name, ', '.join(spec.requires),
            ', which do not run in the browser; use the local app '
            '(tigramite-gui)' if IN_BROWSER else ''))
        return _follow_run(st, state)
    if spec.multiple_datasets == 'required' and not multiple:
        st.warning('%s needs several datasets (a .npz file with one array '
                   'per dataset, or the example "Five datasets").'
                   % method_name)
        return _follow_run(st, state)
    if spec.multiple_datasets == 'no' and multiple:
        st.warning('%s works on a single dataset.' % method_name)
        return _follow_run(st, state)

    special = {}
    ready = True
    if 'context_vars' in spec.extra:
        ctx = st.multiselect('Context variables (discrete)', var_names,
                             key='method.context_vars.' + _tag(var_names))
        if not ctx:
            st.info('Choose the context variable(s).')
            ready = False
        special['context_vars'] = [var_names.index(v) for v in ctx]
        ctx_test = _narrow(st).selectbox(
            'Test for tests of the context (mixed data)',
            ['RegressionCI', 'CMIknnMixed'], key='method.context_test')
        special['context_test'] = ctx_test
    if 'node_classification' in spec.extra:
        st.write('Classify the variables (J-PCMCI+):')
        classes = {}
        cols = st.columns(min(4, len(var_names)))
        for k, name in enumerate(var_names):
            classes[k] = cols[k % len(cols)].selectbox(
                name, registry.SPECIAL_INPUTS['node_classification'],
                key='method.class.%s' % name)
        special['node_classification'] = classes
    if 'mask_type' in spec.extra and state.get('mask') is not None:
        special['mask_type'] = _narrow(st).selectbox(
            'Use the mask for', ['y', 'x', 'xy'], key='method.mask_type',
            format_func=lambda m: {
                'y': 'y: remove samples whose variable at time t is masked',
                'x': 'x: remove samples whose lagged variables are masked',
                'xy': 'xy: both'}[m])

    test_name = None
    test_values = {}
    if spec.needs_test:
        tests = registry.test_names()
        test_name = _narrow(st).selectbox(
            'Conditional independence test', tests, key='test.name',
            format_func=lambda n: n + ('' if registry.TESTS[n].is_available()
                                       else ' (needs %s)' % ', '.join(
                                           registry.TESTS[n].requires)))
        test_spec = registry.TESTS[test_name]
        st.caption(test_spec.description)
        if test_spec.data == 'discrete':
            wrong = core.non_integer_variables(
                state['data'], data_cfg.get('missing_flag'))
            if wrong:
                st.error('%s needs discrete variables with integer values. '
                         'Not discrete: %s. Use a test for continuous or '
                         'mixed data, or discretise these variables.'
                         % (test_name, ', '.join(var_names[i] for i in wrong)))
                ready = False
        if test_name in ('CMIknn', 'CMIknnMixed', 'CMIsymb', 'GPDC',
                         'GPDCtorch'):
            st.info('%s is slow: a run can take many minutes, more with '
                    'more time steps, variables and a larger tau_max. Try '
                    'ParCorr first, or fewer samples; a run can be stopped '
                    'with Stop.' % test_name)
        if test_spec.data == 'mixed' and not data_cfg.get('discrete'):
            st.info('No variable is marked as discrete (tab Data), so %s '
                    'treats all variables as continuous.' % test_name)
        if not test_spec.is_available():
            st.warning('%s needs %s.' % (test_name,
                                         ', '.join(test_spec.requires)))
            return _follow_run(st, state)
        with st.expander('Test parameters'):
            test_values = params_form(st, test_spec.params(),
                                      test_spec.basic, 'test.%s' % test_name,
                                      nested=True)
        if (state.get('mask') is not None
                and test_values.get('mask_type') in (None, 'None')):
            st.info('The test does not use the mask yet: set mask_type '
                    'under Test parameters, More parameters (e.g. y).')

    st.markdown('**Parameters**')
    method_params = [p for p in spec.params() if not (
        non_timeseries and p.name in ('tau_min', 'tau_max'))]
    method_values = params_form(st, method_params, spec.basic,
                                'method.%s' % method_name)

    link_rows = []
    if spec.link_assumptions:
        pag = core.is_pag_method({'method': method_name,
                                  'method_params': method_values})
        link_types = ['-->', 'absent', 'no -->'] + (['<->'] if pag else [])
        with st.expander('Link assumptions (known or absent links)'):
            st.caption(
                "'-->': source causes target (the link is not tested%s). "
                "'absent': no link between source and target, in either "
                "direction. 'no -->': source does not cause target; at lag "
                "0 target may still cause source%s. Lag 0 = "
                "contemporaneous."
                % ("; PCMCI-Omega still tests it in every phase"
                   if method_name == 'PCMCI-Omega' else '',
                   ", and both may have a hidden common cause. '<->': only "
                   "a hidden common cause links the two" if pag else ''))
            import pandas as pd
            table = st.data_editor(
                pd.DataFrame({'source': pd.Series([], dtype=str),
                              'lag': pd.Series([], dtype=int),
                              'target': pd.Series([], dtype=str),
                              'type': pd.Series([], dtype=str)}),
                num_rows='dynamic', key='method.links.' + _tag(var_names),
                column_config={
                    'source': st.column_config.SelectboxColumn(
                        options=var_names, required=True),
                    'target': st.column_config.SelectboxColumn(
                        options=var_names, required=True),
                    'lag': st.column_config.NumberColumn(
                        min_value=1 if method_name == 'PCMCI-Omega' else 0,
                        max_value=0 if non_timeseries else None,
                        step=1, required=True),
                    'type': st.column_config.SelectboxColumn(
                        options=link_types, required=True)})
            for _, row in table.dropna().iterrows():
                link_rows.append({'source': var_names.index(row['source']),
                                  'lag': int(row['lag']),
                                  'target': var_names.index(row['target']),
                                  'type': row['type']})

    ensemble = None
    if spec.ensembles:
        kinds = ['the data (once)', 'bootstrap samples']
        if not non_timeseries:
            kinds.append('sliding windows')
        kind = st.radio('Repeat the analysis on', kinds, horizontal=True,
                        key='method.ensemble.%d' % non_timeseries)
        if kind == 'bootstrap samples':
            cols = st.columns(3)
            ensemble = {'kind': 'bootstrap',
                        'boot_samples': int(cols[0].number_input(
                            'Samples', 2, 1000, 100, key='boot.samples')),
                        'boot_blocklength': 1 if non_timeseries else int(
                            cols[1].number_input('Block length', 1, 100, 1,
                                                 key='boot.block')),
                        'seed': int(cols[2].number_input('Seed', 0, 10**6, 0,
                                                         key='boot.seed'))}
        elif kind == 'sliding windows':
            T = len(next(iter(state['data'].values()))
                    if multiple else state['data'])
            cols = st.columns(2)
            ensemble = {'kind': 'sliding_window',
                        'window_length': int(cols[0].number_input(
                            'Window length', 10, T, min(T, max(10, T // 4)),
                            key='window.length.' + state['data_id'])),
                        'window_step': int(cols[1].number_input(
                            'Window step', 1, T, max(1, T // 8),
                            key='window.step.' + state['data_id']))}

    config = {'data': data_cfg, 'method': method_name,
              'method_params': method_values, 'test': test_name,
              'test_params': test_values, 'special': special,
              'link_assumptions': link_rows, 'ensemble': ensemble}
    if ready:
        try:
            parts = core.make_script(
                core.complete_config(config, state['data']))
            script = core.script_text(parts)
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
            ready = False
    if ready:
        with st.expander('Python script of this analysis'):
            st.code(script, language='python')
    if method_name == 'Regime-PCMCI':
        st.caption('Regime-PCMCI repeats the analysis many times and can '
                   'take minutes.')
        arrays = (state['data'].values() if multiple else [state['data']])
        flag = data_cfg.get('missing_flag')
        if any(np.isnan(a).any() or (flag is not None and (a == flag).any())
               for a in arrays):
            st.error('Regime-PCMCI does not support missing values.')
            ready = False
    job = state.get('job.run')
    if st.button('Run', type='primary', key='run',
                 disabled=not ready or job is not None):
        state['job.run.config'] = config
        state['job.run.data_id'] = state.get('data_id')
        state['job.run'] = _start_job(
            st, 'Running %s ...' % method_name, 'run_detached',
            (config, state['data'], state.get('mask')))
        st.rerun()
    _follow_run(st, state)


def _start_job(st, text, name, args):
    """A job (jobs.Job). Where jobs run in this process (tests of the app),
    the run happens here and `text` is shown meanwhile. In the browser it
    starts when _follow_job has shown that it runs."""
    from tigramite.gui import jobs
    if jobs.synchronous() and not IN_BROWSER:
        with st.spinner(text):
            return jobs.Job(name, args)
    return jobs.Job(name, args, session=_session_id())


# Shown in the browser version before a long computation
_WAIT = ('The page does not react until this is done; on a phone this can '
         'take a while.')


def _may_start(st, state, key, text):
    """Whether the long computation `key` may start in this run of the page.

    In the browser a computation blocks the page, also the messages that
    were sent just before it, so a spinner would never appear. There the
    first call shows `text` and returns False; the page then reruns by
    itself, and the second call returns True. `text` stays visible until
    the computation is done. Locally the computation can start at once.
    """
    if not IN_BROWSER:
        return True
    announced = state.setdefault('announced', set())
    if key in announced:
        announced.discard(key)
        return True
    announced.add(key)
    st.info('%s ... %s' % (text, _WAIT))
    calls = []

    def start():
        # called in this run, and again by the page when it has shown `text`
        if calls:
            st.rerun()
        calls.append(1)

    st.fragment(start, run_every=0.5)()
    return False


def _session_id():
    """Id of the browser session of this run (None if it is not known)."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx().session_id
    except Exception:  # noqa: BLE001
        return None


def _stop_orphaned_jobs():
    """Stops the runs of browser sessions that have ended (a reloaded or
    closed page): their results could not be shown, and they could not be
    stopped. Streamlit keeps the state of an ended session for some time,
    so such a run is not dropped by itself."""
    try:
        from streamlit import runtime
        from tigramite.gui import jobs
        if runtime.exists():
            jobs.stop_orphans(runtime.get_instance().is_active_session)
    except Exception:  # noqa: BLE001 (not a documented interface)
        pass


def _follow_run(st, state):
    """Shows the running or just finished method run. Called on every way
    out of the method tab, so that a run can always be stopped."""
    run_config = state.get('job.run.config')
    if run_config is None:
        return

    def finished(status, value):
        name = run_config['method']
        if status == 'ok':
            state['output'] = value
            state['output_config'] = run_config
            state['output_data_id'] = state.get('job.run.data_id')
            state['runs'] = state.get('runs', 0) + 1
            return ('success', 'Done. See the tab Results.')
        if value == 'stopped':
            return ('warning', '%s was stopped.' % name)
        return ('error', '%s failed: %s' % (name, value))

    _follow_job(st, state, 'job.run', 'Running %s' % run_config['method'],
                finished)


def _follow_job(st, state, job_key, text, on_result):
    """Shows the running job state[job_key] with a Stop button, updated
    every second in a fragment. When the job ends, its result is passed to
    on_result(status, value) and the whole page is rerun, so that the other
    tabs show the new results."""
    def follow():
        job = state.get(job_key)
        if job is None:
            return
        result = job.poll()
        if result is None and not job.can_stop:
            st.info('%s ... %s' % (text, _WAIT))
        elif result is None:
            cols = st.columns([4, 1])
            cols[0].info('%s ... %d s' % (text, job.seconds))
            if cols[1].button('Stop', key=job_key + '.stop'):
                job.stop()
                result = job.poll()
        if result is not None:
            state.pop(job_key)
            state[job_key + '.message'] = on_result(*result)
            st.rerun()

    if state.get(job_key) is not None:
        st.fragment(follow, run_every=1.)()
    message = state.pop(job_key + '.message', None)
    if message is not None:
        getattr(st, message[0])(message[1])


def results_tab(st, state):
    from tigramite.gui import core
    st.subheader('Results')
    output = state.get('output')
    if not output:
        st.info('Run a method first (tab Discovery method).')
        return
    import matplotlib.pyplot as plt
    import pandas as pd

    from tigramite import plotting as tp
    config = state['output_config']
    var_names = config['data']['var_names']
    graphs = output['graphs']
    titles = [g['title'] for g in graphs]
    choice = _narrow(st).selectbox('Graph', range(len(graphs)),
                          key='results.graph.%d' % state.get('runs', 0),
                          format_func=lambda k: titles[k])
    g = graphs[choice]
    if g.get('note'):
        st.info(g['note'])
    kind = 'Process graph' if config['data'].get('non_timeseries') else \
        st.radio('Plot', ['Process graph', 'Time series graph'],
                 horizontal=True, key='results.kind')
    kwargs = {'graph': g['graph'], 'var_names': var_names}
    if g.get('val_matrix') is not None:
        kwargs['val_matrix'] = g['val_matrix']
    if kind == 'Process graph':
        if g.get('link_width') is not None:
            kwargs['link_width'] = g['link_width']
        fig, _ = tp.plot_graph(figsize=(5, 4), **kwargs)
    else:
        fig, _ = tp.plot_time_series_graph(figsize=(6, 4), **kwargs)
    png = figure_png(fig)
    rows = core.link_table(g['graph'], var_names, g.get('val_matrix'),
                           g.get('p_matrix'), g.get('link_width'))
    left, right = st.columns([3, 2])
    with left:
        st.image(png, width=560)
    plt.close(fig)
    with right:
        st.markdown('**Links** (%d)' % len(rows))
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            'value': st.column_config.NumberColumn(format='%.3f'),
            'p-value': st.column_config.NumberColumn(format='%.1e'),
            'frequency': st.column_config.NumberColumn(format='%.2f')})
        caption = core.value_caption(config)
        if caption:
            st.caption(caption)
    cols = st.columns(3)
    cols[0].download_button('Script (.py)', output['script'],
                            file_name='tigramite_analysis.py',
                            key='dl.script')
    cols[1].download_button('Results (.npz)', core.results_npz(graphs),
                            file_name='tigramite_results.npz',
                            key='dl.npz')
    cols[2].download_button('Figure (.png)', png,
                            file_name='tigramite_graph.png', key='dl.png')


LINK_COLORS = {'oriented': '#333333', 'bidirected': '#6a3d9a',
               'unoriented': '#d62728'}
NODE_COLORS = {'': '#ffffff', 'X': '#ff9f1c', 'Y': '#2a9df4',
               'Z': '#7bd389'}


def graph_chart(layout):
    """Altair chart of a ``core.graph_layout``; nodes can be clicked."""
    import altair as alt
    import pandas as pd
    width, height = layout['width'], layout['height']
    x_scale = alt.Scale(domain=[0, width], nice=False, zero=False)
    y_scale = alt.Scale(domain=[height, 0], nice=False, zero=False)

    def xy(**extra):
        return dict(x=alt.X('x:Q', scale=x_scale, axis=None),
                    y=alt.Y('y:Q', scale=y_scale, axis=None), **extra)

    layers = []
    if layout['edges']:
        edges = pd.DataFrame(layout['edges'])
        edges['color'] = edges['kind'].map(LINK_COLORS)
        edges['opacity'] = np.where(edges['main'], 1., 0.3)
        layers.append(alt.Chart(edges).mark_line(strokeWidth=2).encode(
            **xy(detail='edge:N', order='k:Q',
                 color=alt.Color('color:N', scale=None),
                 opacity=alt.Opacity('opacity:Q', scale=None))))
    if layout['ends']:
        ends = pd.DataFrame(layout['ends'])
        ends['color'] = ends['kind'].map(LINK_COLORS)
        ends['opacity'] = np.where(ends['main'], 1., 0.3)
        ends['fill'] = np.where(ends['shape'] == 'circle', '#ffffff',
                                ends['color'])
        layers.append(alt.Chart(ends).mark_point(
            size=90, filled=True, strokeWidth=1.5).encode(
            **xy(shape=alt.Shape('shape:N', scale=None),
                 angle=alt.Angle('angle:Q', scale=None),
                 fill=alt.Fill('fill:N', scale=None),
                 stroke=alt.Stroke('color:N', scale=None),
                 opacity=alt.Opacity('opacity:Q', scale=None))))
    nodes = pd.DataFrame(layout['nodes'])
    nodes['fill'] = nodes['role'].map(NODE_COLORS)
    nodes['stroke'] = np.where(nodes['pending'], '#d62728', '#333333')
    nodes['width'] = np.where(nodes['pending'], 4., 1.5)
    pick = alt.selection_point(name='pick', fields=['node'], on='click')
    layers.append(alt.Chart(nodes).mark_point(
        size=(2. * layout['radius'])**2, filled=True, cursor='pointer').encode(
        **xy(fill=alt.Fill('fill:N', scale=None),
             stroke=alt.Stroke('stroke:N', scale=None),
             strokeWidth=alt.StrokeWidth('width:Q', scale=None),
             tooltip=alt.Tooltip('name:N', title='node'))).add_params(pick))
    labels = pd.DataFrame(layout['labels'])
    names = nodes.set_index('node')['name']
    inside = labels[labels['node'].notna()]
    if len(inside):
        # These lie on the nodes: a click on the name also picks the node.
        layers.append(alt.Chart(inside.assign(
            name=inside['node'].map(names))).mark_text(
            align='center', baseline='middle', color='#000000',
            cursor='pointer').encode(
            **xy(text='text:N', detail='node:N',
                 size=alt.Size('fontsize:Q', scale=None),
                 tooltip=alt.Tooltip('name:N', title='node'))))
    labels = labels[labels['node'].isna()]
    for align in ('right', 'center', 'left'):
        layers.append(alt.Chart(labels[labels['align'] == align]).mark_text(
            align=align, baseline='middle', fontSize=13).encode(
            **xy(text='text:N')))
    # Fixed size without autosizing: one data unit is one pixel, so the
    # arrow angles of the layout are right and clicks hit the nodes. White
    # also in the dark theme, where black names and links cannot be seen.
    return alt.layer(*layers).properties(
        width=width, height=height, padding=0, background='#ffffff',
        autosize=alt.AutoSizeParams(type='none')).configure_view(stroke=None)


def _show_chart(st, chart, key, on_select):
    """st.altair_chart at the chart's own width (Streamlit 1.55 and later)."""
    import inspect
    kwargs = dict(theme=None, key=key, on_select=on_select,
                  selection_mode='pick')
    if 'width' in inspect.signature(st.altair_chart).parameters:
        kwargs['width'] = 'content'
    else:
        kwargs['use_container_width'] = False
    return st.altair_chart(chart, **kwargs)


def _graph_clicked(key):
    """Callback of the graph drawing: add or remove links, set X or Y."""
    import streamlit as st

    from tigramite.gui import core
    state = st.session_state['tigramite']
    event = st.session_state.get(key) or {}
    points = (event.get('selection') or {}).get('pick') or []
    state['effects.clicks'] = state.get('effects.clicks', 0) + 1
    state['effects.msg'] = None
    if not points or 'node' not in points[0]:
        return
    var_names = state['effects.var_names']
    result = core.apply_click(
        state['effects.graph'], st.session_state.get('effects.mode',
                                                     'Add link'),
        core.parse_node(points[0]['node']), state.get('effects.pending'),
        st.session_state.get('effects.linktype', '-->'))
    state['effects.pending'] = result['pending']
    state['effects.msg'] = result['message']
    if 'X' in result:
        st.session_state['effects.x.' + state['effects.wid']] = \
            var_names[result['X'][0]]
        st.session_state['effects.xlag'] = result['X'][1]
    if 'Y' in result:
        st.session_state['effects.y.' + state['effects.wid']] = \
            var_names[result['Y'][0]]
    if result['graph'] is not None:
        _set_graph(state, result['graph'])


def _reset_graph(state, start, source):
    """Callback of 'Reset graph'. A drawn graph keeps the chosen tau_max,
    the graph of a result gets its own."""
    import streamlit as st

    from tigramite.gui import core
    if source in ('empty', 'complete'):
        make = core.empty_graph if source == 'empty' else core.complete_graph
        start = make(start.shape[0], state['effects.graph'].shape[2] - 1)
    elif 'effects.taumax' in st.session_state:
        st.session_state['effects.taumax'] = start.shape[2] - 1
    _set_graph(state, start)


def _clear_pending():
    import streamlit as st
    st.session_state['tigramite']['effects.pending'] = None


def _set_graph(state, graph):
    """Replace the graph being edited (also resets the link table)."""
    from tigramite.gui import core
    state['effects.graph'] = graph
    state['effects.pending'] = None
    state['effects.version'] = state.get('effects.version', 0) + 1
    state['effects.base_rows'] = core.link_table(
        graph, state['effects.var_names'])


EFFECT_MODES = ['Add link', 'Remove link', 'Set X', 'Set Y']
MODE_HELP = {
    'Add link': 'Click a node, then a second node. A link between '
                'different times points forward in time; at the same time '
                'it points from the first to the second node. Clicking an '
                'existing link in the other order reverses it.',
    'Remove link': 'Click the two nodes of the link.',
    'Set X': 'Click the cause X (orange).',
    'Set Y': 'Click the effect Y (blue).'}


def effects_tab(st, state):
    from tigramite.gui import core
    st.subheader('Causal effects')
    st.write('Draw the causal graph, or edit a graph found in the tab '
             'Method. Then choose the cause X and the effect Y, and estimate '
             'the effect of an intervention on X on Y. A drawn graph needs '
             'no causal discovery, only the data of the tab Data.')
    output = state.get('output')
    run_data = state['output_config']['data'] if output else None
    has_data = state.get('data') is not None and state.get('data_cfg')
    if not output and not has_data:
        st.info('Load data first (tab Data). Then draw a graph here, or run '
                'a method.')
        return _follow_effect(st, state)
    import pandas as pd
    graphs = output['graphs'] if output else []
    # Drawn graphs are for the data of the tab Data, results for the data
    # of the run. A result for the current data is the first choice.
    own_data = state['data_cfg'] if has_data else run_data
    current = bool(output) and (
        not has_data or (state.get('output_data_id') == state.get('data_id')
                         and list(run_data['var_names'])
                         == list(own_data['var_names'])))
    drawn_options = ['empty', 'complete']
    options = ([*range(len(graphs)), *drawn_options] if current
               else [*drawn_options, *range(len(graphs))])
    # Widgets whose options depend on the results or the data get new keys
    # when these change, so they start fresh (a new result is selected).
    source = _narrow(st).selectbox(
        'Start from', options, key='effects.source.' + _tag(
            state.get('runs', 0), current, own_data['var_names']),
        format_func=lambda k: {
            'empty': 'empty graph (draw the links)',
            'complete': 'fully connected graph (remove links)'}.get(k) or (
                'result%s: %s' % ('' if current else ' for other data',
                                  graphs[k]['title'])))
    drawn = source in drawn_options
    config_data = own_data if drawn else run_data
    from_run = not drawn or not has_data
    var_names = list(config_data['var_names'])
    non_timeseries = config_data.get('non_timeseries')
    N = len(var_names)
    wid = _tag(state.get('runs', 0), var_names)
    state['effects.wid'] = wid
    key_x, key_y = 'effects.x.' + wid, 'effects.y.' + wid
    if drawn and has_data:
        st.caption('Nodes: the %d variables of the tab Data. Choose them '
                   'there under "Variables to use".' % N)
    if source == 'empty':
        start = core.empty_graph(N, 0 if non_timeseries else 2)
    elif source == 'complete':
        start = core.complete_graph(N, 0 if non_timeseries else 2)
    else:
        start = np.asarray(graphs[source]['graph'])
    origin = (source, tuple(var_names), start.shape,
              hash(start.tobytes()))
    state['effects.var_names'] = var_names
    if state.get('effects.origin') != origin:
        state['effects.origin'] = origin
        _set_graph(state, start)
        st.session_state['effects.taumax'] = start.shape[2] - 1
        # Start with a cause and an effect that a causal path connects (for
        # a new graph source only, so that the choice does not jump while
        # the graph is edited)
        state['effects.default'] = core.default_effect_nodes(
            start, min(1, start.shape[2] - 1))
    default_x, default_y = state.get('effects.default') or (0, N - 1)
    # What a link means: one choice per graph. The PAGs of the methods for
    # hidden confounders give MAGs after orientation (ancestral relations);
    # drawn graphs and the graphs of the other methods are DAGs or ADMGs.
    pag = not drawn and bool(graphs[source].get('pag'))
    semantics = st.radio(
        'Links mean', ['causal', 'ancestral'], horizontal=True,
        index=1 if pag else 0, key='effects.semantics.' + _tag(origin),
        format_func={'causal': 'direct causes (DAG or ADMG)',
                     'ancestral': 'ancestral relations (MAG)'}.get,
        help='Direct causes: X --> Y is a direct causal link, X <-> Y a '
             'hidden common cause. Ancestral relations: X --> Y means that '
             'X is an ancestor of Y, as for the graphs of LPCMCI, SVAR-FCI '
             'and SVAR-RFCI (PAGs) after orienting the circle marks; a '
             'drawn direct cause is also an ancestor.')
    if source == 'complete':
        st.info('All links up to tau_max. Contemporaneous links point from '
                'the earlier to the later variable in the list of variables. '
                'Remove the links you know are absent, and reverse '
                'contemporaneous links where needed.')
    if pag:
        st.info('This graph is a PAG from a method for hidden confounders. '
                'Its links are ancestral relations: after orienting the '
                'circle marks it is a MAG. Orienting a circle mark picks one '
                'MAG of the class found; the estimate holds for that MAG. '
                'Only adjustment applies, if the MAG is amenable.')
    cols = st.columns([3, 1, 1])
    mode = cols[0].radio('Click mode', EFFECT_MODES, horizontal=True,
                         key='effects.mode', on_change=_clear_pending)
    link_types = ['-->', '<->'] if semantics == 'ancestral' else [
        '-->', '<->', '+->']
    if st.session_state.get('effects.linktype') not in link_types:
        st.session_state.pop('effects.linktype', None)
    if mode == 'Add link':
        cols[1].radio('Link', link_types, key='effects.linktype',
                      format_func={'-->': 'directed',
                                   '<->': 'bidirected',
                                   '+->': 'both'}.get,
                      help='Directed: a direct cause (or, in a MAG, an '
                           'ancestor). Bidirected: a hidden common cause. '
                           'Both: a direct cause and a hidden common cause '
                           '(not in a MAG).')
    graph = state['effects.graph']
    used = [tau for tau in range(graph.shape[2])
            if np.any(graph[:, :, tau] != '')]
    tau_max = 0 if non_timeseries else cols[2].number_input(
        'tau_max', min_value=0 if source == 'complete' else max([0, *used]),
        max_value=20, step=1, key='effects.taumax',
        help='Largest lag in the graph. 0: only links at the same time, and '
             'the nodes are drawn on a circle. It cannot be smaller than '
             'the largest lag of a link in the graph, except for the fully '
             'connected graph, where these links are dropped.')
    if tau_max != graph.shape[2] - 1:
        _set_graph(state, core.resize_graph(graph, int(tau_max),
                                            complete=source == 'complete'))
    st.button('Reset graph', key='effects.reset', on_click=_reset_graph,
              args=(state, start, source))
    st.caption(MODE_HELP[mode] + ' Red links are not oriented.')
    if state.get('effects.msg'):
        st.warning(state['effects.msg'])

    chart_box = st.container()
    with st.expander('Links as a table'):
        base = state.get('effects.base_rows') or [
            {'source': var_names[0], 'lag': 0, 'link': '',
             'target': var_names[0]}]
        table = st.data_editor(
            pd.DataFrame(base, columns=['source', 'lag', 'link', 'target']),
            num_rows='dynamic',
            key='effects.table.%d' % state['effects.version'],
            column_config={
                'source': st.column_config.SelectboxColumn(options=var_names),
                'target': st.column_config.SelectboxColumn(options=var_names),
                'lag': st.column_config.NumberColumn(max_value=0, step=1),
                'link': st.column_config.SelectboxColumn(
                    options=['-->', '<--', '<->', '+->', '<-+', 'o-o',
                             'x-x', 'o->',
                             '<-o', ''])})
        try:
            edited = core.graph_from_rows(
                table.dropna(subset=['source', 'target']).to_dict('records'),
                var_names, state['effects.graph'].shape[2] - 1)
            state['effects.graph'] = edited
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    graph = state['effects.graph']
    tau_max = graph.shape[2] - 1
    if st.session_state.get('effects.xlag', 0) > tau_max:
        st.session_state['effects.xlag'] = tau_max
    x_var = st.session_state.get(key_x, var_names[default_x])
    x_lag = min(int(st.session_state.get('effects.xlag', 1)), tau_max)
    y_var = st.session_state.get(key_y, var_names[default_y])
    # The optimal adjustment set (needs no data) is marked in the graph.
    optimal = None
    if (str(st.session_state.get('effects.method') or 'adjustment')
            .startswith('adjustment') and x_var in var_names
            and y_var in var_names):
        optimal = core.optimal_adjustment_set(
            graph, [(var_names.index(x_var), -x_lag)],
            [(var_names.index(y_var), 0)], semantics)
    layout = core.graph_layout(
        graph, var_names,
        X=[(var_names.index(x_var), x_lag)] if x_var in var_names else [],
        Y=[(var_names.index(y_var), 0)] if y_var in var_names else [],
        Z=[(i, -lag) for i, lag in optimal or [] if -lag <= tau_max],
        pending=state.get('effects.pending'))
    with chart_box:
        chart_key = 'effects.draw.%d' % state.get('effects.clicks', 0)
        _show_chart(st, graph_chart(layout), chart_key,
                    lambda: _graph_clicked(chart_key))
        if optimal is not None:
            st.caption('Orange: X, blue: Y, green: the optimal adjustment '
                       'set (Runge, NeurIPS 2021): %s.' % (
                           ', '.join('%s(t%s)' % (var_names[i],
                                                  '%+d' % lag if lag else '')
                                     for i, lag in optimal) or 'empty'))
    problems = core.graph_problems(graph, var_names)
    if problems:
        st.warning('Orient these links first: %s' % '; '.join(problems))
        return _follow_effect(st, state)
    invalid = core.check_graph(graph, semantics)
    if invalid:
        st.warning('%s: %s' % ('The graph is not a valid MAG'
                               if semantics == 'ancestral' else
                               'The graph is not valid', invalid))
        return _follow_effect(st, state)

    cols = st.columns(2)
    x_var = cols[0].selectbox('Cause X', var_names, index=default_x,
                              key=key_x)
    x_lag = 0 if tau_max == 0 else cols[0].number_input(
        'Lag of X (t - lag)', 0, tau_max, min(1, tau_max), key='effects.xlag')
    y_var = cols[1].selectbox('Effect Y (at time t)', var_names,
                              index=default_y, key=key_y)
    estimators = (ESTIMATORS[:3] if semantics == 'ancestral'
                  else ESTIMATORS)
    if st.session_state.get('effects.method') not in estimators:
        st.session_state.pop('effects.method', None)
    method = st.radio('Estimator', estimators, key='effects.method',
                      help='In a MAG only adjustment applies: Wright\'s '
                           'method and the natural direct effect need '
                           'direct causal links.')
    X = [(var_names.index(x_var), -int(x_lag))]
    Y = [(var_names.index(y_var), 0)]
    nonlinear = _nonlinear_hint(state, from_run)
    if nonlinear and 'linear' in method and 'nonparametric' not in method:
        st.warning('%s A linear estimator gives only a linear '
                   'approximation of the effect. The nearest neighbours '
                   'estimator also finds nonlinear effects (it needs more '
                   'data).' % nonlinear)
    mediation = None
    if method.startswith('Wright'):
        part = st.radio('Effect', ['total', 'direct only',
                                   'through mediators'], horizontal=True,
                        key='effects.mediation',
                        help='Through mediators: only the causal paths '
                             'from X to Y that pass through at least one '
                             'of the chosen nodes.')
        mediation = 'direct' if part == 'direct only' else None
        if part == 'through mediators':
            nodes = [(i, -lag) for lag in range(int(x_lag), -1, -1)
                     for i in range(N) if (i, -lag) not in X + Y]
            mediation = st.multiselect(
                'Mediators', nodes, key='effects.mediators.' + wid,
                format_func=lambda n: var_names[n[0]] if non_timeseries
                else '%s(t%s)' % (var_names[n[0]],
                                   '%+d' % n[1] if n[1] else ''))
            if not mediation:
                st.info('Choose at least one mediator.')
                return _follow_effect(st, state)
    cols = st.columns(2)
    x0 = cols[0].number_input('X from', value=0.0, key='effects.x0')
    x1 = cols[1].number_input('X to', value=1.0, key='effects.x1')
    kind = ('wright' if method.startswith('Wright') else 'mediation'
            if method.startswith('natural') else 'adjustment')
    estimator = 'knn' if 'neighbours' in method else 'linear'
    y_discrete = Y[0][0] in (config_data.get('discrete') or [])
    if kind == 'adjustment' and 'other' in method:
        choices = (core.CLASSIFIERS + core.REGRESSORS if y_discrete
                   else core.REGRESSORS) + ['other (type the model)']
        if st.session_state.get('effects.model') not in choices:
            st.session_state.pop('effects.model', None)
        cols = st.columns(2)
        estimator = cols[0].selectbox(
            'Model', choices, key='effects.model',
            help='Classifiers (for a discrete Y) give the change of the '
                 'probability of each class of Y. Regressors give the '
                 'change of the expected value of Y.')
        if estimator == choices[-1]:
            estimator = cols[1].text_input(
                'scikit-learn model', 'ExtraTreesRegressor(n_estimators=200)',
                key='effects.model_text',
                help='Any scikit-learn regressor or classifier with its '
                     'arguments, e.g. GradientBoostingRegressor('
                     'max_depth=3). Classifiers need class probabilities '
                     '(predict_proba).')
    elif kind == 'adjustment' and y_discrete:
        st.caption('%s is discrete. With "other scikit-learn model" and a '
                   'classifier, the effect is the change of the probability '
                   'of each class.' % y_var)
    bootstrap = None
    if kind != 'mediation' and st.checkbox(
            'Bootstrap confidence interval', key='effects.bootstrap',
            help='Repeats the estimation on samples drawn with replacement '
                 'from the data (CausalEffects.fit_bootstrap_of) and gives '
                 'the percentile interval of these estimates.'):
        cols = st.columns(3)
        bootstrap = {
            'boot_samples': cols[0].number_input(
                'Bootstrap samples', 10, 5000, 100, step=10,
                key='effects.boot_samples'),
            'boot_blocklength': 1 if non_timeseries else cols[1].number_input(
                'Block length', 1, 1000, 1, key='effects.boot_blocklength',
                help='Time steps drawn together. Lagged variables are '
                     'shifted with each sample, so lagged dependencies '
                     'are kept also for block length 1. A longer block '
                     'also keeps dependencies of the residuals over time.'),
            'conf_lev': cols[2].selectbox(
                'Confidence level', [0.9, 0.95, 0.99],
                key='effects.conf_lev')}
    dataframe = output['dataframe'] if from_run else _dataframe(state)
    curve = None
    if kind != 'mediation':
        data_range = _value_range(dataframe, X[0][0]) or (min(x0, x1),
                                                          max(x0, x1))
        default = (min(data_range[0], x0, x1), max(data_range[1], x0, x1))
        if default[1] <= default[0]:
            default = (default[0] - 1., default[0] + 1.)
        with st.expander('Range of the plot of E[Y | do(X = x)]'):
            st.caption('By default from the 1st to the 99th percentile of '
                       '%s in the data, extended to X from and X to.'
                       % x_var)
            cols = st.columns(3)
            tag = _tag(x_var, x_lag, x0, x1, default)
            c0 = cols[0].number_input('x from', value=float(default[0]),
                                      key='effects.curve0.' + tag)
            c1 = cols[1].number_input('x to', value=float(default[1]),
                                      key='effects.curve1.' + tag)
            n = cols[2].number_input('Number of points', 2, 1000, 50,
                                     key='effects.curve_n')
        if c1 <= c0:
            st.error('The plot range needs x to larger than x from.')
            return _follow_effect(st, state)
        curve = (c0, c1, int(n))
    try:
        lines = core.effect_script(
            graph, var_names, X, Y, estimator=estimator, method=kind,
            values=(x0, x1), mediation=mediation, semantics=semantics,
            bootstrap=bootstrap, curve=curve)
    except ValueError as e:
        st.error(str(e))
        return _follow_effect(st, state)
    with st.expander('Python code'):
        st.code('\n'.join(lines), language='python')
    job = state.get('job.effect')
    if st.button('Estimate', type='primary', key='effects.run',
                 disabled=job is not None):
        state['job.effect.context'] = {
            'x_label': x_var if non_timeseries else '%s(t%s)' % (
                x_var, '-%d' % x_lag if x_lag else ''),
            'x_var': x_var, 'y_var': y_var, 'x0': x0, 'x1': x1,
            'bootstrap': bootstrap, 'curve': curve, 'var_names': var_names,
            'semantics': semantics}
        state['job.effect'] = _start_job(st, 'Estimating ...',
                                         'effect_summary', (dataframe, lines))
        st.rerun()
    _follow_effect(st, state)


def _follow_effect(st, state):
    """Shows the running or just finished effect estimation. Called on
    every way out of the effects tab, so that it can always be stopped."""
    context = state.get('job.effect.context')
    if context is None:
        return

    def finished(status, value):
        if status == 'ok':
            state['effects.result'] = (value, context)
            return None
        if value == 'stopped':
            return ('warning', 'The estimation was stopped.')
        if 'not identifiable' in value and context.get('semantics') == \
                'ancestral':
            return ('warning',
                    'The MAG is not amenable for this X and Y: a causal path '
                    'from X starts with an invisible edge, on which a hidden '
                    'confounder may act. No adjustment set exists in this '
                    'MAG. A link into X from a variable that is not adjacent '
                    'to Y would make the edge visible.')
        if 'not identifiable' in value:
            return ('warning',
                    'The effect is not identifiable by adjustment in this '
                    'graph: hidden confounders (<->) leave no valid '
                    'adjustment set. Front-door, do-calculus or instrumental '
                    'variables may help; they are not in tigramite.')
        return ('error', 'Estimation failed: %s' % value)

    _follow_job(st, state, 'job.effect',
                'Estimating%s' % (' on %d bootstrap samples'
                                  % context['bootstrap']['boot_samples']
                                  if context.get('bootstrap') else ''),
                finished)
    if state.get('effects.result') is not None:
        _show_effect(st, *state.pop('effects.result'))


def _show_effect(st, summary, context):
    """Shows the result of an effect estimation (core.effect_summary)."""
    effect = np.ravel(summary['effect'])
    classes = summary['classes']
    names = (['P(%s = %s): ' % (context['y_var'], '%g' % c if isinstance(
        c, (int, float, np.number)) else c) for c in classes]
        if classes is not None and len(classes) == len(effect)
        else [''] * len(effect))
    bootstrap = context['bootstrap']
    if bootstrap and summary['interval'] is not None:
        interval = np.reshape(summary['interval'], (2, -1))
        values = ', '.join(
            '%s%.4g (%g%% confidence interval %.4g to %.4g)'
            % (n, v, 100 * bootstrap['conf_lev'], lo, hi)
            for n, v, lo, hi in zip(names, effect, *interval))
    else:
        values = ', '.join('%s%.4g' % (n, v) for n, v in zip(names, effect))
    st.success('Effect on %s of changing %s from %g to %g: %s'
               % (context['y_var'], context['x_label'], context['x0'],
                  context['x1'], values))
    if summary['figure'] is not None:
        quantity = ('P(%s = class | do(%s = x))' if classes is not None
                    else 'E[%s | do(%s = x)]') % (context['y_var'],
                                                  context['x_label'])
        curve = context['curve']
        st.image(summary['figure'], width=480,
                 caption='Estimated %s for x from %g to %g; the dots mark X '
                         'from and X to.' % (quantity, curve[0], curve[1]))
    if summary['no_causal_path']:
        st.info('There is no causal path from %s to %s in this graph, so the '
                'effect is 0.' % (context['x_label'], context['y_var']))
    if 'optimal_set' in summary:
        opt = summary['optimal_set']
        var_names = context['var_names']
        st.caption('Optimal adjustment set: %s' % (
            'none (not identifiable)' if opt is False else
            ', '.join('%s(t%+d)' % (var_names[i], lag)
                      for i, lag in opt) or 'empty'))


NONLINEAR_TESTS = ('GPDC', 'GPDCtorch', 'CMIknn', 'CMIknnMixed')


def _nonlinear_hint(state, from_run=True):
    """Why the data may be nonlinear (a sentence), or None. from_run: the
    graph comes from the last run."""
    config = state.get('output_config') or {}
    if from_run and state.get('output') and config.get('test') in NONLINEAR_TESTS:
        return ('The graph was found with %s, a test for nonlinear '
                'dependencies.' % config['test'])
    data_cfg = state.get('data_cfg') or {}
    if data_cfg.get('example') == 'nonlinear':
        return 'The example data have nonlinear dependencies.'
    for node, label, _ in _choose_state_or_none(state):
        if node in ('e_linear', 'e_med_linear') and label == 'No':
            return ('In "Help me choose" you answered that the '
                    'dependencies are not linear.')
    return None


def _choose_state_or_none(state):
    try:
        return _choose_state()['trail']
    except Exception:  # noqa: BLE001 (no chooser state, e.g. in tests)
        return []


def _value_range(dataframe, i):
    """The 1st and 99th percentile of variable i in the data (None if
    it has no values)."""
    values = np.concatenate([np.ravel(v[:, i])
                             for v in dataframe.values.values()])
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None
    lo, hi = np.percentile(values, [1, 99])
    return (float(np.round(lo, 3)), float(np.round(hi, 3))) if hi > lo else None


ESTIMATORS = ['adjustment (linear regression)',
              'adjustment (nearest neighbours)',
              'adjustment (other scikit-learn model)',
              "Wright's path method (linear)",
              'natural direct effect (nonparametric mediation)']

KIND_LABEL = {'question': 'Question', 'assumption': 'Assumption',
              'data': 'Data'}


def _choose_state():
    import streamlit as st
    return st.session_state['tigramite'].setdefault(
        'choose', {'trail': [], 'current': 'start', 'settings': {},
                   'used': None})


def _choose_go(next_key, label, settings):
    state = _choose_state()
    state['trail'].append((state['current'], label, dict(state['settings'])))
    state['settings'].update(settings or {})
    state['current'] = next_key
    state['used'] = None


def _choose_back():
    state = _choose_state()
    if state['trail']:
        state['current'], _, state['settings'] = state['trail'].pop()
    state['used'] = None


def _choose_restart():
    state = _choose_state()
    state.update(trail=[], current='start', settings={}, used=None)


def _choose_use(item, settings):
    """Select a suggested method or estimator in the other tabs."""
    import streamlit as st
    state = _choose_state()
    settings = {**settings, **item.get('settings', {})}
    if 'method' in item:
        st.session_state['data.non_timeseries'] = bool(
            settings.get('non_timeseries'))
        st.session_state['method.name'] = item['method']
        if settings.get('test'):
            st.session_state['test.name'] = settings['test']
        if settings.get('gldf_method'):
            st.session_state['method.GLDF.method'] = settings['gldf_method']
        state['used'] = 'Selected %s in the tab Discovery method%s.' % (
            item['method'], ' with the test %s' % settings['test']
            if settings.get('test') else '')
    else:
        st.session_state['effects.method'] = item['estimator']
        if settings.get('direct'):
            st.session_state['effects.mediation'] = 'direct only'
        state['used'] = 'Selected %s in the tab Causal effects.' % (
            item['estimator'])


def chooser_tab(st, state):
    from tigramite.gui import chooser
    st.subheader('Which method?')
    st.caption(chooser.CREDIT)
    choose = _choose_state()
    if choose['trail']:
        st.caption(' › '.join(
            '%s %s' % (chooser.NODES[key]['text'] if key in chooser.NODES
                       else 'Prepared the data:', label)
            for key, label, _ in choose['trail']))
    key = choose['current']
    if key in chooser.NODES:
        node = chooser.NODES[key]
        st.markdown('*%s*' % KIND_LABEL[node['kind']])
        st.markdown('**%s**' % node['text'])
        if node['help']:
            st.caption(node['help'])
        cols = st.columns(min(len(node['answers']), 4))
        for k, answer in enumerate(node['answers']):
            cols[k % len(cols)].button(
                answer['label'], key='choose.answer.%s.%d' % (key, k),
                on_click=_choose_go,
                args=(answer['next'], answer['label'],
                      answer.get('settings')))
    else:
        leaf = chooser.LEAVES[key]
        if leaf['kind'] == 'none':
            st.warning(leaf['text'])
        elif leaf['kind'] == 'step':
            st.info(leaf['text'])
            st.button('Continue with the prepared data', key='choose.continue',
                      on_click=_choose_go,
                      args=(leaf['next'], 'continue', {}))
        else:
            settings = choose['settings']
            if settings.get('non_timeseries'):
                st.caption('For data without time order (tab Data: no time '
                           'order); the methods run with tau_max = 0.')
            if settings.get('test'):
                st.caption('Test: %s.' % settings['test'])
            for k, item in enumerate(leaf['items']):
                cols = st.columns([3, 1])
                name = item.get('method') or item.get('estimator')
                cols[0].markdown('**%s**%s' % (
                    name, ': ' + item['note'] if item['note'] else ''))
                cols[1].button('Use', key='choose.use.%s.%d' % (key, k),
                               on_click=_choose_use, args=(item, settings))
            if leaf['text']:
                st.caption(leaf['text'])
            if choose.get('used'):
                st.success(choose['used'])
    cols = st.columns(4)
    if choose['trail']:
        cols[0].button('Back', key='choose.back', on_click=_choose_back)
        cols[1].button('Start over', key='choose.restart',
                       on_click=_choose_restart)
    st.caption('The tab Data also suggests tau_max and the conditional '
               'independence test from the data.')


GUIDE = """
1. **Data**: use an example, or upload a file. Rows are time steps (or
   samples), columns are variables: a CSV or text file, a .npy file, or a
   .npz file with one array per dataset. Missing values are NaN, or a flag
   value such as 999; the methods leave out the samples that need a missing
   value (Regime-PCMCI does not support missing values). A mask file of the same shape marks values to leave
   out; the tab Discovery method sets for which variables it is used
   (`mask_type`).
   You can choose which variables to use. The tab also suggests `tau_max`
   and the conditional independence test.
2. **Discovery method**: choose a causal discovery method and the test, then run it.
3. **Results**: the graph, the table of links, and downloads (script,
   results, figure).
4. **Causal effects**: estimate an effect on the found graph, or on a graph
   you draw by clicking (starting from an empty or a fully connected
   graph of your variables; no causal discovery is needed). With `tau_max`
   0 the graph has no lags. The effect is estimated with a scikit-learn model of your choice, optionally with a
   bootstrap confidence interval. A plot shows
   the estimated E[Y | do(X = x)] over the range of X.
5. **Help me choose**: questions about your data and question; the answers
   lead to the methods whose assumptions fit.

Every analysis comes with its Python script, so you can repeat and extend it
with tigramite in Python.
"""


def main():
    import streamlit as st
    st.set_page_config(page_title='Tigramite', layout='wide')
    state = st.session_state.setdefault('tigramite', {})
    if not IN_BROWSER:
        _stop_orphaned_jobs()
    st.title('Tigramite')
    st.caption('Causal discovery and causal effect estimation for time '
               'series. %s' % ('Runs in your browser: your data stays on '
                               'your computer.' if IN_BROWSER else
                               'Running locally.'))
    with st.expander('Quick guide',
                     expanded=state.get('data_cfg') is None):
        st.markdown(GUIDE)
    tabs = st.tabs(['Data', 'Discovery method', 'Results',
                    'Causal effects', 'Help me choose'])
    with tabs[0]:
        data_cfg = data_tab(st, state)
        if data_cfg is not None:
            st.divider()
            if data_cfg.get('non_timeseries'):
                st.caption('The suggestions for tau_max and the test need '
                           'time series.')
            else:
                suggestion_box(st, state)
        else:
            state['data_cfg'] = None
    with tabs[1]:
        method_tab(st, state)
    with tabs[2]:
        results_tab(st, state)
    with tabs[3]:
        effects_tab(st, state)
    with tabs[4]:
        chooser_tab(st, state)


if __name__ == '__main__':
    main()
