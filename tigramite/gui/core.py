"""Core of the tigramite GUI: data loading, Python scripts and runs.

Everything here is plain Python without a user interface, so it can be
tested and used in scripts. An analysis is described by a configuration
dictionary. ``make_script`` turns it into a Python script, and ``run``
executes exactly this script (without the lines that load the data, which
are passed in). The script a user downloads is therefore the code that
produced the results.

Configuration::

    {
      'data': {
        'source': 'file' or 'example',
        'file_name': 'data.csv', 'format': 'csv', 'npy' or 'npz',
        'delimiter': ',', 'header': True,       # csv only
        'example': 'linear', ...,               # source 'example'
        'var_names': [...],
        'missing_flag': None or a number,
        'discrete': [indices of discrete variables],
        'non_timeseries': False,                # True: samples without time
                                                # order (tau_max = 0)
        'mask_file': None or 'mask.csv',        # same format as the data
        'columns': None or [indices],           # used columns of the data
                                                # (None: all); var_names are
                                                # the names of these columns
      },
      'method': 'PCMCI+', 'method_params': {...},
      'test': 'ParCorr', 'test_params': {...},
      'special': {'context_vars': [...], 'node_classification': {...},
                  'context_test': 'RegressionCI'},
      'link_assumptions': [{'source': i, 'lag': tau, 'target': j,
                            'type': '-->' or 'absent'}, ...],
      'ensemble': None, or {'kind': 'bootstrap', 'boot_samples': 100,
                            'boot_blocklength': 1, 'seed': 0},
                  or {'kind': 'sliding_window', 'window_length': 500,
                      'window_step': 100},
    }
"""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

import ast
import copy
import functools
import importlib
import io
import threading

import numpy as np

from .registry import METHODS, TESTS, format_value

MISSING_FLAG_FOR_NAN = 999999.0


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

EXAMPLES = {
    'linear': (
        'Linear process with lagged and contemporaneous links',
        '''\
from tigramite.toymodels import structural_causal_processes as toys

def lin_f(x): return x
links = {0: [((0, -1), 0.7, lin_f), ((1, -1), -0.8, lin_f)],
         1: [((1, -1), 0.8, lin_f), ((3, -1), 0.8, lin_f)],
         2: [((2, -1), 0.5, lin_f), ((1, -2), 0.5, lin_f), ((3, 0), 0.6, lin_f)],
         3: [((3, -1), 0.4, lin_f)]}
data, _ = toys.structural_causal_process(links, T=1000, seed=7)
var_names = ['X0', 'X1', 'X2', 'X3']
'''),
    'random': (
        ('Random process: choose the number of variables, links, lags, '
         'dependencies and discrete variables'),
        None),
    'iid': (
        ('Linear data without time order (i.i.d. samples; tick "The '
         'samples have no time order")'),
        '''\
rng = np.random.default_rng(5)
T = 1000
X0 = rng.normal(size=T)
X1 = 0.8 * X0 + rng.normal(size=T)
X3 = rng.normal(size=T)
X2 = 0.6 * X1 - 0.6 * X3 + rng.normal(size=T)
data = np.column_stack([X0, X1, X2, X3])
var_names = ['X0', 'X1', 'X2', 'X3']
'''),
    'nonlinear': (
        'Nonlinear process with discrete-free, additive links',
        '''\
from tigramite.toymodels import structural_causal_processes as toys

def lin_f(x): return x
def nonlin_f(x): return x + 5. * x**2 * np.exp(-x**2 / 20.)
links = {0: [((0, -1), 0.6, lin_f)],
         1: [((1, -1), 0.5, lin_f), ((0, -1), 0.6, nonlin_f)],
         2: [((2, -1), 0.5, lin_f), ((1, -1), 0.4, nonlin_f)]}
data, _ = toys.structural_causal_process(links, T=500, seed=3)
var_names = ['X0', 'X1', 'X2']
'''),
    'context': (
        ('Persistent context C that switches the link X -> Y '
         '(for PAC-PCMCI+, SAC-PCMCI+; drop C for GLDF)'),
        '''\
rng = np.random.default_rng(0)
T = 2000
X, W, Y, C = (np.zeros(T) for _ in range(4))
for t in range(1, T):
    X[t] = 0.7 * X[t-1] + rng.normal()
    W[t] = 0.7 * W[t-1] + rng.normal()
    drive = X[t-1] + W[t-1]
    if C[t-1] == 0:
        C[t] = float(rng.random() < (0.15 if drive > 1.5 else 0.005))
    else:
        C[t] = float(rng.random() > (0.15 if drive < -1.5 else 0.005))
    Y[t] = 0.5 * Y[t-1] + (C[t-1] == 1) * 0.8 * X[t-1] + 0.5 * C[t-1] + rng.normal()
data = np.column_stack([X, W, Y, C])[100:]
var_names = ['X', 'W', 'Y', 'C']
'''),
    'datasets': (
        ('Five datasets; a space context S (constant within a dataset) '
         'drives X1 (for J-PCMCI+)'),
        '''\
rng = np.random.default_rng(1)
data = {}
for m in range(5):
    T = 300
    S = np.full(T, rng.normal())
    x = np.zeros((T, 3))
    for t in range(1, T):
        x[t, 0] = 0.6 * x[t-1, 0] + rng.normal()
        x[t, 1] = 0.5 * x[t-1, 1] + 0.6 * x[t-1, 0] + 0.8 * S[t] + rng.normal()
        x[t, 2] = 0.5 * x[t-1, 2] + 0.5 * x[t, 1] + rng.normal()
    data[m] = np.column_stack([x, S])
var_names = ['X0', 'X1', 'X2', 'S']
'''),
}


# Variables of the examples that are preselected as discrete.
EXAMPLE_DISCRETE = {'context': ['C']}

# Settings of the random example.
RANDOM_EXAMPLE = {'N': 5, 'L': 5, 'max_lag': 2, 'contemp_fraction': 0.3,
                  'dependencies': 'linear', 'T': 1000, 'n_discrete': 0,
                  'seed': 1}


def random_example_code(N=5, L=5, max_lag=2, contemp_fraction=0.3,
                        dependencies='linear', T=1000, n_discrete=0,
                        seed=1):
    """Code of the random example.

    A random stationary process from
    ``toys.generate_structural_causal_process`` with N variables and L
    cross-links with lags up to max_lag; contemp_fraction of the links are
    contemporaneous (all of them for max_lag = 0, which also has no
    autodependencies). dependencies is 'linear', 'nonlinear' or 'both'. The
    last n_discrete variables are made discrete (three classes split at the
    terciles).
    """
    funcs = {'linear': ['linear'], 'nonlinear': ['nonlinear'],
             'both': ['linear', 'nonlinear']}[dependencies]
    if max_lag == 0:
        contemp_fraction = 1.
    lines = [
        "from tigramite.toymodels import structural_causal_processes as toys",
        "",
        "links, noises = toys.generate_structural_causal_process(",
        "    N=%d, L=%d, dependency_funcs=%r, max_lag=%d," % (
            N, L, funcs, max_lag),
        "    contemp_fraction=%r, seed=%d, noise_seed=%d," % (
            float(contemp_fraction), seed, seed),
        "    ensure_stationarity=True)",
        "data, _ = toys.structural_causal_process(links, T=%d, noises=noises,"
        % T,
        "                                         seed=%d)" % seed,
        "# The true graph: toys.links_to_graph(links)"]
    if n_discrete:
        lines += [
            "# Discrete variables: three classes split at the terciles",
            "for k in %r:" % list(range(N - n_discrete, N)),
            ("    data[:, k] = np.digitize(data[:, k], "
             "np.quantile(data[:, k], [1/3, 2/3]))")]
    lines.append("var_names = %r" % ['X%d' % k for k in range(N)])
    return '\n'.join(lines) + '\n'


def example_code(name, params=None):
    """Code that generates an example; params are the settings of the
    random example (defaults: RANDOM_EXAMPLE)."""
    if name == 'random':
        return random_example_code(**{**RANDOM_EXAMPLE, **(params or {})})
    return EXAMPLES[name][1]


def example_discrete(name, params=None):
    """Names of the variables of an example that are discrete."""
    if name == 'random':
        p = {**RANDOM_EXAMPLE, **(params or {})}
        return ['X%d' % k for k in range(p['N'] - p['n_discrete'], p['N'])]
    return list(EXAMPLE_DISCRETE.get(name, []))


def example(name, params=None):
    """Data, variable names and true graph of an example (the code of
    example_code). The true graph is None except for the random example."""
    namespace = {'np': np}
    exec(example_code(name, params), namespace)  # noqa: S102 (fixed code)
    graph = None
    if name == 'random':
        from tigramite.toymodels import structural_causal_processes as toys
        p = {**RANDOM_EXAMPLE, **(params or {})}
        graph = toys.links_to_graph(namespace['links'], tau_max=p['max_lag'])
    return namespace['data'], list(namespace['var_names']), graph


def example_true_graph(name, params=None):
    """True graph of the random example (None for the other examples)."""
    return example(name, params)[2] if name == 'random' else None


def example_data(name, params=None):
    """Data and variable names of an example (the code of
    example_code)."""
    return example(name, params)[:2]


def read_array(content, file_name, delimiter=',', header=True):
    """Read uploaded data.

    Parameters
    ----------
    content : bytes
        File content.
    file_name : str
        Name; the ending decides the format (.csv/.txt, .npy, .npz).
    delimiter : str
        Delimiter of a text file (None for whitespace).
    header : bool
        Whether the first line of a text file holds the variable names.

    Returns
    -------
    data : array of shape (T, N), or dict of such arrays (.npz: one
        dataset per array)
    var_names : list of str or None
    fmt : str
    """
    lower = file_name.lower()
    if lower.endswith('.npy'):
        data = np.load(io.BytesIO(content), allow_pickle=False)
        return _check_shape(data), None, 'npy'
    if lower.endswith('.npz'):
        archive = np.load(io.BytesIO(content), allow_pickle=False)
        data = {k: _check_shape(archive[k]) for k in archive.files}
        if len({d.shape[1] for d in data.values()}) != 1:
            raise ValueError("All arrays in the .npz file need the same "
                             "number of variables (columns).")
        return {m: d for m, d in enumerate(data.values())}, None, 'npz'
    text = content.decode('utf-8-sig')
    lines = text.splitlines()
    names = None
    if header and lines:
        names = [n.strip().strip('"') for n in
                 (lines[0].split(delimiter) if delimiter else lines[0].split())]
    data = np.genfromtxt(io.StringIO(text), delimiter=delimiter,
                         skip_header=1 if header else 0)
    return _check_shape(np.atleast_2d(data)), names, 'csv'


def _check_shape(data):
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2:
        raise ValueError("Data must be a 2-D array (time steps, variables).")
    return data


def n_variables(data):
    """Number of variables of an array, or of a dict of arrays (datasets)."""
    first = next(iter(data.values())) if isinstance(data, dict) else data
    return first.shape[1]


# --------------------------------------------------------------------------
# Script generation
# --------------------------------------------------------------------------

def _kwargs(values):
    return ', '.join('%s=%s' % (k, format_value(v)) for k, v in values.items())


def _non_default(params, values, always=()):
    """Values that differ from the defaults (and those in `always`)."""
    out = {}
    for p in params:
        if p.name not in values:
            continue
        value = values[p.name]
        if p.name in always or p.required or value != p.default:
            out[p.name] = value
    return out


def data_lines(config):
    """Lines that load the data (used only in the downloaded script)."""
    d = config['data']
    if d['source'] == 'example':
        return (example_code(d['example'], d.get('example_params'))
                .rstrip('\n').splitlines()
                + _column_lines(d))
    name = d['file_name']
    fmt = d.get('format', 'csv')
    if fmt == 'npy':
        lines = ["data = np.load(%r)" % name]
    elif fmt == 'npz':
        lines = ["archive = np.load(%r)" % name,
                 ("data = {m: archive[key] for m, key in "
                  "enumerate(archive.files)}")]
    else:
        lines = ["data = np.genfromtxt(%r, delimiter=%r, skip_header=%d)"
                 % (name, d.get('delimiter', ','),
                    1 if d.get('header', True) else 0)]
    lines.append("var_names = %r" % list(d['var_names']))
    if (d.get('mask_file') or '').endswith('.npy'):
        lines.append("mask = np.load(%r) != 0" % d['mask_file'])
    elif d.get('mask_file'):
        lines.append("mask = np.genfromtxt(%r, delimiter=%r, skip_header=%d)"
                     " != 0" % (d['mask_file'], d.get('delimiter', ','),
                                1 if d.get('header', True) else 0))
    return lines + _column_lines(d)


def _column_lines(d):
    """Lines that keep only the chosen columns of the data."""
    columns = d.get('columns')
    if columns is None:
        return []
    lines = ["# Use only these variables (columns of the data)",
             "columns = %r" % [int(c) for c in columns]]
    if d.get('format') == 'npz' or (d['source'] == 'example'
                                    and d['example'] == 'datasets'):
        lines.append("data = {m: x[:, columns] for m, x in data.items()}")
    else:
        lines.append("data = data[:, columns]")
    if d.get('mask_file'):
        lines.append("mask = mask[:, columns]")
    lines.append("var_names = %r" % list(d['var_names']))
    return lines


def _link_assumption_lines(config, tau_min, tau_max, N):
    rows = config.get('link_assumptions') or []
    if not rows:
        return []
    pag = is_pag_method(config)
    if config['method'] == 'PCMCI-Omega':
        tau_min = max(tau_min, 1)      # only lagged links
    # Links to be tested. For methods with hidden variables (PAGs), '-?>'
    # would claim that X is an ancestor of Y; 'o?>' only says that the later
    # variable is not an ancestor of the earlier one.
    lagged = 'o?>' if pag else '-?>'
    lines = [
        "# Link assumptions: '%s' / 'o?o' = to be tested, '-->' = given"
        % lagged,
        "link_assumptions = {j: {(i, -tau): (%r if tau > 0 else 'o?o')"
        % lagged,
        "                        for i in range(%d) for tau in range(%d, %d)"
        % (N, tau_min, tau_max + 1),
        "                        if (i, -tau) != (j, 0)}",
        "                    for j in range(%d)}" % N,
    ]
    for row in rows:
        i, tau, j, kind = (int(row['source']), int(row['lag']),
                           int(row['target']), row['type'])
        if tau < tau_min or tau > tau_max or (tau == 0 and i == j):
            raise ValueError("Link assumption %s: lag outside tau_min..tau_max"
                             " or a self-link at lag 0." % str(row))
        if kind == 'absent':
            lines.append("link_assumptions[%d].pop((%d, %d), None)"
                         % (j, i, -tau))
            if tau == 0:
                lines.append("link_assumptions[%d].pop((%d, 0), None)"
                             % (i, j))
        elif kind == '-->':
            lines.append("link_assumptions[%d][(%d, %d)] = '-->'"
                         % (j, i, -tau))
            if tau == 0:
                lines.append("link_assumptions[%d][(%d, 0)] = '<--'"
                             % (i, j))
        elif kind == 'no -->':
            # i does not cause j; j may cause i (at lag 0) or the two may
            # share a hidden confounder (PAG methods).
            if pag:
                # '<?o': i is not an ancestor of j; '<?>' for lags > 0, where
                # j cannot be an ancestor of i anyway.
                lines.append("link_assumptions[%d][(%d, %d)] = %r"
                             % (j, i, -tau, '<?o' if tau == 0 else '<?>'))
                if tau == 0:
                    lines.append("link_assumptions[%d][(%d, 0)] = 'o?>'"
                                 % (i, j))
            elif tau == 0:
                lines.append("link_assumptions[%d][(%d, 0)] = '<?-'"
                             % (j, i))
                lines.append("link_assumptions[%d][(%d, 0)] = '-?>'"
                             % (i, j))
            else:
                lines.append("link_assumptions[%d].pop((%d, %d), None)"
                             % (j, i, -tau))
        elif kind == '<->':
            if not pag:
                raise ValueError("'<->' (only a hidden confounder) needs a "
                                 "method that allows hidden variables.")
            lines.append("link_assumptions[%d][(%d, %d)] = '<->'"
                         % (j, i, -tau))
            if tau == 0:
                lines.append("link_assumptions[%d][(%d, 0)] = '<->'"
                             % (i, j))
        else:
            raise ValueError("Unknown link assumption type %r." % kind)
    return lines


def make_script(config):
    """Python script of an analysis.

    Parameters
    ----------
    config : dict
        Configuration of the analysis (see the module docstring).

    Returns
    -------
    parts : dict
        'imports', 'data' (loading the data), 'analysis' and 'plots':
        lists of lines. The full script is their concatenation (see
        ``script_text``).
    """
    config = copy.deepcopy(config)
    method = METHODS[config['method']]
    d = config['data']
    data_is_dict = d.get('n_datasets', 1) > 1 or d.get('format') == 'npz' \
        or (d['source'] == 'example' and d['example'] == 'datasets')
    N = len(d['var_names'])
    special = config.get('special') or {}
    non_timeseries = bool(d.get('non_timeseries'))
    if non_timeseries and not method.non_timeseries:
        raise ValueError("%s needs time series." % method.name)

    imports = ["import numpy as np",
               "import matplotlib.pyplot as plt",
               "from tigramite import data_processing as pp",
               "from tigramite import plotting as tp"]
    test_spec = None
    if method.needs_test:
        test_spec = TESTS[config['test']]
        imports.append(test_spec.import_line)
    imports.append(method.import_line)
    context_test = None
    if 'context_vars' in method.extra:
        context_test = TESTS[special.get('context_test', 'RegressionCI')]
        if context_test.import_line not in imports:
            imports.append(context_test.import_line)

    analysis = ["# Data"]
    discrete = sorted(int(v) for v in d.get('discrete') or [])
    if 'context_vars' in method.extra:
        discrete = sorted(set(discrete) | {int(v) for v in
                                           special.get('context_vars', [])})
    if d.get('has_nan'):
        # NaN and, if given, the user's flag get one common flag
        flag = d.get('missing_flag')
        both = flag is not None and flag != MISSING_FLAG_FOR_NAN
        for array, prefix in ([("data[m]", "for m in data: ")]
                              if data_is_dict else [("data", "")]):
            missing = "np.isnan(%s)" % array
            if both:
                missing += " | (%s == %r)" % (array, flag)
            analysis.append("%s%s = np.where(%s, %r, %s)" % (
                prefix, array, missing, MISSING_FLAG_FOR_NAN, array))
    # Mixed-data tests need data_type, also if no variable is discrete.
    needs_type = bool(discrete) or any(
        spec is not None and spec.data == 'mixed'
        for spec in (test_spec, context_test))
    if needs_type:
        if data_is_dict:
            analysis += ["data_type = {}",
                         "for m in data:",
                         ("    data_type[m] = np.zeros(data[m].shape, "
                          "dtype=int)")]
            if discrete:
                analysis.append("    data_type[m][:, %r] = 1" % discrete)
        else:
            analysis.append("data_type = np.zeros(data.shape, dtype=int)%s"
                            % ('' if discrete else
                               '  # all variables continuous'))
            if discrete:
                analysis.append("data_type[:, %r] = 1  # discrete variables"
                                % discrete)
    df_kwargs = ["data", "var_names=var_names"]
    if d.get('mask_file'):
        df_kwargs.append("mask=mask")
    missing = d.get('missing_flag')
    if d.get('has_nan'):
        missing = MISSING_FLAG_FOR_NAN
    if missing is not None:
        df_kwargs.append("missing_flag=%r" % missing)
    if needs_type:
        df_kwargs.append("data_type=data_type")
    if data_is_dict:
        df_kwargs.append("analysis_mode='multiple'")
    if method.name != 'GLDF':
        analysis.append("dataframe = pp.DataFrame(%s)" % ', '.join(df_kwargs))

    params = method.params()
    values = dict(config.get('method_params') or {})
    run_values = _non_default(params, values, always=('tau_max',))
    tau_min = values.get('tau_min', next(
        (p.default for p in params if p.name == 'tau_min'), 0))
    tau_max = values.get('tau_max', next(
        (p.default for p in params if p.name == 'tau_max'), 1))
    if non_timeseries:
        run_values.pop('tau_min', None)
        run_values.pop('tau_max', None)
        tau_min = tau_max = 0

    analysis.append("")
    la_lines = []
    if method.link_assumptions:
        la_lines = _link_assumption_lines(config, tau_min, tau_max, N)
    analysis += la_lines
    if la_lines:
        run_values['link_assumptions'] = _Raw('link_assumptions')

    if test_spec is not None:
        test_values = _non_default(test_spec.params(),
                                   config.get('test_params') or {})
        analysis.append("cond_ind_test = %s(%s)"
                        % (test_spec.cls, _kwargs(test_values)))

    # The model and the run
    if method.name == 'GLDF':
        gldf_data = "pp.DataFrame(%s)" % ', '.join(df_kwargs)
        analysis.append("dataframe = %s" % gldf_data)
        analysis.append("results = run_gldf(dataframe, %s)"
                        % _kwargs(run_values))
        call_ok = True
    else:
        init = ["dataframe=dataframe"]
        if method.needs_test:
            init.append("cond_ind_test=cond_ind_test")
        if 'node_classification' in method.extra:
            classes = {int(k): v for k, v in
                       special['node_classification'].items()}
            init.append("node_classification=%r" % classes)
        if 'context_vars' in method.extra:
            init.append("context_vars=%r"
                        % [int(v) for v in special['context_vars']])
            ct_values = _non_default(
                context_test.params(), special.get('context_test_params')
                or {})
            init.append("context_cond_ind_test=%s(%s)"
                        % (context_test.cls, _kwargs(ct_values)))
        if method.name == 'Regime-PCMCI':
            init.append("seed=%r" % int(special.get('seed', 0)))
        if 'mask_type' in method.extra and d.get('mask_file'):
            # a method without a test takes the mask type itself
            init.append("mask_type=%r" % special.get('mask_type', 'y'))
        analysis.append("model = %s(%s)" % (method.cls, ', '.join(init)))
        call_ok = False

    ensemble = config.get('ensemble')
    method_args = '{%s}' % ', '.join(
        '%r: %s' % (k, format_value(v)) for k, v in run_values.items())
    if not call_ok and non_timeseries:
        if ensemble and ensemble['kind'] != 'bootstrap':
            raise ValueError("Sliding windows need time series.")
        if ensemble:
            analysis.append(
                "results = model.run_bootstrap_of("
                "method='run_non_timeseries_version_of', "
                "method_args={'method': %r, 'method_args': %s}, "
                "boot_samples=%d, boot_blocklength=1, seed=%r)"
                % (method.run, method_args,
                   int(ensemble.get('boot_samples', 100)),
                   int(ensemble.get('seed', 0))))
        else:
            analysis.append("results = model.run_non_timeseries_version_of("
                            "%r, %s)" % (method.run, method_args))
    elif not call_ok:
        if ensemble and method.ensembles:
            if ensemble['kind'] == 'bootstrap':
                analysis.append(
                    "results = model.run_bootstrap_of(method=%r, "
                    "method_args=%s, boot_samples=%d, boot_blocklength=%d, "
                    "seed=%r)" % (method.run, method_args,
                                  int(ensemble.get('boot_samples', 100)),
                                  int(ensemble.get('boot_blocklength', 1)),
                                  int(ensemble.get('seed', 0))))
            else:
                analysis.append(
                    "results = model.run_sliding_window_of(method=%r, "
                    "method_args=%s, window_length=%d, window_step=%d)"
                    % (method.run, method_args,
                       int(ensemble['window_length']),
                       int(ensemble['window_step'])))
        else:
            analysis.append("results = model.%s(%s)"
                            % (method.run, _kwargs(run_values)))

    plots = _plot_lines(config)
    return {'imports': imports, 'data': data_lines(config),
            'analysis': analysis, 'plots': plots}


class _Raw(str):
    """A value that is written as code, not as a literal."""

    def __repr__(self):
        return str(self)


def script_text(parts):
    """The full script as text."""
    header = [('"""Causal discovery with tigramite (script from the '
               'tigramite GUI)."""'), '']
    return '\n'.join(header + parts['imports'] + ['', '# Load the data']
                     + parts['data'] + [''] + parts['analysis']
                     + parts['plots']) + '\n'


def _plot_lines(config):
    """Lines of the script that plot the results."""
    method = METHODS[config['method']]
    ensemble = config.get('ensemble')
    lines = ["", "# Plots"]
    if ensemble and method.ensembles:
        summary = "results['summary_results']"
        lines += ["tp.plot_graph(graph=%s['most_frequent_links'], "
                  "val_matrix=%s['val_matrix_mean'], link_width=%s["
                  "'link_frequency'], var_names=var_names)"
                  % (summary, summary, summary),
                  "plt.show()"]
    elif method.name in ('PAC-PCMCI+', 'SAC-PCMCI+'):
        lines += ["for c, graph in results['graphs'].items():",
                  ("    tp.plot_graph(graph=graph, val_matrix=results["
                   "'val_matrices'][c], var_names=var_names)"),
                  "    plt.title('Context %s' % (c,))",
                  "    plt.show()"]
    elif method.name == 'Regime-PCMCI':
        lines += ["for k, res in results['causal_results'].items():",
                  ("    tp.plot_graph(graph=res['graph'], val_matrix=res["
                   "'val_matrix'], var_names=var_names)"),
                  "    plt.title('Regime %d' % k)",
                  "    plt.show()"]
    elif method.name == 'GLDF':
        lines += ["from tigramite.gldf import plot_labeled_union_graph",
                  "plot_labeled_union_graph(results)",
                  "plt.show()"]
    else:
        lines += [("tp.plot_graph(graph=results['graph'], "
                   "val_matrix=results['val_matrix'], var_names=var_names)"),
                  "plt.show()"]
        if not config['data'].get('non_timeseries'):
            lines += [("tp.plot_time_series_graph(graph=results['graph'], "
                       "val_matrix=results['val_matrix'], "
                       "var_names=var_names)"),
                      "plt.show()"]
    return lines


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------

def run(config, data, mask=None):
    """Run an analysis.

    Parameters
    ----------
    config : dict
        Configuration (see module docstring).
    data : array or dict of arrays
        The data, as loaded by the 'data' lines of the script.
    mask : array, optional
        Mask of the same shape as data.

    Returns
    -------
    output : dict
        'results' (the results of the method), 'graphs' (list of dicts with
        'title', 'graph', 'val_matrix', 'p_matrix' and optionally
        'link_width' and 'note'), 'dataframe', 'script' (full text), and
        'model' (the method object; None for GLDF).
    """
    config = complete_config(config, data)
    parts = make_script(config)
    namespace = {'data': copy.deepcopy(data),
                 'var_names': list(config['data']['var_names'])}
    if mask is not None:
        namespace['mask'] = mask
    code = '\n'.join(parts['imports'] + parts['analysis'])
    exec(compile(code, '<tigramite-gui>', 'exec'), namespace)  # noqa: S102
    results = namespace['results']
    if results is None and config['method'] == 'Regime-PCMCI':
        raise ValueError(
            'no annealing finished without error. Usually a regime got 5 or '
            'fewer samples, e.g. because the data have fewer regimes than '
            'the number of regimes, or are too short. Try fewer regimes, '
            'more annealings (max_anneal), a larger max_transitions or a '
            'smaller switch_thres.')
    output = {'results': results,
              'graphs': extract_graphs(config, results),
              'dataframe': namespace.get('dataframe'),
              'script': script_text(parts),
              'model': namespace.get('model')}
    return output


def complete_config(config, data):
    """Copy of config with the entries of config['data'] that depend on the
    data: the number of datasets and whether there are NaN."""
    config = copy.deepcopy(config)
    if isinstance(data, dict):
        config['data']['n_datasets'] = len(data)
    config['data']['has_nan'] = bool(np.any(
        [np.isnan(v).any() for v in (data.values() if isinstance(data, dict)
                                     else [data])]))
    return config


def run_detached(config, data, mask=None):
    """``run`` for a separate process: the output without the method object
    (and without the results if they cannot be pickled)."""
    import pickle
    output = run(config, data, mask=mask)
    output.pop('model', None)
    try:
        pickle.dumps(output['results'])
    except Exception:  # noqa: BLE001
        output['results'] = None
    return output


def extract_graphs(config, results):
    """The graphs to show for the results of a method.

    Parameters
    ----------
    config : dict
        Configuration of the run.
    results : dict
        Results of the method.

    Returns
    -------
    graphs : list of dict
        'title', 'graph', 'val_matrix', 'p_matrix', 'pag' (True for the
        PAGs of the methods for hidden confounders) and optionally
        'link_width' and 'note'.
    """
    graphs = _extract_graphs(config, results)
    pag = is_pag_method(config)
    for g in graphs:
        g['pag'] = pag
    return graphs


def is_pag_method(config):
    """Whether the method of a configuration returns PAGs (hidden
    confounders allowed): LPCMCI, SVAR-FCI, SVAR-RFCI, GLDF with LPCMCI."""
    name = config['method']
    if name == 'GLDF':
        return (config.get('method_params') or {}).get('method') == 'lpcmci'
    return name in ('LPCMCI', 'SVAR-FCI', 'SVAR-RFCI')


def _extract_graphs(config, results):
    method = METHODS[config['method']]
    ensemble = config.get('ensemble')
    if ensemble and method.ensembles:
        summary = results['summary_results']
        return [{'title': 'Most frequent links (%s, link width = frequency)'
                          % ensemble['kind'].replace('_', ' '),
                 'graph': summary['most_frequent_links'],
                 'val_matrix': summary['val_matrix_mean'],
                 'p_matrix': None,
                 'link_width': summary['link_frequency']}]
    if method.name in ('PAC-PCMCI+', 'SAC-PCMCI+'):
        return [{'title': '%s, context %s' % (method.name, c),
                 'graph': g, 'val_matrix': results['val_matrices'][c],
                 'p_matrix': results['p_matrices'][c]}
                for c, g in results['graphs'].items()]
    if method.name == 'Regime-PCMCI':
        return [{'title': 'Regime %d' % k, 'graph': r['graph'],
                 'val_matrix': r['val_matrix'], 'p_matrix': r['p_matrix']}
                for k, r in sorted(results['causal_results'].items())]
    if method.name == 'PCMCI-Omega':
        note = 'Periodicity of every variable: %s' % list(
            np.asarray(results['omega']).tolist())
        return [{'title': 'PCMCI-Omega, union over the phases',
                 'graph': results['graph'],
                 'val_matrix': results['val_matrix'],
                 'p_matrix': results['p_matrix'], 'note': note}]
    if method.name == 'GLDF':
        graphs = [{'title': 'GLDF union graph (changing links: %s)'
                            % (results.get('changing_links') or 'none'),
                   'graph': results['graph'], 'val_matrix': None,
                   'p_matrix': None}]
        for k, g in enumerate(results.get('state_graphs') or []):
            graphs.append({'title': 'GLDF state %d' % k, 'graph': g,
                           'val_matrix': None, 'p_matrix': None})
        return graphs
    return [{'title': method.name, 'graph': results['graph'],
             'val_matrix': results.get('val_matrix'),
             'p_matrix': results.get('p_matrix')}]


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------

def non_integer_variables(data, missing_flag=None):
    """Indices of the variables with values that are not integers (NaN and
    the missing value flag are ignored). data is an array of shape (T, N) or
    a dictionary of such arrays."""
    arrays = list(data.values()) if isinstance(data, dict) else [data]
    N = arrays[0].shape[1]
    found = []
    for i in range(N):
        values = np.concatenate([np.ravel(a[:, i]) for a in arrays]).astype(
            float)
        values = values[np.isfinite(values)]
        if missing_flag is not None:
            values = values[values != missing_flag]
        if np.any(values != np.round(values)):
            found.append(i)
    return found


TEST_VALUE = {
    'ParCorr': 'the partial correlation',
    'RobustParCorr': 'the partial correlation of the normal scores',
    'ParCorrWLS': 'the partial correlation of the weighted regression '
                  'residuals',
    'ParCorrMult': 'the largest absolute partial correlation between the '
                   'components',
    'GPDC': 'the distance correlation of the Gaussian process residuals',
    'GPDCtorch': 'the distance correlation of the Gaussian process residuals',
    'CMIknn': 'the conditional mutual information',
    'Gsquared': 'the G-squared statistic',
    'CMIsymb': 'the conditional mutual information',
    'RegressionCI': 'the likelihood ratio statistic (the decrease of the '
                    'deviance when X is added to the regression)',
    'CMIknnMixed': 'the conditional mutual information',
}


def value_caption(config):
    """The explanation of the columns of the link table for the method,
    test and ensemble of config (None if there is no value column)."""
    method = config['method']
    ensemble = config.get('ensemble')
    if ensemble and not METHODS[method].ensembles:
        ensemble = None
    if method == 'GLDF':
        return None
    if method == 'TS-BOSS':
        text = ('value: the partial correlation of the link given the other '
                'parents of its child in the estimated graph. TS-BOSS is '
                'score-based and runs no tests, so there are no p-values.')
    else:
        meaning = TEST_VALUE.get(config.get('test'), 'the test statistic')
        if method in ('PCMCI', 'Regime-PCMCI'):
            text = 'value: the statistic of the MCI test of the link (%s).' \
                % meaning
        elif method == 'PCMCI-Omega':
            text = ('value: the statistic of the MCI test of the link (%s) '
                    'in the phase with the smallest p-value.' % meaning)
        else:
            text = ('value: the statistic of the conditional independence '
                    'test that decided the link (%s). If several tests were '
                    'run for a pair, it is the one with the largest p-value.'
                    % meaning)
        if not ensemble:
            text += ' The p-value belongs to the same test.'
        if method in ('PAC-PCMCI+', 'SAC-PCMCI+'):
            text += (' Links with a context variable are tested with the '
                     'context test.')
    if ensemble:
        text += (' With %s, value is the mean over all runs and frequency '
                 'the share of runs that found the link.'
                 % ('bootstrap' if ensemble['kind'] == 'bootstrap'
                    else 'sliding windows'))
    return text


def link_table(graph, var_names, val_matrix=None, p_matrix=None,
               link_width=None):
    """The links of a graph as a list of rows (dicts), strongest first.

    Parameters
    ----------
    graph : array of shape (N, N, tau_max + 1)
        Graph.
    var_names : list of str
        Variable names.
    val_matrix, p_matrix, link_width : arrays, optional
        Test statistics, p-values and link frequencies, added as columns.

    Returns
    -------
    rows : list of dict
        'source', 'lag', 'link', 'target' and the optional columns.
    """
    rows = []
    N, _, taus = graph.shape
    for j in range(N):
        for i in range(N):
            for tau in range(taus):
                link = graph[i, j, tau]
                if link == '' or (tau == 0 and i > j):
                    continue
                row = {'source': var_names[i], 'lag': -tau,
                       'link': link, 'target': var_names[j]}
                if val_matrix is not None:
                    row['value'] = float(val_matrix[i, j, tau])
                if p_matrix is not None:
                    row['p-value'] = float(p_matrix[i, j, tau])
                if link_width is not None:
                    row['frequency'] = float(link_width[i, j, tau])
                rows.append(row)
    if val_matrix is not None:
        rows.sort(key=lambda r: -abs(r['value']))
    return rows


def results_npz(graphs):
    """The graphs and matrices as an .npz file (bytes)."""
    arrays = {}
    for k, g in enumerate(graphs):
        for key in ('graph', 'val_matrix', 'p_matrix', 'link_width'):
            if g.get(key) is not None:
                arrays['%s_%d' % (key, k)] = np.asarray(g[key])
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


# --------------------------------------------------------------------------
# Suggestions for tau_max and the test
# --------------------------------------------------------------------------

def suggest(dataframe, tau_max_probe=10):
    """Suggested tau_max and conditional independence test.

    Uses tigramite.autoconfig (probe_tau_max with ParCorr, then
    choose_ci_test). choose_ci_test is for continuous data: if data_type
    marks discrete variables, the tests for discrete or mixed data are
    suggested without screening the data.

    Parameters
    ----------
    dataframe : tigramite DataFrame
        The data.
    tau_max_probe : int
        Largest lag to probe.

    Returns
    -------
    suggestion : dict
        'tau_max', 'test' (name), 'alternatives' (names of other tests),
        'notes' (list of str) and 'lag_profile'.
    """
    from tigramite.autoconfig import choose_ci_test, probe_tau_max
    from tigramite.independence_tests.parcorr import ParCorr
    notes = []
    constant = _constant_variables(dataframe)
    if constant:
        # A variable that is constant within each dataset (a context) is
        # dependent at every lag, so it would set tau_max to the probe
        # horizon. It is left out of the probe.
        names = [str(dataframe.var_names[k]) for k in constant]
        notes.append('%s %s constant within each dataset (a context) and '
                     'left out of the suggestion.'
                     % (', '.join(names), 'is' if len(names) == 1 else 'are'))
        dataframe = _without_variables(dataframe, constant)
    tau_max, diagnostics = probe_tau_max(dataframe, ParCorr(),
                                         tau_max_probe=tau_max_probe)
    alternatives = []
    discrete = [] if dataframe.data_type is None else [
        k for k in range(dataframe.N)
        if any(np.any(x[:, k]) for x in dataframe.data_type.values())]
    if len(discrete) == dataframe.N:
        test, alternatives = 'Gsquared', ['CMIsymb']
        notes.append('All variables are discrete. Gsquared is fast; CMIsymb '
                     'uses a permutation test, which is slower but does not '
                     'rely on the asymptotic distribution.')
    elif discrete:
        test, alternatives = 'RegressionCI', ['CMIknnMixed']
        notes.append('Discrete and continuous variables: RegressionCI is '
                     'fast and assumes linear dependencies. CMIknnMixed also '
                     'detects general nonlinear dependencies, but it is slow '
                     'and needs more samples. The data were not checked for '
                     'nonlinear dependencies.')
    else:
        ci_test, test_diagnostics = choose_ci_test(
            dataframe, diagnostics['parents'], tau_max)
        test = type(ci_test).__name__
        notes += list(test_diagnostics.get('notes', []))
    return {'tau_max': int(tau_max),
            'test': test,
            'alternatives': alternatives,
            'notes': notes,
            'lag_profile': diagnostics.get('lag_profile', {})}


def _constant_variables(dataframe):
    """Variables that are constant within each dataset (ignoring missing
    values)."""
    constant = []
    for k in range(dataframe.N):
        same = True
        for x in dataframe.values.values():
            column = x[:, k]
            # missing values: NaN (the DataFrame stores the missing flag
            # as NaN) or the flag itself
            column = column[np.isfinite(column)]
            if dataframe.missing_flag is not None:
                column = column[column != dataframe.missing_flag]
            if len(column) and np.ptp(column) > 0:
                same = False
                break
        if same:
            constant.append(k)
    return constant


def _without_variables(dataframe, drop):
    """A copy of a DataFrame without the variables in drop."""
    from tigramite import data_processing as pp
    keep = [k for k in range(dataframe.N) if k not in drop]
    if len(keep) < 2:
        raise ValueError('fewer than two variables vary within a dataset.')
    def columns(values):
        return None if values is None else {
            m: x[:, keep] for m, x in values.items()}
    return pp.DataFrame(columns(dataframe.values),
                        var_names=[dataframe.var_names[k] for k in keep],
                        mask=columns(dataframe.mask),
                        data_type=columns(dataframe.data_type),
                        missing_flag=dataframe.missing_flag,
                        analysis_mode='multiple')


# --------------------------------------------------------------------------
# Causal effects
# --------------------------------------------------------------------------

UNORIENTED = ('o-o', 'x-x', 'o->', '<-o', 'x->', '<-x', 'o-x', 'x-o')


ORIENTED = ('-->', '<--', '<->', '+->', '<-+')


def graph_problems(graph, var_names):
    """Links that are not oriented (causal effects need '-->', '<->', or
    '+->' for both).

    Parameters
    ----------
    graph : array of shape (N, N, tau_max + 1)
        Graph.
    var_names : list of str
        Variable names.

    Returns
    -------
    problems : list of str
        One description per link that is not oriented.
    """
    problems = []
    for row in link_table(graph, var_names):
        if row['link'] not in ORIENTED:
            problems.append('%s(t%+d) %s %s(t)' % (
                row['source'], row['lag'], row['link'], row['target'])
                if row['lag'] else '%s %s %s (lag 0)' % (
                    row['source'], row['link'], row['target']))
    return problems


def graph_from_rows(rows, var_names, tau_max):
    """Graph array from link rows.

    Parameters
    ----------
    rows : list of dict
        Rows with 'source', 'lag' (0 or negative), 'link' and 'target', as
        from ``link_table``. Rows with an empty link are skipped.
    var_names : list of str
        Variable names.
    tau_max : int
        Largest lag of the graph.

    Returns
    -------
    graph : array of shape (N, N, tau_max + 1)
    """
    N = len(var_names)
    index = {name: k for k, name in enumerate(var_names)}
    graph = np.full((N, N, tau_max + 1), '', dtype='<U3')
    flip = {'-->': '<--', '<--': '-->', '<->': '<->', 'o-o': 'o-o',
            'x-x': 'x-x', 'o->': '<-o', '<-o': 'o->', '+->': '<-+',
            '<-+': '+->'}
    for row in rows:
        link = (row.get('link') or '').strip()
        if not link:
            continue
        i, j, tau = index[row['source']], index[row['target']], \
            abs(int(row['lag']))
        if link not in flip:
            raise ValueError("Unknown link %r." % link)
        if tau > tau_max:
            raise ValueError("Lag %d is larger than tau_max = %d."
                             % (tau, tau_max))
        if tau > 0 and link not in ('-->', '<->', 'o->', 'x->', '+->'):
            raise ValueError("Lagged links point forward in time: use '-->' "
                             "(got %r)." % link)
        graph[i, j, tau] = link
        if tau == 0:
            graph[j, i, 0] = flip[link]
    return graph


def _effect_graph_type(graph, semantics):
    """Graph type of CausalEffects for a graph drawn in the GUI."""
    if semantics == 'ancestral':
        return 'stationary_mag'
    if np.any(np.isin(graph, ['<->', '+->', '<-+'])):
        return 'stationary_admg'
    return 'stationary_dag'


def default_effect_nodes(graph, lag=1):
    """A cause and an effect variable with a causal path between them.

    Searches the effect from the last variable backwards and the cause from
    the first variable forwards, and returns the first pair (cause at time
    t - lag, effect at time t) that a directed path connects in the time
    series graph (only '-->' links count). Pairs of different variables come
    first.

    Parameters
    ----------
    graph : array of shape (N, N, tau_max + 1)
        Graph.
    lag : int
        Lag of the cause (at most tau_max).

    Returns
    -------
    (x, y) : tuple of int, or None if no pair is connected.
    """
    graph = np.asarray(graph)
    N, _, taus = graph.shape
    lag = min(int(lag), taus - 1)

    def reaches(x, y):
        # nodes (variable, time) with time in [-(taus - 1), 0]
        todo, seen = [(x, -lag)], {(x, -lag)}
        while todo:
            i, t = todo.pop()
            if (i, t) == (y, 0) and (i, t) != (x, -lag):
                return True
            for j in range(N):
                for tau in range(taus):
                    node = (j, t + tau)
                    if (t + tau <= 0 and graph[i, j, tau] == '-->'
                            and node not in seen):
                        seen.add(node)
                        todo.append(node)
        return False

    pairs = [(x, y) for y in range(N - 1, -1, -1) for x in range(N)]
    pairs = [p for p in pairs if p[0] != p[1]] + [p for p in pairs
                                                  if p[0] == p[1]]
    for x, y in pairs:
        if reaches(x, y):
            return x, y
    return None


def optimal_adjustment_set(graph, X, Y, semantics='causal'):
    """Optimal adjustment set of a graph (needs no data).

    Parameters
    ----------
    graph : array
        Oriented time series graph.
    X, Y : list of (index, -lag)
        Cause and effect nodes.
    semantics : {'causal', 'ancestral'}
        As in `effect_script`.

    Returns
    -------
    nodes : list of (index, -lag), or None
        None if the effect is not identifiable by adjustment, or if the
        graph or the nodes are not valid for CausalEffects.
    """
    import warnings
    from tigramite.causal_effects import CausalEffects
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            effects = CausalEffects(np.asarray(graph),
                                    graph_type=_effect_graph_type(graph,
                                                                  semantics),
                                    X=list(X), Y=list(Y))
            opt = effects.get_optimal_set()
    except Exception:  # noqa: BLE001 (an invalid graph or choice of nodes)
        return None
    if opt is False:
        return None
    return [(int(i), int(lag)) for i, lag in opt]


def effect_script(graph, var_names, X, Y, estimator='linear',
                  method='adjustment', values=(0.0, 1.0), mediation=None,
                  semantics='causal', bootstrap=None, curve=None):
    """Lines that estimate a causal effect (needs `dataframe`).

    Parameters
    ----------
    graph : array
        Oriented time series graph.
    var_names : list of str
        Variable names.
    X, Y : list of (index, -lag)
        Cause and effect nodes.
    estimator : str
        Model of the adjustment estimator: 'linear' (LinearRegression),
        'knn' (KNeighborsRegressor), or a scikit-learn regressor or
        classifier as code, e.g. 'RandomForestRegressor(n_estimators=200)'
        (see ``sklearn_model``). With a classifier the effect is the change
        of the probabilities P(Y = class), one per class (`classes`).
    method : {'adjustment', 'wright', 'mediation'}
        Adjustment (CausalEffects.fit_total_effect), Wright's path method
        (linear; with `mediation` the effect through or without mediators),
        or the natural direct effect (CausalMediation, nonparametric).
    values : (float, float)
        Intervention from values[0] to values[1] (for every node of X).
    mediation : None, 'direct' or list of (index, -lag)
        Only for method 'wright'.
    semantics : {'causal', 'ancestral'}
        What a link means. 'causal': a direct causal link (a DAG, or an ADMG
        with '<->'). 'ancestral': X --> Y means that X is an ancestor of Y,
        as in the PAGs of LPCMCI and FCI after orienting the circle marks (a
        MAG, graph type 'stationary_mag'); only adjustment applies, and
        CausalEffects checks the amenability.
    bootstrap : dict, optional (default: None)
        Bootstrap confidence interval of the effect, for adjustment and
        Wright's method: {'boot_samples': int, 'boot_blocklength': int,
        'conf_lev': float}. The interval is the percentile interval of the
        bootstrapped effects (CausalEffects.fit_bootstrap_of) and is stored
        as `interval`, shape (2, ...) for the lower and upper bound.
    curve : (float, float) or (float, float, int), optional (default: None)
        For adjustment and Wright's method: a plot (`fig`) of the estimated
        E[Y | do(X = x)] for curve[2] (default 50) values x from curve[0]
        to curve[1], with the values
        X from and X to marked (and the bootstrap confidence band if
        `bootstrap` is given).
    """
    if semantics == 'ancestral' and method != 'adjustment':
        raise ValueError("In a MAG (links mean ancestral relations) only "
                         "adjustment applies.")
    if bootstrap and method == 'mediation':
        raise ValueError("The bootstrap is available for adjustment and "
                         "Wright's method.")
    graph_type = _effect_graph_type(graph, semantics)
    graph_list = np.asarray(graph).tolist()
    lines = ["graph = np.array(%r, dtype='<U3')" % graph_list]
    x0 = "np.full((1, %d), %r)" % (len(X), float(values[0]))
    x1 = "np.full((1, %d), %r)" % (len(X), float(values[1]))
    if method == 'mediation':
        lines += [
            "from tigramite.causal_mediation import CausalMediation",
            "effects = CausalMediation(graph, graph_type=%r, X=%r, Y=%r)"
            % (graph_type, list(X), list(Y)),
            ("effects.fit_natural_direct_effect(\n"
             "    dataframe, use_mediation_impl_for_total_effect_fallback="
             "True)"),
            "effect = effects.predict_natural_direct_effect(%r, %r)"
            % (float(values[0]), float(values[1])),
            "print('Natural direct effect:', effect)"]
        return lines
    lines += [
        "from tigramite.causal_effects import CausalEffects",
        "effects = CausalEffects(graph, graph_type=%r, X=%r, Y=%r)"
        % (graph_type, list(X), list(Y)),
        "optimal_set = effects.get_optimal_set()",
        "print('Optimal adjustment set:', optimal_set)"]
    probabilities = False
    if method == 'wright':
        name = 'wright_effect'
        fit_args = "dataframe=dataframe, mediation=%r" % (mediation,)
    else:
        import_line, model, kind = sklearn_model(
            {'linear': 'LinearRegression()',
             'knn': 'KNeighborsRegressor(n_neighbors=10)'}.get(estimator,
                                                               estimator))
        lines.append(import_line)
        if kind == 'classifier':
            probabilities = True
            lines += PROBABILITIES_CLASS
            model = "Probabilities(%s)" % model
        name = 'total_effect'
        fit_args = ("dataframe=dataframe, estimator=%s, "
                    "adjustment_set='optimal'" % model)
    if not bootstrap:
        lines += [
            "effects.fit_%s(%s)" % (name, fit_args),
            "effect = (effects.predict_%s(%s)" % (name, x1),
            "          - effects.predict_%s(%s))" % (name, x0)]
    else:
        conf_lev = float(bootstrap.get('conf_lev', 0.9))
        lower = 100. * (1. - conf_lev) / 2.
        lines += [
            "# Fits the model on the data and on bootstrap samples",
            "effects.fit_bootstrap_of(",
            "    'fit_%s', dict(%s)," % (name, fit_args),
            "    boot_samples=%d, boot_blocklength=%d, "
            "seed=42)" % (int(bootstrap.get('boot_samples', 100)),
                          int(bootstrap.get('boot_blocklength', 1))),
            "intervention_data = np.vstack([%s, %s])" % (x0, x1),
            "pred = effects.predict_%s(intervention_data)" % name,
            "effect = pred[1] - pred[0]",
            "boot, _ = effects.predict_bootstrap_of(",
            "    'predict_%s', {'intervention_data': intervention_data},"
            % name,
            "    return_individual_bootstrap_results=True)",
            "# Percentile interval of the bootstrapped effects",
            "interval = np.percentile(boot[:, 1] - boot[:, 0], [%g, %g], "
            "axis=0)" % (round(lower, 6), round(100. - lower, 6)),
            "print('%g%% confidence interval:', interval)"
            % (100. * conf_lev)]
    if probabilities:
        lines += [
            "# The classes of Y (none if there is no causal path from X to Y)",
            "classes = (effects.model.fit_results['model'].classes_",
            ("           if getattr(effects, 'model', None) is not None "
             "else None)"),
            "print('Classes of Y:', classes)"]
    lines.append("print('Effect of changing X from %s to %s:', effect)"
                 % (values[0], values[1]))
    if curve is not None:
        n_grid = int(curve[2]) if len(curve) > 2 else 50
        def label(node):
            i, lag = node
            return (var_names[i] if lag == 0
                    else '%s(t%+d)' % (var_names[i], lag))
        lines += [
            "",
            "# E[Y | do(X = x)] on a grid of values x",
            "import matplotlib.pyplot as plt",
            "x_grid = np.linspace(%r, %r, %d)" % (float(curve[0]),
                                                  float(curve[1]), n_grid),
            "grid_data = np.tile(x_grid[:, None], (1, %d))" % len(X),
            "y_grid = np.reshape(effects.predict_%s(grid_data), (%d, -1))"
            % (name, n_grid),
            "y_marks = np.reshape(effects.predict_%s(np.vstack([%s, %s])), "
            "(2, -1))" % (name, x0, x1),
            "fig, ax = plt.subplots(figsize=(5, 3.5))"]
        if probabilities:
            lines += [
                "for k in range(y_grid.shape[1]):",
                ("    ax.plot(x_grid, y_grid[:, k], label=None if classes is "
                 "None else 'class %s' % classes[k])")]
        else:
            lines.append("ax.plot(x_grid, y_grid)")
        if bootstrap:
            lines += [
                "y_band = np.reshape(effects.predict_bootstrap_of(",
                "    'predict_%s', {'intervention_data': grid_data}," % name,
                "    conf_lev=%r), (2, %d, -1))" % (conf_lev, n_grid),
                "for k in range(y_band.shape[2]):",
                ("    ax.fill_between(x_grid, y_band[0, :, k], "
                 "y_band[1, :, k], alpha=0.3,"),
                ("                    label='%g%% confidence interval' "
                 "if k == 0 else None)" % (100. * conf_lev))]
        if bootstrap or probabilities:
            lines.append("ax.legend()")
        lines += [
            "ax.plot([%r, %r], y_marks, 'o', color='black')"
            % (float(values[0]), float(values[1])),
            "ax.set_xlabel('x')",
            "ax.set_ylabel(%r)" % (('P(%s = class | do(%s = x))'
                                    if probabilities else
                                    'E[%s | do(%s = x)]')
                                   % (label(Y[0]), label(X[0]))),
            "plt.show()"]
    return lines


PROBABILITIES_CLASS = [
    "from sklearn.base import BaseEstimator",
    "",
    "",
    "class Probabilities(BaseEstimator):",
    "    \"\"\"A classifier whose predict gives the class probabilities, so",
    "    that the effect is the change of P(Y = class).\"\"\"",
    "    def __init__(self, classifier=None):",
    "        self.classifier = classifier",
    "",
    "    def fit(self, X, y):",
    "        self.classifier.fit(X, y)",
    "        self.classes_ = self.classifier.classes_",
    "        return self",
    "",
    "    def predict(self, X):",
    "        return self.classifier.predict_proba(X)",
    "",
    ""]

# Models offered in the GUI (any other scikit-learn model can be typed)
REGRESSORS = ['LinearRegression()', 'KNeighborsRegressor(n_neighbors=10)',
              'RandomForestRegressor()', 'HistGradientBoostingRegressor()',
              'MLPRegressor(max_iter=1000)', 'SVR()',
              'GaussianProcessRegressor()']
CLASSIFIERS = ['LogisticRegression()', 'KNeighborsClassifier(n_neighbors=10)',
               'RandomForestClassifier()', 'HistGradientBoostingClassifier()',
               'MLPClassifier(max_iter=1000)', 'SVC(probability=True)',
               'GaussianProcessClassifier()']


# The sessions of the GUI run in threads. all_estimators imports all modules
# of scikit-learn, which can fail in two threads at the same time.
_SKLEARN_LOCK = threading.Lock()


@functools.lru_cache(maxsize=1)
def _all_sklearn_estimators():
    from sklearn.utils import all_estimators
    return dict(all_estimators(type_filter=['regressor', 'classifier']))


def _sklearn_estimators():
    with _SKLEARN_LOCK:
        return _all_sklearn_estimators()


def sklearn_model(text):
    """A scikit-learn regressor or classifier given as code.

    Parameters
    ----------
    text : str
        The class name of a scikit-learn regressor or classifier with
        arguments that are Python literals, e.g.
        'RandomForestRegressor(n_estimators=200, max_depth=5)'. A module
        path before the name (e.g. 'sklearn.ensemble.') is allowed.

    Returns
    -------
    import_line : str
    code : str
        The model as code with the class name only.
    kind : {'regressor', 'classifier'}

    Raises
    ------
    ValueError
        If the text is not such a model, or a classifier has no
        ``predict_proba``.
    """
    from sklearn.base import is_classifier
    try:
        call = ast.parse(text.strip(), mode='eval').body
    except SyntaxError:
        raise ValueError("%r is not Python code." % text) from None
    func = call.func if isinstance(call, ast.Call) else call
    if isinstance(func, ast.Name):
        cls_name = func.id
    elif isinstance(func, ast.Attribute):
        cls_name = func.attr
    else:
        raise ValueError("Give a scikit-learn model, e.g. "
                         "'RandomForestRegressor(n_estimators=200)'.")
    cls = _sklearn_estimators().get(cls_name)
    if cls is None:
        raise ValueError("%s is not a scikit-learn regressor or classifier."
                         % cls_name)
    args, kwargs = [], {}
    if isinstance(call, ast.Call):
        try:
            args = [ast.literal_eval(a) for a in call.args]
            kwargs = {k.arg: ast.literal_eval(k.value)
                      for k in call.keywords}
        except ValueError:
            raise ValueError("The arguments of %s must be numbers, strings, "
                             "True, False, None, or lists of these."
                             % cls_name) from None
        if any(k is None for k in kwargs):
            raise ValueError("Give the arguments of %s by name." % cls_name)
    try:
        instance = cls(*args, **kwargs)
        instance._validate_params()
    except (TypeError, ValueError) as e:
        raise ValueError("%s: %s" % (cls_name, e)) from None
    except AttributeError:  # older scikit-learn without _validate_params
        pass
    kind = 'classifier' if is_classifier(instance) else 'regressor'
    if kind == 'classifier' and not hasattr(instance, 'predict_proba'):
        raise ValueError("%s gives no class probabilities (predict_proba)%s."
                         % (cls_name, "; use probability=True"
                            if 'probability' in instance.get_params()
                            else ""))
    # The shortest public module that exports the class
    parts = cls.__module__.split('.')
    module = cls.__module__
    for k in range(2, len(parts)):
        if parts[k - 1].startswith('_'):
            break
        candidate = '.'.join(parts[:k])
        try:
            if getattr(importlib.import_module(candidate), cls_name,
                       None) is cls:
                module = candidate
                break
        except ImportError:
            break
    code = '%s(%s)' % (cls_name, ', '.join(
        [repr(a) for a in args]
        + ['%s=%r' % (k, v) for k, v in kwargs.items()]))
    return 'from %s import %s' % (module, cls_name), code, kind


# --------------------------------------------------------------------------
# Drawing a graph
# --------------------------------------------------------------------------

FLIP = {'-->': '<--', '<--': '-->', '<->': '<->', 'o-o': 'o-o',
        'x-x': 'x-x', 'o->': '<-o', '<-o': 'o->', 'x->': '<-x',
        '<-x': 'x->', 'o-x': 'x-o', 'x-o': 'o-x', '+->': '<-+',
        '<-+': '+->', '': ''}


def empty_graph(N, tau_max):
    """Graph without links, shape (N, N, tau_max + 1)."""
    return np.full((N, N, tau_max + 1), '', dtype='<U3')


def complete_graph(N, tau_max):
    """Fully connected graph, shape (N, N, tau_max + 1).

    All lagged links (also autodependencies) up to tau_max, and all
    contemporaneous links, oriented from the variable with the smaller
    index to the one with the larger index (a DAG).
    """
    graph = empty_graph(N, tau_max)
    graph[:, :, 1:] = '-->'
    for i in range(N):
        for j in range(i + 1, N):
            graph[i, j, 0], graph[j, i, 0] = '-->', '<--'
    return graph


def resize_graph(graph, tau_max, complete=False):
    """The graph with a new largest lag.

    Parameters
    ----------
    graph : array of shape (N, N, tau + 1)
        Graph.
    tau_max : int
        New largest lag.
    complete : bool, optional (default: False)
        For a graph that started fully connected: links at lags larger than
        tau_max are dropped, and new lags get all links.

    Returns
    -------
    graph : array of shape (N, N, tau_max + 1)

    Raises
    ------
    ValueError
        If links at lags larger than tau_max would be lost (not with
        complete=True).
    """
    graph = np.asarray(graph)
    if not complete and np.any(graph[:, :, tau_max + 1:] != ''):
        raise ValueError("The graph has links at lags larger than %d."
                         % tau_max)
    new = empty_graph(graph.shape[0], tau_max)
    k = min(graph.shape[2], tau_max + 1)
    new[:, :, :k] = graph[:, :, :k]
    if complete:
        new[:, :, k:] = '-->'
    return new


def edit_link(graph, first, second, link='-->'):
    """Set the link between two nodes of the time series graph.

    The two nodes are given as clicked: (variable index, lag), where lag
    >= 0 means time t - lag. A link between nodes at different times always
    points forward in time, so the earlier node is the source. At equal
    times the link points from `first` to `second`. Since the graph is
    stationary, the link holds at all times.

    Parameters
    ----------
    graph : array of shape (N, N, tau_max + 1)
        Graph.
    first, second : tuple (int, int)
        Nodes (variable index, lag).
    link : str
        '-->', '<->', '+->' (both a directed and a bidirected link) or
        another link of the graph format; '' removes the
        link.

    Returns
    -------
    graph : array
        New graph (the input is not changed).
    tau : int
        Lag of the link.
    """
    (i, a), (j, b) = first, second
    if (i, a) == (j, b):
        raise ValueError("Click two different nodes.")
    if link not in FLIP:
        raise ValueError("Unknown link %r." % link)
    graph = np.array(graph, copy=True)
    if a == b:
        if i == j:
            raise ValueError("Click two different nodes.")
        graph[i, j, 0] = link
        graph[j, i, 0] = FLIP[link]
        return graph, 0
    if a < b:
        (i, a), (j, b) = (j, b), (i, a)
    tau = a - b
    if tau >= graph.shape[2]:
        raise ValueError("Lag %d is larger than tau_max." % tau)
    if link and link not in ('-->', '<->', 'o->', 'x->', '+->'):
        raise ValueError("Lagged links point forward in time: use '-->', "
                         "'<->', '+->', 'o->' or 'x->' (got %r)." % link)
    graph[i, j, tau] = link
    return graph, tau


def apply_click(graph, mode, node, pending=None, link='-->'):
    """One click on a node of the graph drawing.

    Parameters
    ----------
    graph : array of shape (N, N, tau_max + 1)
        Graph.
    mode : {'Add link', 'Remove link', 'Set X', 'Set Y'}
        What a click does.
    node : (int, int)
        Clicked node (variable index, lag).
    pending : (int, int), optional
        Node clicked before (first end of a link).
    link : str
        Link to add in mode 'Add link'.

    Returns
    -------
    result : dict
        'graph' (new graph, or None if unchanged), 'pending', 'message'
        (None or str), and 'X' or 'Y' (the node) in the modes 'Set X' and
        'Set Y'.
    """
    result = {'graph': None, 'pending': None, 'message': None}
    if mode == 'Set X':
        result['X'] = node
        return result
    if mode == 'Set Y':
        result['Y'] = node
        if node[1]:
            result['message'] = ('Y is taken at time t: the effect is the '
                                 'same at all times.')
        return result
    if pending is None:
        result['pending'] = node
        return result
    if pending == node:
        return result
    try:
        result['graph'], _ = edit_link(graph, pending, node,
                                       link if mode == 'Add link' else '')
    except ValueError as e:
        result['message'] = str(e)
    return result


def node_id(i, lag):
    """Name of a node in the drawing: 'index,lag'."""
    return '%d,%d' % (i, lag)


def parse_node(name):
    """(index, lag) from a name of ``node_id``."""
    i, lag = name.split(',')
    return int(i), int(lag)


def _bezier(p0, p1, bend, n=24):
    """Points of a quadratic curve from p0 to p1, bent sideways."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    normal = np.array([d[1], -d[0]]) / max(np.hypot(*d), 1e-9)
    c = (p0 + p1) / 2. + bend * normal
    t = np.linspace(0., 1., n)[:, None]
    return (1 - t)**2 * p0 + 2 * (1 - t) * t * c + t**2 * p1


def _clip(points, center, radius):
    """Remove the points of a curve inside a node circle."""
    keep = np.hypot(*(points - center).T) > radius
    return points[keep]


def graph_layout(graph, var_names, X=(), Y=(), pending=None, dx=None,
                 dy=70, radius=14, Z=()):
    """Geometry of the time series graph for drawing.

    Rows are variables, columns are times t - tau_max, ..., t. Every link
    is drawn at all times where both ends are in the window; the copy that
    ends at time t is marked 'main'. A graph without lags (tau_max = 0) of
    more than two variables is drawn on a circle, with the names in the
    nodes. Coordinates are in pixels, y downwards.

    Parameters
    ----------
    graph : array of shape (N, N, tau_max + 1)
        Graph.
    var_names : list of str
        Variable names.
    X, Y : list of (index, lag)
        Nodes to mark as cause and effect (lag >= 0).
    Z : list of (index, lag)
        Nodes to mark as adjustment set (lag >= 0); nodes outside the window
        are left out.
    pending : (index, lag), optional
        First node of a link being drawn.
    dx, dy, radius : float
        Distances between columns and rows, and the node radius (larger on
        the circle if the names need it). By default
        dx shrinks with tau_max (from 110 to 50), so that the drawing fits
        on a phone screen up to tau_max = 4.

    Returns
    -------
    layout : dict
        'nodes' (with 'role' 'X', 'Y', 'Z' or '' and 'pending'), 'edges' (line
        points), 'ends' (end marks), 'labels' (lists of dicts, with
        'fontsize'; labels in a node have its 'node', the others None) and
        'width', 'height', 'radius' (of the nodes).
    """
    graph = np.asarray(graph)
    N, _, taus = graph.shape
    tau_max = taus - 1
    left, top = 100., 30.
    if dx is None:
        dx = min(110., max(50., 220. / max(tau_max, 1)))
    # The right margin holds the bent lag-0 links.
    width = left + dx * tau_max + 50.
    height = top + dy * (N - 1) + 60.
    circular = tau_max == 0 and N > 2
    if circular:
        # Only time t (e.g. data without time order): nodes on a circle,
        # with the names in the nodes. The nodes grow with the longest name
        # up to a radius of 32, then the font of a long name shrinks to 9.
        # Longer names are cut, and the full name is beside the node. A
        # character is about 0.6 font sizes wide.
        longest = max(1, *(len(name) for name in var_names))
        radius = min(32., max(18., radius, 0.6 * 13. * longest / 2. + 5.))
        space = 2. * (radius - 5.) / 0.6
        fits = int(space / 9.)
        ring = max(70., 1.2 * dy * N / (2. * np.pi),
                   (radius + 20.) / np.sin(np.pi / N))
        margin = 30. + (8. * longest if longest > fits else 0.)
        center = np.array([margin + radius + ring,
                           top + radius + ring])
        width = 2. * (margin + radius + ring)
        height = 2. * (top + radius + ring)
        angles = 2. * np.pi * np.arange(N) / N

    def pos(i, lag):
        if circular:
            return center + ring * np.array([np.sin(angles[i]),
                                             -np.cos(angles[i])])
        return np.array([left + (tau_max - lag) * dx, top + i * dy])

    X, Y = {tuple(x) for x in X}, {tuple(y) for y in Y}
    Z = {tuple(z) for z in Z}
    nodes = []
    for i in range(N):
        for lag in range(taus):
            x, y = pos(i, lag)
            role = ('X' if (i, lag) in X else 'Y' if (i, lag) in Y
                    else 'Z' if (i, lag) in Z else '')
            nodes.append({'node': node_id(i, lag), 'x': x, 'y': y,
                          'role': role, 'pending': pending == (i, lag),
                          'name': '%s(t%s)' % (var_names[i],
                                               '-%d' % lag if lag else '')})
    if circular:
        labels = []
        for i in range(N):
            name, (x, y) = var_names[i], pos(i, 0)
            labels.append({'x': x, 'y': y, 'align': 'center',
                           'text': name if len(name) <= fits
                           else name[:fits - 1] + '\u2026',
                           'fontsize': min(13., max(9., space / max(
                               len(name), 1))),
                           'node': node_id(i, 0)})
            if len(name) <= fits:
                continue
            direction = np.array([np.sin(angles[i]), -np.cos(angles[i])])
            x, y = center + (ring + radius + 10.) * direction
            labels.append({'x': x, 'y': y + 6. * direction[1],
                           'text': name, 'node': None, 'fontsize': 13.,
                           'align': ('center' if abs(direction[0]) < 0.2
                                     else 'left' if direction[0] > 0
                                     else 'right')})
    else:
        labels = ([{'x': left - radius - 10, 'y': top + i * dy,
                    'text': var_names[i], 'align': 'right',
                    'node': None, 'fontsize': 13.}
                   for i in range(N)]
                  + [{'x': left + (tau_max - lag) * dx, 'y': height - 20,
                      'text': 't-%d' % lag if lag else 't',
                      'align': 'center', 'node': None,
                      'fontsize': 13.} for lag in range(taus)])
    centers = np.array([pos(i, lag) for i in range(N)
                        for lag in range(taus)])
    edges, ends = [], []
    for i in range(N):
        for j in range(N):
            for tau in range(taus):
                link = graph[i, j, tau]
                if link == '' or (tau == 0 and i >= j):
                    continue
                # '+->' / '<-+' (directed and bidirected) is drawn as two
                # lines, the bidirected one bent aside.
                if link in ('+->', '<-+'):
                    parts = [(link.replace('+', '-'), 'oriented', 0.),
                             ('<->', 'bidirected', 22.)]
                else:
                    parts = [(link, 'oriented' if link in ('-->', '<--')
                              else 'bidirected' if link == '<->'
                              else 'unoriented', 0.)]
                for shift in range(taus - tau):
                    p0, p1 = pos(i, tau + shift), pos(j, shift)
                    seg = p1 - p0
                    length = np.hypot(*seg)
                    # Bend the line if it passes through another node.
                    rel = centers - p0
                    s = np.clip(rel @ seg / length**2, 0., 1.)
                    dist = np.hypot(*(rel - s[:, None] * seg).T)
                    crossing = np.any((dist < radius + 4) & (s > 0.01)
                                      & (s < 0.99))
                    bend = 0.
                    if crossing:
                        bend = (min(0.3 * length, 50.) if tau == 0
                                else min(0.25 * length, 40.))
                    main = shift == 0
                    for part, (shown, kind, aside) in enumerate(parts):
                        points = _bezier(p0, p1, bend + np.copysign(
                            aside, bend if bend else 1.))
                        points = _clip(_clip(points, p0, radius + 3), p1,
                                       radius + 3)
                        edge = '%d-%d-%d-%d' % (i, j, tau, shift)
                        if part:
                            edge += '-%d' % part
                        for k, (x, y) in enumerate(points):
                            edges.append({'edge': edge, 'k': k, 'x': x,
                                          'y': y, 'kind': kind,
                                          'main': main})
                        for mark, a, b in ((shown[0], points[1], points[0]),
                                           (shown[2], points[-2],
                                            points[-1])):
                            if mark == '-':
                                continue
                            d = b - a
                            ends.append({
                                'x': b[0], 'y': b[1], 'kind': kind,
                                'main': main,
                                'shape': ('triangle-up' if mark in '<>' else
                                          'circle' if mark == 'o'
                                          else 'cross'),
                                'angle': float(np.degrees(np.arctan2(
                                    d[0], -d[1]))) % 360.})
    return {'nodes': nodes, 'edges': edges, 'ends': ends, 'labels': labels,
            'width': width, 'height': height, 'radius': radius}


def check_graph(graph, semantics='causal'):
    """Problem of an oriented graph for the effects, or None.

    Parameters
    ----------
    graph : array of shape (N, N, tau_max + 1)
        Oriented graph.
    semantics : {'causal', 'ancestral'}
        As in ``effect_script``. For 'ancestral' the graph must be a
        stationary MAG: ancestral (no directed cycle, and no bidirected link
        between a node and its ancestor), so no '+->'.

    Returns
    -------
    message : str or None
    """
    from tigramite.graphs import Graphs
    graph_type = ('stationary_mag' if semantics == 'ancestral' else
                  'stationary_admg')
    try:
        Graphs(np.asarray(graph), graph_type=graph_type,
               tau_max=graph.shape[2] - 1)
    except ValueError as e:
        return str(e)
    return None


def run_effect(dataframe, lines):
    """Run the lines of ``effect_script``.

    Parameters
    ----------
    dataframe : tigramite DataFrame
        The data the effect is estimated on.
    lines : list of str
        Lines from ``effect_script``.

    Returns
    -------
    namespace : dict
        Contains 'effect' and, for adjustment and Wright's method,
        'optimal_set'.
    """
    namespace = {'np': np, 'dataframe': dataframe, 'print': lambda *a: None}
    exec(compile('\n'.join(lines), '<tigramite-gui-effects>', 'exec'),  # noqa: S102
         namespace)
    return namespace


def effect_summary(dataframe, lines):
    """``run_effect`` for a separate process: the results as plain values.

    Returns
    -------
    summary : dict
        'effect', 'classes', 'interval' (None without bootstrap),
        'figure' (PNG bytes or None), 'no_causal_path' and, if computed,
        'optimal_set'.
    """
    import io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    namespace = run_effect(dataframe, lines)
    figure = None
    if namespace.get('fig') is not None:
        buffer = io.BytesIO()
        namespace['fig'].savefig(buffer, format='png', dpi=300,
                                 bbox_inches='tight')
        plt.close(namespace['fig'])
        figure = buffer.getvalue()
    summary = {'effect': np.asarray(namespace['effect']),
               'classes': namespace.get('classes'),
               'interval': (np.asarray(namespace['interval'])
                            if 'interval' in namespace else None),
               'figure': figure,
               'no_causal_path': bool(getattr(namespace.get('effects'),
                                              'no_causal_path', False))}
    if 'optimal_set' in namespace:
        summary['optimal_set'] = namespace['optimal_set']
    return summary


__all__ = [
    'EXAMPLES',
    'EXAMPLE_DISCRETE',
    'RANDOM_EXAMPLE',
    'apply_click',
    'check_graph',
    'complete_graph',
    'default_effect_nodes',
    'edit_link',
    'effect_script',
    'effect_summary',
    'empty_graph',
    'example_code',
    'example_data',
    'example_discrete',
    'example_true_graph',
    'random_example_code',
    'extract_graphs',
    'graph_from_rows',
    'graph_layout',
    'graph_problems',
    'is_pag_method',
    'link_table',
    'make_script',
    'n_variables',
    'node_id',
    'non_integer_variables',
    'optimal_adjustment_set',
    'parse_node',
    'read_array',
    'resize_graph',
    'results_npz',
    'run',
    'run_detached',
    'run_effect',
    'script_text',
    'sklearn_model',
    'suggest',
    'value_caption',
]
