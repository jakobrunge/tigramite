"""Results of the causal discovery methods.

The run methods of the causal discovery classes return a
:class:`CausalDiscoveryResult`. It is the plain results dictionary of the
run (same keys, same values) with further information as attributes and
methods:

* ``method``, ``graph_type``, ``var_names``: what was run and how to read
  the edge marks of ``results['graph']`` (see :data:`GRAPH_TYPES`).
* ``settings``: the parameters of the run, ``provenance``: versions and a
  fingerprint of the data.
* ``warnings``: the coded warnings of the run (see
  :mod:`tigramite.warning_codes`).
* :meth:`~CausalDiscoveryResult.links`: one record per link.
* :meth:`~CausalDiscoveryResult.to_dict`,
  :meth:`~CausalDiscoveryResult.to_json`,
  :meth:`~CausalDiscoveryResult.from_dict`: serialization.
* :meth:`~CausalDiscoveryResult.summary`: a short text.
"""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

import functools
import hashlib
import inspect
import json
import math
import platform
from dataclasses import dataclass

import numpy as np

from tigramite.warning_codes import _run_state, _RunState, _warn, _note

SCHEMA_VERSION = 1

# Default grid of run_optimize_alpha_of for pc_alpha=None
DEFAULT_PC_ALPHA_GRID = (0.001, 0.005, 0.01, 0.025, 0.05)

# Number of links listed in warning messages (all are in the context)
N_LINKS_IN_MESSAGE = 10

_PAG_MARKS = frozenset(left + '-' + right
                       for left in '<o-x' for right in '>o-x')

GRAPH_TYPES = {
    'ts-mci': dict(
        description=(
            "Time series graph of PCMCI-type methods (PCMCI, FullCI, BivCI, "
            "get_lagged_dependencies). Lagged links '-->' are oriented by "
            "time order. Contemporaneous 'o-o' is an adjacency that these "
            "methods do not orient (both directed tests were significant); "
            "contemporaneous '-->' only occurs if link_assumptions fix the "
            "orientation."),
        marks=frozenset(['', '-->', '<--', 'o-o', 'x-x']),
        oriented=frozenset(['-->']),
        conflict=frozenset(['x-x'])),
    'ts-cpdag': dict(
        description=(
            "Completed partially directed acyclic time series graph "
            "(PCMCI+, PC algorithm, J-PCMCI+, TS-BOSS with output='cpdag'). "
            "'o-o' is an unoriented edge of the Markov equivalence class, "
            "'x-x' marks conflicting orientations."),
        marks=frozenset(['', '-->', '<--', 'o-o', 'x-x']),
        oriented=frozenset(['-->']),
        conflict=frozenset(['x-x'])),
    'ts-dag': dict(
        description="Directed acyclic time series graph (TS-BOSS with "
                    "output='dag').",
        marks=frozenset(['', '-->', '<--']),
        oriented=frozenset(['-->']),
        conflict=frozenset()),
    'ts-pag': dict(
        description=(
            "Partial ancestral time series graph (LPCMCI, SVAR-FCI, "
            "SVAR-RFCI). A tail '-' at X^i means that X^i is an ancestor of "
            "X^j, an arrowhead that it is not, 'o' that this is not "
            "determined; '<->' means latent confounding. An 'x' end mark "
            "marks conflicting ancestorship."),
        marks=frozenset(['']) | _PAG_MARKS,
        oriented=frozenset(['-->']),
        conflict=frozenset(m for m in _PAG_MARKS if 'x' in (m[0], m[2]))),
    'ts-lagged': dict(
        description="Time series graph with lagged links only "
                    "(PCMCI-Omega).",
        marks=frozenset(['', '-->']),
        oriented=frozenset(['-->']),
        conflict=frozenset()),
}

_GRAPH_TYPE_OF_METHOD = {
    'run_mci': 'ts-mci',
    'get_lagged_dependencies': 'ts-mci',
    'run_pcmci': 'ts-mci',
    'run_fullci': 'ts-mci',
    'run_bivci': 'ts-mci',
    'run_pcmciplus': 'ts-cpdag',
    'run_pcalg': 'ts-cpdag',
    'run_jpcmciplus': 'ts-cpdag',
    'run_lpcmci': 'ts-pag',
    'run_svarfci': 'ts-pag',
    'run_svarrfci': 'ts-pag',
    'run_pcmciomega': 'ts-lagged',
}


def graph_type_of(method, params=None):
    """Graph type of the result of a run method, given its parameters."""
    params = params or {}
    if method == 'run_tsboss':
        return 'ts-dag' if params.get('output') == 'dag' else 'ts-cpdag'
    if method in ('run_optimize_alpha_of', 'run_non_timeseries_version_of',
                  'run_bootstrap_of', 'run_sliding_window_of'):
        inner = params.get('method')
        inner_params = dict(params.get('method_args') or {})
        inner_params.update(params.get('kwargs') or {})
        return graph_type_of(inner, inner_params)
    return _GRAPH_TYPE_OF_METHOD.get(method)


@dataclass(frozen=True)
class Link:
    """One link of a causal discovery result.

    ``lag`` is the lag of ``source`` relative to ``target`` (source at
    t - lag, target at t). ``mark`` is ``graph[source, target, lag]``. For
    lag 0 each pair appears once: a directed link as '-->' from source to
    target, all other marks with source < target.
    """
    source: int
    target: int
    lag: int
    mark: str
    adjacent: bool
    oriented: bool
    conflict: bool
    val: object
    pval: object
    conf: object
    source_name: str
    target_name: str


def _reverse_mark(mark):
    """Mark of the link read in the other direction."""
    if mark == '':
        return ''
    swap = {'<': '>', '>': '<'}
    return swap.get(mark[2], mark[2]) + mark[1] + swap.get(mark[0], mark[0])


class CausalDiscoveryResult(dict):
    """Results of a causal discovery run.

    Behaves exactly like the plain results dictionary of the run: same keys,
    same values. Further information is available as attributes and
    methods.

    Attributes
    ----------
    method : str
        Class and run method, e.g. 'PCMCIplus.run_pcmciplus'.
    graph_type : str or None
        Meaning of the edge marks, a key of :data:`GRAPH_TYPES`.
    var_names : list of str or None
        Variable names.
    settings : dict
        Parameters of the run as resolved (e.g. the selected pc_alpha).
    provenance : dict
        Versions, data shapes and SHA-256 fingerprints of data and mask.
    warnings : list of dict
        Coded warnings of the run, each with 'code', 'category', 'message',
        'remedy' and 'context'.
    schema_version : int
        Version of the serialization format.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.method = None
        self.graph_type = None
        self.var_names = None
        self.settings = {}
        self.provenance = {}
        self.warnings = []
        self.schema_version = SCHEMA_VERSION

    # -- link records -------------------------------------------------------

    def links(self, include_absent=False):
        """Link records of the graph.

        Parameters
        ----------
        include_absent : bool, optional (default: False)
            Whether to include pairs without a link (mark '').

        Returns
        -------
        links : list of Link
            One record per link (i, j, lag) for lag > 0 and per pair for
            lag 0, ordered by lag and by the graph indices (i, j). Values of
            matrices that the method does not return are None.
        """
        if 'graph' not in self:
            raise ValueError(
                "links() needs a single graph, but this result of %s has no "
                "'graph' (keys: %s). For bootstrap and sliding window "
                "results use the graph in results['summary_results']."
                % (self.method, sorted(self.keys())))
        if self.graph_type not in GRAPH_TYPES:
            raise ValueError("links() does not know the graph type %r of "
                             "this result." % (self.graph_type,))
        spec = GRAPH_TYPES[self.graph_type]
        graph = np.asarray(self['graph'])
        if graph.ndim != 3 or graph.shape[0] != graph.shape[1]:
            raise ValueError("links() needs a graph of shape (N, N, "
                             "tau_max + 1), got %s." % (graph.shape,))
        val = self.get('val_matrix')
        pval = self.get('p_matrix')
        conf = self.get('conf_matrix')
        N, _, n_lags = graph.shape
        names = self._names(N)
        records = []
        for lag in range(n_lags):
            for i in range(N):
                for j in range(N):
                    if lag == 0 and i >= j:
                        continue
                    mark = graph[i, j, lag]
                    source, target = i, j
                    if lag == 0:
                        mirror = graph[j, i, 0]
                        if mirror != _reverse_mark(mark):
                            raise ValueError(
                                "The graph is not mirrored at lag 0: "
                                "graph[%d, %d, 0] = %r, graph[%d, %d, 0] = "
                                "%r." % (i, j, mark, j, i, mirror))
                        if mark == '<--':
                            source, target, mark = j, i, mirror
                    if mark not in spec['marks']:
                        raise ValueError(
                            "Mark %r at graph[%d, %d, %d] is not defined for "
                            "graph type %r." % (mark, i, j, lag,
                                                self.graph_type))
                    if mark == '' and not include_absent:
                        continue
                    records.append(Link(
                        source=source, target=target, lag=lag, mark=str(mark),
                        adjacent=mark != '',
                        oriented=mark in spec['oriented'],
                        conflict=mark in spec['conflict'],
                        val=_entry(val, source, target, lag),
                        pval=_entry(pval, source, target, lag),
                        conf=_conf_entry(conf, source, target, lag),
                        source_name=names[source],
                        target_name=names[target]))
        return records

    def _names(self, N):
        if self.var_names is not None and len(self.var_names) == N:
            return [str(name) for name in self.var_names]
        return [str(i) for i in range(N)]

    # -- serialization ------------------------------------------------------

    def to_dict(self, json_safe=True):
        """Results and metadata as a dictionary.

        Parameters
        ----------
        json_safe : bool, optional (default: True)
            If True, all values are converted to JSON types: arrays to
            tagged nested lists with dtype and shape, tuples and dictionaries
            with non-string keys to tagged lists. Non-finite floats are
            encoded as given in the field 'nonfinite_encoding' (NaN as null,
            infinities as the strings 'inf' and '-inf'). Values that cannot
            be represented raise a TypeError. If False, the values are
            returned as they are.

        Returns
        -------
        d : dict
            Inverse: :meth:`from_dict`.
        """
        meta = {'schema_version': self.schema_version,
                'type': 'CausalDiscoveryResult',
                'json_safe': bool(json_safe),
                'method': self.method,
                'graph_type': self.graph_type,
                'var_names': self.var_names,
                'settings': self.settings,
                'provenance': self.provenance,
                'warnings': self.warnings}
        if not json_safe:
            out = dict(meta)
            out['results'] = dict(self)
            return out
        out = {key: _encode(value) for key, value in meta.items()}
        out['nonfinite_encoding'] = {'nan': None, 'inf': 'inf',
                                     '-inf': '-inf'}
        out['results'] = _encode(dict(self))
        return out

    def to_json(self, path=None, **json_kwargs):
        """JSON text of :meth:`to_dict` (json_safe=True). Written to
        ``path`` if given."""
        text = json.dumps(self.to_dict(json_safe=True), allow_nan=False,
                          **json_kwargs)
        if path is not None:
            with open(path, 'w') as file:
                file.write(text)
        return text

    @classmethod
    def from_dict(cls, d):
        """Result from the output of :meth:`to_dict` (or of ``json.loads``
        of :meth:`to_json`)."""
        if d.get('type') != 'CausalDiscoveryResult':
            raise ValueError("Not a serialized CausalDiscoveryResult.")
        if d.get('schema_version') != SCHEMA_VERSION:
            raise ValueError("Unknown schema_version %r (this version reads "
                             "%d)." % (d.get('schema_version'),
                                       SCHEMA_VERSION))
        decode = _decode if d.get('json_safe') else (lambda v: v)
        result = cls(decode(d['results']))
        result.method = decode(d['method'])
        result.graph_type = decode(d['graph_type'])
        result.var_names = decode(d['var_names'])
        result.settings = decode(d['settings'])
        result.provenance = decode(d['provenance'])
        result.warnings = decode(d['warnings'])
        result.schema_version = d['schema_version']
        return result

    @classmethod
    def from_json(cls, text):
        """Result from the output of :meth:`to_json`."""
        return cls.from_dict(json.loads(text))

    # -- text -----------------------------------------------------------------

    def summary(self):
        """Short text: method, settings, adjacencies by mark and warning
        codes."""
        lines = ["%s (graph type: %s)" % (self.method, self.graph_type)]
        keys = ('tau_min', 'tau_max', 'pc_alpha', 'alpha_level',
                'contemp_collider_rule', 'conflict_resolution', 'fdr_method',
                'cond_ind_test')
        parts = []
        for key in keys:
            if key in self.settings:
                value = self.settings[key]
                if isinstance(value, dict) and 'class' in value:
                    value = value['class']
                parts.append("%s=%s" % (key, value))
        if parts:
            lines.append("settings: " + ", ".join(parts))
        if 'graph' in self and self.graph_type in GRAPH_TYPES:
            graph = np.asarray(self['graph'])
            if graph.ndim == 3:
                counts = {}
                for link in self.links():
                    counts[link.mark] = counts.get(link.mark, 0) + 1
                text = ", ".join("'%s': %d" % (mark, counts[mark])
                                 for mark in sorted(counts))
                lines.append("%d variables, adjacencies by mark: %s"
                             % (graph.shape[0], text or "none"))
        codes = [w['code'] for w in self.warnings]
        lines.append("warnings: " + (", ".join(codes) if codes else "none"))
        return "\n".join(lines)


def _entry(matrix, i, j, lag):
    if matrix is None:
        return None
    value = matrix[i, j, lag]
    return None if value is None else float(value)


def _conf_entry(matrix, i, j, lag):
    if matrix is None:
        return None
    return (float(matrix[i, j, lag, 0]), float(matrix[i, j, lag, 1]))


# -- JSON encoding ------------------------------------------------------------

_TAGS = ('__ndarray__', '__tuple__', '__dict__', '__float__', '__npscalar__',
         '__set__')


def _encode_float(x):
    x = float(x)
    if math.isnan(x):
        return None
    if math.isinf(x):
        return 'inf' if x > 0 else '-inf'
    return x


def _encode(value):
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.ndarray):
        kind = value.dtype.kind
        if kind == 'f':
            data = [_encode_float(x) for x in value.ravel().tolist()]
        elif kind in 'biuU':
            data = value.ravel().tolist()
        elif kind == 'O':
            data = [_encode(x) for x in value.ravel().tolist()]
        else:
            raise TypeError("Arrays of dtype %s cannot be represented in "
                            "JSON." % value.dtype)
        return {'__ndarray__': data, 'dtype': value.dtype.str,
                'shape': list(value.shape)}
    if isinstance(value, np.generic):
        return {'__npscalar__': _encode(value.item()),
                'dtype': value.dtype.str}
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return {'__float__': _encode_float(value)}
    if isinstance(value, tuple):
        return {'__tuple__': [_encode(x) for x in value]}
    if isinstance(value, list):
        return [_encode(x) for x in value]
    if isinstance(value, (set, frozenset)):
        return {'__set__': [_encode(x) for x in sorted(value, key=repr)]}
    if isinstance(value, dict):
        if all(isinstance(k, str) and k not in _TAGS for k in value):
            return {k: _encode(v) for k, v in value.items()}
        return {'__dict__': [[_encode(k), _encode(v)]
                             for k, v in value.items()]}
    raise TypeError("A value of type %s cannot be represented in JSON."
                    % type(value).__name__)


def _decode_float(x):
    if x is None:
        return float('nan')
    if x == 'inf':
        return float('inf')
    if x == '-inf':
        return float('-inf')
    return float(x)


def _decode(value):
    if isinstance(value, list):
        return [_decode(x) for x in value]
    if not isinstance(value, dict):
        return value
    if '__ndarray__' in value:
        dtype = np.dtype(value['dtype'])
        data = value['__ndarray__']
        if dtype.kind == 'f':
            data = [_decode_float(x) for x in data]
        elif dtype.kind == 'O':
            items = [_decode(x) for x in data]
            data = np.empty(len(items), dtype=object)
            data[:] = items
        return np.array(data, dtype=dtype).reshape(value['shape'])
    if '__npscalar__' in value:
        dtype = np.dtype(value['dtype'])
        inner = _decode(value['__npscalar__'])
        return dtype.type(inner)
    if '__float__' in value:
        return _decode_float(value['__float__'])
    if '__tuple__' in value:
        return tuple(_decode(x) for x in value['__tuple__'])
    if '__set__' in value:
        return set(_decode(x) for x in value['__set__'])
    if '__dict__' in value:
        return {_decode(k): _decode(v) for k, v in value['__dict__']}
    return {k: _decode(v) for k, v in value.items()}


# -- settings and provenance --------------------------------------------------

_CI_TEST_ATTRIBUTES = (
    'significance', 'sig_samples', 'sig_blocklength', 'confidence',
    'conf_lev', 'conf_samples', 'conf_blocklength', 'mask_type',
    'recycle_residuals', 'two_sided', 'knn', 'knn_type', 'shuffle_neighbors',
    'transform', 'null_fit', 'model_selection_folds', 'n_jobs', 'seed')


def _plain(value):
    """Value for settings: scalars, strings, lists and dicts of these;
    other objects are named explicitly as not represented."""
    if value is None or isinstance(value, (bool, str, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        if value.size <= 100 and value.dtype.kind in 'biuf':
            return value.tolist()
        return "<not represented: array of shape %s>" % (value.shape,)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    return "<not represented: %s>" % type(value).__name__


def _link_assumptions_summary(link_assumptions, params, N):
    if not isinstance(link_assumptions, dict):
        return _plain(link_assumptions)
    marks = [mark for links in link_assumptions.values()
             for mark in links.values()]
    summary = {'n_specified': len(marks),
               'n_fixed': sum('?' not in mark for mark in marks),
               'n_undetermined': sum('?' in mark for mark in marks)}
    tau_min, tau_max = params.get('tau_min', 0), params.get('tau_max')
    if isinstance(tau_max, int) and isinstance(tau_min, int) and N:
        possible = N * N * (tau_max - tau_min + 1) - (N if tau_min == 0
                                                      else 0)
        summary['n_absent'] = possible - len(marks)
    return summary


def _ci_test_settings(test):
    if test is None:
        return None
    out = {'class': type(test).__name__}
    measure = getattr(test, 'measure', None)
    if isinstance(measure, str):
        out['measure'] = measure
    for name in _CI_TEST_ATTRIBUTES:
        if name in vars(test):
            value = getattr(test, name)
            if value is None or isinstance(value, (bool, str, int, float,
                                                   np.generic)):
                out[name] = _plain(value)
    return out


def _bound_params(func, args, kwargs):
    try:
        bound = inspect.signature(func).bind(*args, **kwargs)
    except TypeError:
        return None
    bound.apply_defaults()
    params = dict(bound.arguments)
    params.pop('self', None)
    for name, param in inspect.signature(func).parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD and name in params:
            params[name] = dict(params[name])
    return params


def _settings(obj, params, results):
    N = getattr(obj, 'N', None)
    settings = {}
    for name, value in params.items():
        if name == 'link_assumptions':
            settings[name] = _link_assumptions_summary(value, params, N)
        elif name == 'method_args' and isinstance(value, dict):
            inner = dict(value)
            if 'link_assumptions' in inner:
                inner['link_assumptions'] = _link_assumptions_summary(
                    inner['link_assumptions'], inner, N)
            settings[name] = _plain(inner)
        else:
            settings[name] = _plain(value)
    if isinstance(results, dict) and 'optimal_alpha' in results:
        pc_alpha = params.get('pc_alpha')
        settings['pc_alpha_grid'] = (list(DEFAULT_PC_ALPHA_GRID)
                                     if pc_alpha is None
                                     else _plain(list(pc_alpha)))
        settings['pc_alpha'] = _plain(results['optimal_alpha'])
    if 'conflict_resolution' in params:
        from tigramite.pcalg_engine import resolved_conflict_resolution
        settings['conflict_resolution'] = _plain(resolved_conflict_resolution(
            params.get('contemp_collider_rule'),
            params['conflict_resolution']))
    test = getattr(obj, 'cond_ind_test', None)
    if test is not None:
        settings['cond_ind_test'] = _ci_test_settings(test)
    return settings


def _sha256(arrays):
    digest = hashlib.sha256()
    for key in sorted(arrays, key=str):
        array = np.ascontiguousarray(arrays[key])
        digest.update(repr((str(key), array.dtype.str,
                            array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _provenance(obj):
    import scipy
    import tigramite
    provenance = {'tigramite': tigramite.__version__,
                  'numpy': np.__version__,
                  'scipy': scipy.__version__,
                  'python': platform.python_version()}
    dataframe = getattr(obj, 'dataframe', None)
    values = getattr(dataframe, 'values', None)
    if isinstance(values, dict) and all(isinstance(v, np.ndarray)
                                        for v in values.values()):
        provenance['data_shapes'] = {str(key): list(array.shape)
                                     for key, array in values.items()}
        provenance['analysis_mode'] = getattr(dataframe, 'analysis_mode',
                                              None)
        mask = getattr(dataframe, 'mask', None)
        provenance['mask_type'] = _plain(_mask_type(obj))
        provenance['mask_given'] = mask is not None
        provenance['missing_flag'] = _plain(getattr(dataframe,
                                                    'missing_flag', None))
        provenance['data_sha256'] = _sha256(values)
        provenance['mask_sha256'] = (_sha256(mask)
                                     if isinstance(mask, dict) else None)
    provenance['timestamp'] = None
    return provenance


def _mask_type(obj):
    test = getattr(obj, 'cond_ind_test', None)
    if test is not None and hasattr(test, 'mask_type'):
        return test.mask_type
    return getattr(obj, 'mask_type', None)


def _var_names(obj, N):
    names = getattr(obj, 'var_names', None)
    if names is None:
        names = getattr(getattr(obj, 'dataframe', None), 'var_names', None)
    if names is None or N is None:
        return None
    try:
        return [str(names[i]) for i in range(N)]
    except (KeyError, IndexError, TypeError):
        return None


# -- checks -------------------------------------------------------------------

def _link_text(links, names):
    def name(i):
        return names[i] if names is not None else str(i)
    texts = []
    for (i, j, tau, mark) in links[:N_LINKS_IN_MESSAGE]:
        texts.append("%s(t%s) %s %s(t)" % (name(i), "-%d" % tau if tau
                                            else "", mark, name(j)))
    text = ", ".join(texts)
    if len(links) > N_LINKS_IN_MESSAGE:
        text += ", ... (%d in total)" % len(links)
    return text


def _graph_links(graph, select):
    """Links (i, j, tau, mark) of the graph whose mark passes ``select``,
    lag-0 pairs once."""
    links = []
    N, _, n_lags = graph.shape
    for tau in range(n_lags):
        for i in range(N):
            for j in range(N):
                if tau == 0 and i >= j:
                    continue
                mark = str(graph[i, j, tau])
                if select(mark, tau):
                    links.append((i, j, tau, mark))
    return links


def _is_oracle(obj):
    test = getattr(obj, 'cond_ind_test', None)
    return getattr(test, 'measure', None) == 'oracle_ci'


def _data_checks(obj):
    """TG101 (constant variables) and TG102 (infinite values)."""
    if _is_oracle(obj):
        return
    dataframe = getattr(obj, 'dataframe', None)
    values = getattr(dataframe, 'values', None)
    if not isinstance(values, dict) or not values:
        return
    if not all(isinstance(v, np.ndarray) and v.ndim == 2
               for v in values.values()):
        return
    mask = getattr(dataframe, 'mask', None)
    use_mask = isinstance(mask, dict) and _mask_type(obj) is not None
    n_cols = next(iter(values.values())).shape[1]
    # Smallest and largest valid value per column over all datasets
    # (np.fmin/np.fmax ignore nan); a column is constant if they are equal.
    lowest = np.full(n_cols, np.nan)
    highest = np.full(n_cols, np.nan)
    infinite = np.zeros(n_cols, dtype=bool)
    for key, array in values.items():
        array = np.asarray(array, dtype=float)
        valid = ~np.isnan(array)
        if use_mask and key in mask:
            valid &= ~np.asarray(mask[key], dtype=bool)
        infinite |= (np.isinf(array) & valid).any(axis=0)
        if array.shape[0] == 0:
            continue
        x = np.where(valid, array, np.nan)
        lowest = np.fmin(lowest, np.fmin.reduce(x, axis=0))
        highest = np.fmax(highest, np.fmax.reduce(x, axis=0))
    has_valid = ~np.isnan(lowest)
    constant = has_valid & (lowest == highest)
    vector_vars = getattr(dataframe, 'vector_vars', None)
    if not isinstance(vector_vars, dict):
        vector_vars = {c: [(c, 0)] for c in range(n_cols)}
    classification = getattr(obj, 'node_classification', None) or {}
    names = _var_names(obj, len(vector_vars))
    constant_vars, infinite_vars = [], []
    for var, components in vector_vars.items():
        columns = [c for (c, _) in components]
        if 'dummy' in str(classification.get(var, '')):
            continue
        if all(constant[c] and has_valid[c] for c in columns):
            constant_vars.append(var)
        if any(infinite[c] for c in columns):
            infinite_vars.append(var)

    def text(variables):
        return ", ".join(names[v] if names is not None else str(v)
                         for v in variables)
    if constant_vars:
        _warn('TG101', stacklevel=3, variables=constant_vars,
              names=text(constant_vars))
    if infinite_vars:
        _warn('TG102', stacklevel=3, variables=infinite_vars,
              names=text(infinite_vars))


def _result_checks(obj, result):
    """TG201-TG203 and TG401-TG403 on the graph of a result."""
    graph = result.get('graph')
    if not isinstance(graph, np.ndarray) or graph.ndim != 3:
        return
    graph_type = result.graph_type
    names = result.var_names
    tau_max = graph.shape[2] - 1
    settings = result.settings

    if tau_max >= 1:
        links = _graph_links(graph, lambda m, tau: tau == tau_max and m != '')
        if links:
            _warn('TG201', stacklevel=3, tau_max=tau_max,
                  n_links=len(links), links=links,
                  links_text=_link_text(links, names))

    grid = settings.get('pc_alpha_grid')
    # With two grid values every choice is an edge: at least three
    if 'optimal_alpha' in result and grid and len(set(grid)) >= 3:
        optimal = settings.get('pc_alpha')
        edge = None
        if optimal == min(grid):
            edge = 'smallest'
        elif optimal == max(grid):
            edge = 'largest'
        if edge is not None:
            _warn('TG202', stacklevel=3, optimal_alpha=optimal, edge=edge,
                  grid=grid)

    if graph_type not in GRAPH_TYPES:
        return
    spec = GRAPH_TYPES[graph_type]
    conflicts = _graph_links(graph, lambda m, tau: m in spec['conflict'])
    test = getattr(obj, 'cond_ind_test', None)
    if (graph_type == 'ts-cpdag' and conflicts
            and settings.get('conflict_resolution') == 'automatic'
            and getattr(test, 'significance', None) == 'fixed_thres'):
        _warn('TG203', stacklevel=3, n_links=len(conflicts), links=conflicts,
              links_text=_link_text(conflicts, names))

    if graph_type == 'ts-mci':
        unoriented = _graph_links(graph,
                                  lambda m, tau: tau == 0 and m == 'o-o')
        if unoriented:
            _note('TG401', n_links=len(unoriented), links=unoriented,
                  links_text=_link_text(unoriented, names))
    if conflicts:
        _note('TG402', n_links=len(conflicts), links=conflicts,
              links_text=_link_text(conflicts, names))
    if graph_type == 'ts-cpdag':
        open_links = _graph_links(graph, lambda m, tau: m == 'o-o')
    elif graph_type == 'ts-pag':
        open_links = _graph_links(
            graph, lambda m, tau: m != '' and 'o' in (m[0], m[2])
            and m not in spec['conflict'])
    else:
        open_links = []
    if open_links:
        marks = sorted({link[3] for link in open_links})
        _note('TG403', n_links=len(open_links), links=open_links,
              marks=", ".join("'%s'" % m for m in marks),
              links_text=_link_text(open_links, names))


# -- decorator ----------------------------------------------------------------

def discovery_run(kind='graph'):
    """Decorator for the run methods of the causal discovery classes.

    The outermost decorated call collects the coded warnings of the run,
    checks the data (TG101, TG102) and returns the results as a
    :class:`CausalDiscoveryResult` with metadata. With kind='graph' it also
    checks the graph (TG2xx, TG4xx). With kind='meta' (bootstrap, sliding
    windows) only metadata are added; with kind=None the results are
    returned unchanged, and nested calls of other run methods are not
    wrapped either. Nested calls return their plain results dictionary.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(obj, *args, **kwargs):
            if _run_state.get() is not None:
                return func(obj, *args, **kwargs)
            state = _RunState()
            token = _run_state.set(state)
            try:
                if kind is None:
                    return func(obj, *args, **kwargs)
                params = _bound_params(func, (obj,) + args, kwargs)
                provenance = _provenance(obj)
                _data_checks(obj)
                results = func(obj, *args, **kwargs)
                if not isinstance(results, dict):
                    return results
                if params is None:
                    params = {}
                result = CausalDiscoveryResult(results)
                result.method = "%s.%s" % (type(obj).__name__, func.__name__)
                result.graph_type = graph_type_of(func.__name__, params)
                graph = results.get('graph')
                N = (graph.shape[0] if isinstance(graph, np.ndarray)
                     else getattr(obj, 'N', None))
                result.var_names = _var_names(obj, N)
                result.settings = _settings(obj, params, results)
                result.provenance = provenance
                if kind == 'graph':
                    _result_checks(obj, result)
            finally:
                _run_state.reset(token)
            result.warnings = list(state.records)
            for attribute in ('results', 'pc_results'):
                if getattr(obj, attribute, None) is results:
                    setattr(obj, attribute, result)
            return result
        return wrapper
    return decorator
