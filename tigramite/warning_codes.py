"""Coded warnings of Tigramite.

Every warning that Tigramite issues through :func:`_warn` carries a stable
code such as ``TG201``. The message starts with the code in brackets, so
both filters work::

    import warnings
    from tigramite.warning_codes import ParameterWarning
    warnings.filterwarnings("error", message=r"\\[TG201\\]")
    warnings.filterwarnings("ignore", category=ParameterWarning)

The warning object has the attributes ``code``, ``remedy`` and ``context``
(the values that triggered it, e.g. the affected links).

The causal discovery methods also collect the coded warnings of a run in
``results.warnings`` (see :class:`tigramite.results.CausalDiscoveryResult`).
Some codes (TG4xx) are only recorded there and not issued as warnings: they
help to read the graph but do not indicate a problem.

Codes are stable and never reused. A retired code stays in the registry,
marked as retired.

Limitation: warnings raised inside joblib worker processes (e.g. the
bootstrap samples of ``run_bootstrap_of`` or CI tests with ``n_jobs > 1``)
are issued there but not collected in ``results.warnings``.
"""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

import contextlib
import contextvars
import string
import warnings
from collections import namedtuple


class TigramiteWarning(UserWarning):
    """Base class of the coded warnings of Tigramite.

    Attributes
    ----------
    code : str or None
        Code of the warning, e.g. 'TG201'.
    remedy : str or None
        What to do about it.
    context : dict
        Values that triggered the warning.
    """
    code = None
    remedy = None
    context = None


class DataWarning(TigramiteWarning):
    """Problems of the data (codes TG1xx)."""


class ParameterWarning(TigramiteWarning):
    """Parameter choices that may limit the result (codes TG2xx)."""


class AssumptionWarning(TigramiteWarning):
    """Indications that test assumptions are violated (codes TG3xx)."""


class InterpretationWarning(TigramiteWarning):
    """Hints for reading the result (codes TG4xx). Only recorded in
    ``results.warnings``, not issued as warnings."""


class TigramiteDeprecationWarning(TigramiteWarning, DeprecationWarning):
    """Deprecated functions and arguments (codes TG9xx). Also a
    ``DeprecationWarning``, so existing filters keep working."""


class TooFewSamplesWarning(DataWarning):
    """Warning for tests and fits with fewer samples than needed."""


class PrecisionWarning(DataWarning):
    """Warning for regressions on data too ill-conditioned for double
    precision."""


WarningCode = namedtuple('WarningCode', ['category', 'template', 'remedy',
                                         'docs_anchor', 'retired'])


ROUNDING_DETAIL = (
    "the data are too ill-conditioned (e.g. variances that differ by many "
    "orders of magnitude, as along chains of strongly persistent processes), "
    "or a variable is an exact function of the conditions (e.g. a temporal "
    "context given the time dummies of J-PCMCI+). Scores and p-values of "
    "such regressions are rounding noise, and results can change with the "
    "memory layout or the last digits of the data.")

_ROUNDING_REMEDY = (
    "Check the scaling of the data and exact relations between variables, "
    "e.g. drop variables that are functions of others.")

_FEW_SAMPLES_REMEDY = ("Reduce tau_max or the conditioning set sizes, or "
                       "use more samples.")


def _code(category, template, remedy, retired=False):
    return WarningCode(category, template, remedy, None, retired)


# Registry: code -> (category, message template, remedy, docs anchor,
# retired). Templates and remedies are formatted with the context of the
# warning. Codes are never reused.
REGISTRY = {
    'TG101': _code(
        DataWarning,
        "Constant variable(s) {names}: their values do not vary within the "
        "data (excluding missing and masked samples). Tests with them as X "
        "or Y return p = 1 and they are removed from conditioning sets.",
        "Drop the variable(s) or check the preprocessing."),
    'TG102': _code(
        DataWarning,
        "Infinite values in variable(s) {names}. Tests involving them give "
        "nan or meaningless statistics, or fail with an error.",
        "Replace them, e.g. by missing values with missing_flag, or clean "
        "the data."),
    'TG103': _code(
        TooFewSamplesWarning,
        "{n_tests} conditional independence tests had too few samples for "
        "their conditioning sets (fewer than one degree of freedom). Their "
        "p-values are nan and they counted as independent, i.e., the links "
        "were removed. Affected links (i, j, tau): {links_text}.",
        _FEW_SAMPLES_REMEDY),
    'TG104': _code(
        TooFewSamplesWarning,
        "Too few samples for a conditional independence test: the number of "
        "samples does not exceed the dimension of X, Y and Z. The p-value is "
        "nan and the test counts as independent.",
        "Use more samples or a smaller conditioning set."),
    'TG105': _code(
        PrecisionWarning,
        "{n_regressions} regressions of the conditional independence tests "
        "or model selection scores were too ill-conditioned for double "
        "precision: " + ROUNDING_DETAIL,
        _ROUNDING_REMEDY),
    'TG106': _code(
        PrecisionWarning,
        "Regression on data too ill-conditioned for double precision: "
        + ROUNDING_DETAIL,
        _ROUNDING_REMEDY),
    'TG107': _code(
        PrecisionWarning,
        "TS-BOSS: the data window (condition number {condition:.1e}) is too "
        "ill-conditioned for double precision: " + ROUNDING_DETAIL,
        _ROUNDING_REMEDY),
    'TG108': _code(
        TooFewSamplesWarning,
        "The regression has {n_regressors} regressors and only {n_samples} "
        "samples (fewer than one degree of freedom). An unregularised "
        "estimator such as LinearRegression then fits the data exactly and "
        "the estimates are not meaningful.",
        "Use more samples, a smaller adjustment set or a regularised "
        "estimator."),
    'TG109': _code(
        TooFewSamplesWarning,
        "In {n_untestable} of {boot_samples} bootstrap samples, some "
        "conditional independence tests had too few samples for their "
        "conditioning sets; they counted as independent. See "
        "boot_results['untestable_links'].",
        _FEW_SAMPLES_REMEDY),
    'TG201': _code(
        ParameterWarning,
        "Adjacencies at the largest lag tau_max={tau_max} ({n_links}): "
        "{links_text}. Links at larger lags may be missing.",
        "Increase tau_max (see get_lagged_dependencies), unless the largest "
        "lag of the process is known to be tau_max."),
    'TG202': _code(
        ParameterWarning,
        "The pc_alpha optimization selected pc_alpha={optimal_alpha}, the "
        "{edge} value of the grid {grid} (checked for grids of at least "
        "three values).",
        "Widen the pc_alpha grid beyond this value."),
    'TG203': _code(
        ParameterWarning,
        "With significance='fixed_thres' all orientation conflicts tie "
        "under conflict_resolution='automatic', so conflicts remain 'x-x' "
        "as with conflict_resolution=True ({n_links}): {links_text}.",
        "This is expected for fixed thresholds. For automatic conflict "
        "resolution use a test with p-values (significance='analytic' or "
        "'shuffle_test')."),
    'TG301': _code(
        AssumptionWarning,
        "Conditional independence tests returned a nan p-value or test "
        "statistic ({n_tests} tests), e.g. because X or Y is (numerically) a "
        "function of the conditions. They counted as independent. Affected "
        "links (i, j, tau): {links_text}.",
        "Check for deterministic relations or near-duplicate variables."),
    'TG401': _code(
        InterpretationWarning,
        "Contemporaneous adjacencies 'o-o' ({n_links}): PCMCI-type methods "
        "do not orient contemporaneous links ('o-o' means that both directed "
        "tests were significant): {links_text}.",
        "Read them as unoriented adjacencies. PCMCIplus orients "
        "contemporaneous links."),
    'TG402': _code(
        InterpretationWarning,
        "Links with conflicting orientations ('x' marks, {n_links}): "
        "{links_text}.",
        "The adjacency is supported, the orientation is not. See the "
        "conflict_resolution parameter."),
    'TG403': _code(
        InterpretationWarning,
        "Links that are not fully oriented ({marks}; {n_links}): "
        "{links_text}.",
        "These marks are not causal directions: 'o-o' in a CPDAG means that "
        "both orientations occur among Markov equivalent graphs, an 'o' mark "
        "in a PAG means that the mark is not determined."),
    'TG901': _code(
        TigramiteDeprecationWarning,
        "{old} is deprecated since Tigramite 6.0 and will be removed in a "
        "future release.",
        "Use {new} instead."),
}

REGISTRY = {code: entry._replace(docs_anchor='warning_codes.html#'
                                 + code.lower())
            for code, entry in REGISTRY.items()}


def template_fields(code):
    """Names of the context values that the template and remedy of a code
    use."""
    entry = REGISTRY[code]
    fields = set()
    for text in (entry.template, entry.remedy):
        for _, name, _, _ in string.Formatter().parse(text):
            if name:
                fields.add(name)
    return fields


class _RunState:
    """Coded warnings recorded during one causal discovery run."""

    def __init__(self):
        self.records = []


_run_state = contextvars.ContextVar('tigramite_run_state', default=None)


@contextlib.contextmanager
def nested_run():
    """Marks the enclosed calls of causal discovery methods as nested: they
    return their plain results dictionary and run no checks. Used for the
    inner runs of methods built on other methods (e.g. bootstrap samples in
    worker processes)."""
    if _run_state.get() is not None:
        yield
        return
    token = _run_state.set(_RunState())
    try:
        yield
    finally:
        _run_state.reset(token)


def _format(code, context):
    entry = REGISTRY[code]
    text = entry.template.format(**context)
    remedy = entry.remedy.format(**context)
    message = "[%s] %s Remedy: %s" % (code, text, remedy)
    return entry, message, remedy


def _record(code, entry, message, remedy, context):
    state = _run_state.get()
    if state is not None:
        state.records.append({'code': code,
                              'category': entry.category.__name__,
                              'message': message,
                              'remedy': remedy,
                              'context': dict(context)})


def _warn(code, stacklevel=1, **context):
    """Issues the coded warning ``code`` and records it for the running
    causal discovery method.

    Parameters
    ----------
    code : str
        Code from :data:`REGISTRY`.
    stacklevel : int, optional (default: 1)
        As for ``warnings.warn`` called at the place of ``_warn``.
    **context
        Values for the template and the remedy of the code.
    """
    entry, message, remedy = _format(code, context)
    _record(code, entry, message, remedy, context)
    warning = entry.category(message)
    warning.code = code
    warning.remedy = remedy
    warning.context = dict(context)
    warnings.warn(warning, stacklevel=stacklevel + 1)


def _note(code, **context):
    """Records the coded hint ``code`` for the running causal discovery
    method without issuing a warning (codes TG4xx)."""
    entry, message, remedy = _format(code, context)
    _record(code, entry, message, remedy, context)


def codes_markdown():
    """Markdown page that lists all codes (docs/warning_codes.md)."""
    lines = ["# Warning codes", "",
             "Generated from `tigramite/warning_codes.py`; do not edit.", "",
             "Tigramite's warnings start with a code in brackets, e.g. "
             "`[TG201]`. Filter them by code or by category:", "",
             "```python",
             "import warnings",
             "from tigramite.warning_codes import ParameterWarning",
             "warnings.filterwarnings('error', message=r'\\[TG201\\]')",
             "warnings.filterwarnings('ignore', category=ParameterWarning)",
             "```", "",
             "The causal discovery methods also return the coded warnings of "
             "a run in `results.warnings`. The TG4xx codes are only recorded "
             "there: they are hints for reading the graph. Warnings raised "
             "in joblib worker processes (bootstrap samples, CI tests with "
             "`n_jobs > 1`) are not collected.", "",
             "Codes are stable and never reused.", ""]
    for code, entry in REGISTRY.items():
        lines += ["(%s)=" % code.lower(),
                  "## %s%s" % (code, " (retired)" if entry.retired else ""),
                  "",
                  "Category: `%s`" % entry.category.__name__, "",
                  "Message: " + entry.template, "",
                  "Remedy: " + entry.remedy, ""]
    return "\n".join(lines)
