"""Handling of conditional independence tests with too few samples.

A test of X and Y given Z on T samples has T - dim degrees of freedom, where
dim is the number of rows of the test array (X, Y and Z). With fewer than one
degree of freedom the regression of X and Y on Z is saturated and no test is
possible. Every test then returns the p-value nan, which the methods treat as
independence (``nan <= alpha`` is False).

The causal discovery methods collect such untestable tests, return the
affected links in ``results['untestable_links']`` and warn once per run.

The same mechanism counts regressions on data that are too ill-conditioned
for double precision (e.g. variances that differ by many orders of
magnitude). Their scores and p-values are rounding noise; the methods warn
once per run (``PrecisionWarning``).

Tests that return a nan p-value for other reasons (e.g. X is a function of
the conditions) are collected as well and reported once per run (TG301).
"""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

import contextvars
import functools

import numpy as np

# The warning classes live in tigramite.warning_codes; imported here for
# compatibility.
from tigramite.warning_codes import (TooFewSamplesWarning,  # noqa: F401
                                     PrecisionWarning, ROUNDING_DETAIL, _warn)


class _Collector:
    """Untestable tests (X, Y, Z), tests with a nan p-value and the number
    of regressions with residuals at rounding level of the running method."""

    def __init__(self):
        self.tests = []
        self.nan_tests = []
        self.rounding = 0


_collector = contextvars.ContextVar('tigramite_untestable_tests',
                                    default=None)


def too_few_samples(T, dim):
    """True if T samples leave less than one degree of freedom (T - dim < 1)
    for a test of dimension dim."""
    return T - dim < 1


def note_untestable(X, Y, Z):
    """Records an untestable test for the running method, or warns if the
    test was called directly."""
    collector = _collector.get()
    if collector is None:
        _warn('TG104', stacklevel=3)
    else:
        collector.tests.append((list(X), list(Y),
                                list(Z if Z is not None else [])))


def note_nan_test(X, Y, Z):
    """Records a test with a nan p-value (or test statistic) for the
    running method. Outside of a run method nothing is recorded: the caller
    sees the nan."""
    collector = _collector.get()
    if collector is not None:
        collector.nan_tests.append((list(X), list(Y),
                                    list(Z if Z is not None else [])))


# Condition numbers above 1e-2 / eps make least-squares results depend on
# the rounding of the data at the percent level: scores change by about
# eps * kappa / 30 under a relative perturbation of the data of 1e-13.
ILL_CONDITIONED_LEVEL = 1e-2


def ill_conditioned(singular_values, shape=None):
    """True if a matrix with these singular values is too ill-conditioned for
    least squares in double precision: eps * kappa >= 1e-2, with kappa the
    ratio of the largest to the smallest singular value.

    Parameters
    ----------
    singular_values : array
        Singular values, e.g. returned by ``np.linalg.lstsq``.
    shape : tuple, optional (default: None)
        Shape of a regressor matrix solved with ``np.linalg.lstsq`` and
        ``rcond=None``: then only the singular values it keeps count. Exactly
        collinear regressors (e.g. dummy variables) give singular values at
        rounding level, which lstsq drops; the solution is then stable.
    """
    s = np.asarray(singular_values, dtype=float)
    if s.size == 0 or not np.isfinite(s).all() or s[0] <= 0.:
        return False
    eps = np.finfo(float).eps
    if shape is not None:
        s = s[s > eps * max(shape) * s[0]]
    return bool(s[-1] <= eps * s[0] / ILL_CONDITIONED_LEVEL)


def ill_conditioned_regression(singular_values, y, beta, resid, shape):
    """True if the least-squares regression of y on Z is too ill-conditioned
    for double precision: eps * kappa >= 1e-2 for kappa the condition number
    of Z or (a lower bound of) that of [y, Z]. The latter is large if y lies
    almost in the span of Z: with the vector (1, -beta),
    sigma_min([y, Z]) <= |resid| / sqrt(1 + |beta|^2).

    Parameters
    ----------
    singular_values : array
        Singular values of Z returned by ``np.linalg.lstsq``.
    y, beta, resid : arrays
        Regressed variable(s), coefficients and residuals (one column per
        variable for several variables).
    shape : tuple
        Shape of Z.
    """
    if ill_conditioned(singular_values, shape):
        return True
    s = np.asarray(singular_values, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.asarray(beta, dtype=float)
    resid = np.asarray(resid, dtype=float)
    y_norm = np.linalg.norm(y, axis=0)
    resid_norm = np.linalg.norm(resid, axis=0)
    beta_norm = np.linalg.norm(beta, axis=0)
    s_max = np.maximum(s[0] if s.size else 0., y_norm)
    # kappa >= s_max * sqrt(1 + |beta|^2) / |resid|
    bound = np.finfo(float).eps * s_max * np.sqrt(1. + beta_norm ** 2)
    return bool(np.any(resid_norm <= bound / ILL_CONDITIONED_LEVEL))


def note_rounding():
    """Records an ill-conditioned regression for the running method, or
    warns if the test was called directly."""
    collector = _collector.get()
    if collector is None:
        _warn('TG106', stacklevel=3)
    else:
        collector.rounding += 1


def _links_of_tests(tests):
    """Links (i, j, tau) as in p_matrix[i, j, tau] of a list of tests (X, Y,
    Z). Contemporaneous links are given once, with i < j."""
    links = set()
    for X, Y, _ in tests:
        for (i, lag_i) in X:
            for (j, lag_j) in Y:
                tau = int(lag_j) - int(lag_i)
                if tau < 0:
                    i, j, tau = j, i, -tau
                elif tau == 0 and i > j:
                    i, j = j, i
                links.add((int(i), int(j), tau))
    return sorted(links)


def reports_untestable(overwrite=True):
    """Decorator for the run methods of the causal discovery classes.

    Collects the conditional independence tests with too few samples and
    counts the ill-conditioned regressions and the tests with a nan p-value.
    With
    ``overwrite=True`` a returned results dictionary with a 'graph' gets the
    affected links as ``results['untestable_links']`` (a sorted list of
    (i, j, tau) as in ``p_matrix[i, j, tau]``). The outermost decorated call
    warns once for each kind; nested calls pass their findings on.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            outer = _collector.get()
            collector = _Collector()
            token = _collector.set(collector)
            try:
                results = func(self, *args, **kwargs)
            finally:
                _collector.reset(token)
            tests = collector.tests
            links = _links_of_tests(tests)
            if (overwrite and isinstance(results, dict)
                    and 'graph' in results):
                results['untestable_links'] = links
            if outer is not None:
                outer.tests.extend(tests)
                outer.nan_tests.extend(collector.nan_tests)
                outer.rounding += collector.rounding
                return results
            # stacklevel 3: the run methods are also wrapped by
            # tigramite.results.discovery_run
            if collector.rounding:
                _warn('TG105', stacklevel=3,
                      n_regressions=collector.rounding)
            if tests:
                _warn('TG103', stacklevel=3, n_tests=len(tests),
                      links=links, links_text=_short(links))
            if collector.nan_tests:
                nan_links = _links_of_tests(collector.nan_tests)
                _warn('TG301', stacklevel=3,
                      n_tests=len(collector.nan_tests), links=nan_links,
                      links_text=_short(nan_links))
            return results
        return wrapper
    return decorator


def _short(links, n=10):
    if len(links) <= n:
        return str(links)
    return str(links[:n])[:-1] + ', ... (%d in total)]' % len(links)
