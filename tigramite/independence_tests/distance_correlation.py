"""Distance correlation of two one-dimensional samples, used by GPDC."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

import numpy as np


def _row_sums_abs_diff(x):
    """a_i = sum_j |x_i - x_j| for all i, in O(n log n)."""
    n = len(x)
    order = np.argsort(x, kind='stable')
    xs = x[order]
    csum = np.cumsum(xs)
    idx = np.arange(n)
    # sum_{j<i}(x_i - x_j) + sum_{j>i}(x_j - x_i) in sorted order
    sorted_sums = (xs * idx - (csum - xs)) + ((csum[-1] - csum) - xs * (n - 1 - idx))
    out = np.empty(n)
    out[order] = sorted_sums
    return out


def _sum_abs_diff_products(x, y):
    """sum_{i<j} |x_i - x_j| |y_i - y_j| in O(n log^2 n).

    In x-sorted order, the sum equals sum_{i<j} (x_j - x_i)(y_j - y_i)
    minus twice the same sum over the discordant pairs (y_i > y_j). The
    discordant pairs are collected with a vectorized merge-sort recursion.
    """
    n = len(x)
    order = np.argsort(x, kind='stable')
    xs = x[order]
    ys = y[order]
    # sum_{i<j} (x_j - x_i)(y_j - y_i) = n sum x y - sum x sum y
    total = n * np.dot(xs, ys) - xs.sum() * ys.sum()

    # Dense ranks of y: ties get equal ranks and are never discordant (their
    # contribution is zero anyway).
    yrank = np.unique(ys, return_inverse=True)[1].astype(np.int64)
    weights = np.stack([np.ones(n), xs, ys, xs * ys])
    pos = np.arange(n)
    big = int(yrank.max()) + 2

    discordant = 0.
    block = 1
    while block < n:
        group = pos // (2 * block)
        is_left = (pos % (2 * block)) < block
        left = np.flatnonzero(is_left)
        right = np.flatnonzero(~is_left)
        if right.size:
            # Left elements sorted by (group, y rank), cumulative weights.
            lkeys = group[left] * big + yrank[left]
            lorder = np.argsort(lkeys, kind='stable')
            lkeys = lkeys[lorder]
            cum = np.zeros((4, left.size + 1))
            cum[:, 1:] = np.cumsum(weights[:, left[lorder]], axis=1)
            # For each right element j: left elements of its group with
            # y rank > rank_j.
            g = group[right]
            lo = np.searchsorted(lkeys, g * big + yrank[right], side='right')
            hi = np.searchsorted(lkeys, (g + 1) * big, side='left')
            c, sx, sy, sxy = cum[:, hi] - cum[:, lo]
            xj = xs[right]
            yj = ys[right]
            # sum over discordant i of (x_j - x_i)(y_j - y_i)
            discordant += np.sum(c * xj * yj - xj * sy - yj * sx + sxy)
        block *= 2

    return total - 2. * discordant


def _dcov_sqr_v(x, y, ax=None, ay=None):
    """Biased (V-statistic) squared distance covariance of 1D samples."""
    n = len(x)
    if ax is None:
        ax = _row_sums_abs_diff(x)
    if ay is None:
        ay = _row_sums_abs_diff(y)
    s1 = 2. * _sum_abs_diff_products(x, y) / n**2
    s2 = np.dot(ax, ay) / n**3
    s3 = ax.sum() * ay.sum() / n**4
    return s1 - 2. * s2 + s3


def distance_correlation(x, y):
    """Biased distance correlation of two 1D samples (Szekely et al. 2007).

    Equals ``dcor.distance_correlation(x, y)`` (up to floating point
    rounding), computed in O(n log^2 n) time and O(n) memory without numba.

    Parameters
    ----------
    x, y : array-like
        Samples of equal length n.

    Returns
    -------
    val : float
        Distance correlation in [0, 1]; 0 if x or y is constant.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    ax = _row_sums_abs_diff(x)
    ay = _row_sums_abs_diff(y)
    dcov_xy = _dcov_sqr_v(x, y, ax, ay)
    dvar_x = _dcov_sqr_v(x, x, ax, ax)
    dvar_y = _dcov_sqr_v(y, y, ay, ay)
    denom = dvar_x * dvar_y
    if denom <= 0.:
        return 0.
    return float(np.sqrt(max(dcov_xy, 0.) / np.sqrt(denom)))
