"""Tigramite causal discovery for time series: simple interface to GLDF."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0
#
# One function to run GLDF (Rabel and Runge, 2025,
# https://arxiv.org/abs/2511.21537) with tigramite's discovery methods on
# time series, ordered samples, spatial grids and spatiotemporal data, with
# missing values and masks. It assembles the configuration classes of the
# module frontend and adds block patterns for spatiotemporal data and
# ordering keys (following Appendix B.1 of the paper).

from dataclasses import dataclass, field
from math import ceil, floor, prod

import numpy as np

from . import data_management, hccd
from .bridges import tigramite as bridge
from .data_management import BlockView, CIT_DataPatterned, IManageData
from .frontend import ConfigureHCCD, Result
from .hyperparams import (Hyperparams_HomogeneityBinomial_ParCorr,
                          Hyperparams_WeakInterval_ParCorr)

TIME_SERIES_METHODS = ("pcmci", "pcmciplus", "lpcmci")
NON_TIME_SERIES_METHODS = ("pc", "fci")
_RESERVED_KWARGS = ("tau_max", "pc_alpha", "alpha_level")
_HOMOGENEITY_KEYS = {"alpha": "alpha_error_control", "block_size": "block_size",
                     "quantile": "quantile", "min_block_count": "min_block_count"}
_WEAK_REGIME_KEYS = {"alpha": "alpha", "block_size": "block_size", "cutoff": "cutoff"}


# ------------------------------------------------------------------ patterns

def _place(values, data_configuration, index_length):
    """Put values given on the index grid of the samples into an array of
    the data shape. The samples of a time series start after the first
    ``data_configuration[0] - index_length`` time steps (the lags); values
    that cover fewer samples than the index grid leave NaN at the end."""
    out = np.full(tuple(data_configuration), np.nan)
    offset = data_configuration[0] - index_length
    region = (slice(offset, offset + values.shape[0]),) + tuple(
        slice(0, n) for n in values.shape[1:])
    out[region] = values
    return out


class _TimePattern(data_management.CIT_DataPatterned_PersistentInTime):
    """The reference pattern for one time axis, with values put back on the
    time axis of the data."""

    @staticmethod
    def reproject_blocks(value_per_block, block_configuration, data_configuration):
        values = np.asarray(value_per_block, dtype=float).repeat(block_configuration.block_size())
        return _place(values, data_configuration,
                      block_configuration.pattern_provider.x_data.shape[0])


class _SquarePattern(data_management.CIT_DataPatterned_PesistentInSpace):
    """The reference pattern for a spatial grid (squares), with values put
    back on the full grid."""

    @staticmethod
    def reproject_blocks(value_per_block, block_configuration, data_configuration):
        values = data_management.CIT_DataPatterned_PesistentInSpace.reproject_blocks(
            value_per_block, block_configuration, data_configuration)
        return _place(values, data_configuration, data_configuration[0])


class _BoxPatternedData(CIT_DataPatterned):
    """Patterned data whose blocks are boxes on the index grid of the
    samples (time and/or space axes); see :class:`BoxPattern`."""

    def __init__(self, pattern, x_data, y_data, z_data, cache_id):
        super().__init__(x_data=x_data, y_data=y_data, z_data=z_data,
                         cache_id=cache_id)
        self.pattern = pattern

    def clone_from_data(self, X, Y, Z=None):
        return _BoxPatternedData(self.pattern, X, Y, Z, cache_id=None)

    def view_blocks(self, block_size: int, shape=None) -> BlockView:
        index_shape = self.x_data.shape
        if shape is None:
            shape = self.pattern.block_shape(index_shape, block_size)
        counts = [n // s for n, s in zip(index_shape, shape)]

        def blocks(data, extra=()):
            data = data[tuple(slice(0, c * s) for c, s in zip(counts, shape))]
            split = []
            for c, s in zip(counts, shape):
                split += [c, s]
            data = data.reshape(tuple(split) + extra)
            k = len(shape)
            order = [2 * i for i in range(k)] + [2 * i + 1 for i in range(k)]
            order += list(range(2 * k, 2 * k + len(extra)))
            return data.transpose(order).reshape((prod(counts), prod(shape)) + extra)

        view = BlockView(
            pattern_provider=self,
            cache_id=None if self.cache_id is None else (*self.cache_id, shape),
            x_blocks=blocks(self.x_data), y_blocks=blocks(self.y_data),
            z_blocks=blocks(self.z_data, (self.z_dim(),)) if self.z_dim() > 0 else None)
        view.block_shape = shape
        view.block_counts = counts
        return view

    def view_blocks_match(self, other: BlockView) -> BlockView:
        # the same box shape (requesting the size of a box may give another shape)
        return self.view_blocks(other.block_size(), shape=getattr(other, "block_shape", None))

    def get_actual_block_format(self, requested_size: int) -> tuple:
        return self.pattern.block_shape(self.x_data.shape, requested_size)


class BoxPattern:
    """Pattern with box-shaped blocks on the index grid of the samples
    (Def. 5.4 of Rabel and Runge; products of patterns, Appendix B.1).

    Parameters
    ----------
    aspect : tuple
        One entry per index axis of the samples (e.g. time, height, width).
        A positive number makes the axis a blocked axis; the blocks have
        about these relative side lengths along the blocked axes (e.g.
        ``(1, 2)`` for rectangles twice as wide as high). None puts the
        whole axis into every block (e.g. all grid cells for contexts that
        change only in time).
    time_length : int, optional (default: None)
        For time series: the number of time steps of the data.
    time_offset : int, optional (default: 0)
        For time series: 2 * tau_max. The blocks of every test start at this
        time step, so that the blocks of different tests (with different
        maximal lags) coincide.
    """

    def __init__(self, aspect, time_length=None, time_offset=0):
        self.aspect = tuple(aspect)
        if all(a is None for a in self.aspect):
            raise ValueError("At least one axis must be blocked.")
        self.time_length = time_length
        self.time_offset = time_offset

    def __call__(self, x_data, y_data, z_data, cache_id):
        if x_data.ndim != len(self.aspect):
            raise ValueError("The pattern has %d axes, the samples have %d."
                             % (len(self.aspect), x_data.ndim))
        if self.time_length is not None:
            # the samples start at time max_lag; drop those before time_offset
            trim = self.time_offset - (self.time_length - x_data.shape[0])
            x_data, y_data = x_data[trim:], y_data[trim:]
            z_data = z_data[trim:] if z_data is not None else None
        return _BoxPatternedData(self, x_data, y_data, z_data, cache_id)

    def samples_per_block(self, index_shape, sides):
        """Samples in a block with the given side lengths along the
        blocked axes (whole axes included).

        Parameters
        ----------
        index_shape : tuple
            Shape of the index grid of the samples.
        sides : tuple
            Side lengths along the blocked axes.
        """
        full = prod(n for n, a in zip(index_shape, self.aspect) if a is None)
        return int(prod(sides) * full)

    def block_shape(self, index_shape, requested_size):
        """Shape of the blocks with at least ``requested_size`` samples
        (fewer only if an axis is too short).

        Parameters
        ----------
        index_shape : tuple
            Shape of the index grid of the samples.
        requested_size : int
            Requested number of samples per block.
        """
        blocked = [i for i, a in enumerate(self.aspect) if a is not None]
        full = prod(index_shape[i] for i in range(len(index_shape)) if i not in blocked)
        need = max(1, ceil(requested_size / full))
        weights = [float(self.aspect[i]) for i in blocked]
        scale = (need / prod(weights)) ** (1.0 / len(blocked))
        sides = [min(index_shape[i], max(1, floor(w * scale + 1e-9)))
                 for i, w in zip(blocked, weights)]
        while prod(sides) < need:
            growable = [j for j, i in enumerate(blocked) if sides[j] < index_shape[i]]
            if not growable:
                break
            j = min(growable, key=lambda j: sides[j] / weights[j])
            sides[j] += 1
        shape = list(index_shape)
        for j, i in enumerate(blocked):
            shape[i] = sides[j]
        return tuple(shape)

    def reproject_blocks(self, value_per_block, block_configuration, data_configuration):
        """Values per block on the index grid of the data (NaN where no
        block is).

        Parameters
        ----------
        value_per_block : array
            One value per block.
        block_configuration : BlockView
            The blocks.
        data_configuration : tuple
            Shape of the data without the variable axis.
        """
        shape = block_configuration.block_shape
        counts = block_configuration.block_counts
        values = np.asarray(value_per_block, dtype=float).reshape(counts)
        for axis, s in enumerate(shape):
            values = values.repeat(s, axis=axis)
        return _place(values, data_configuration,
                      block_configuration.pattern_provider.x_data.shape[0])


class _KeyPatternedData(CIT_DataPatterned):
    """Samples sorted by an ordering key; blocks are intervals of the sorted
    samples (see :class:`KeyPattern`)."""

    def __init__(self, pattern, x_data, y_data, z_data, cache_id, order=None,
                 index_shape=None):
        super().__init__(x_data=x_data, y_data=y_data, z_data=z_data,
                         cache_id=cache_id)
        self.pattern = pattern
        self.order = order
        self.index_shape = index_shape

    def clone_from_data(self, X, Y, Z=None):
        return _KeyPatternedData(self.pattern, X, Y, Z, None, self.order,
                                 self.index_shape)

    def view_blocks(self, block_size: int) -> BlockView:
        count = self.x_data.size // block_size
        n_used = count * block_size
        return BlockView(
            pattern_provider=self,
            cache_id=None if self.cache_id is None else (*self.cache_id, block_size),
            x_blocks=self.x_data[:n_used].reshape((count, block_size)),
            y_blocks=self.y_data[:n_used].reshape((count, block_size)),
            z_blocks=self.z_data[:n_used].reshape((count, block_size, -1))
            if self.z_dim() > 0 else None)

    @staticmethod
    def get_actual_block_format(requested_size: int) -> int:
        return requested_size


class KeyPattern:
    """Pattern given by an ordering key per sample. Samples with similar
    keys are assumed to be in the same context; blocks are intervals of the
    samples sorted by the key (ties keep the original order). Missing
    samples are left out. Appendix B.1 of Rabel and Runge describes this
    for an exogenous quantity, rank-transformed; other examples are the
    phase of a cycle or the position along a space-filling curve
    (:func:`hilbert_order`).

    Parameters
    ----------
    key : array
        One value per sample, with the shape of the data without the
        variable axis (e.g. (T,) or (T, H, W)).
    valid : array of bool, optional (default: None)
        Samples without missing values, with the shape of ``key``.
    """

    def __init__(self, key, valid=None):
        self.key = np.asarray(key)
        self.valid = valid

    def __call__(self, x_data, y_data, z_data, cache_id):
        index_shape = x_data.shape
        offset = self.key.shape[0] - index_shape[0]
        key = self.key[offset:]
        if key.shape != index_shape:
            raise ValueError("The ordering key has shape %s, the samples %s."
                             % (self.key.shape, index_shape))
        if self.valid is None:
            order = np.argsort(key.ravel(), kind="stable")
        else:
            samples = np.flatnonzero(self.valid[offset:].ravel())
            order = samples[np.argsort(key.ravel()[samples], kind="stable")]
        z_sorted = None
        if z_data is not None:
            z_sorted = z_data.reshape(-1, z_data.shape[-1])[order]
        return _KeyPatternedData(self, x_data.ravel()[order], y_data.ravel()[order],
                                 z_sorted, cache_id, order, index_shape)

    @staticmethod
    def reproject_blocks(value_per_block, block_configuration, data_configuration):
        """Values per block in the original order of the samples (NaN for
        samples in no block).

        Parameters
        ----------
        value_per_block : array
            One value per block.
        block_configuration : BlockView
            The blocks.
        data_configuration : tuple
            Shape of the data without the variable axis.
        """
        provider = block_configuration.pattern_provider
        b = block_configuration.block_size()
        values = np.full(prod(provider.index_shape), np.nan)
        n_used = b * block_configuration.block_count()
        values[provider.order[:n_used]] = np.asarray(value_per_block, dtype=float).repeat(b)
        return _place(values.reshape(provider.index_shape), data_configuration,
                      provider.index_shape[0])


def hilbert_order(coords, bits=16):
    """Position of locations along a Hilbert curve, as an ordering key for
    scattered locations (e.g. stations) or irregular regions.

    Locations that are close along the curve are close in space, so
    intervals of this order are spatially compact groups. With
    ``pattern=hilbert_order(coords)`` the blocks of :func:`run_gldf` are
    such groups. Both axes are scaled by the same factor, so distances keep
    their proportions; project geographic coordinates before (e.g. to
    kilometres).

    Parameters
    ----------
    coords : array of shape (S, 2)
        Two-dimensional coordinates of S locations.
    bits : int, optional (default: 16)
        Resolution of the curve (2**bits cells along the longer axis).

    Returns
    -------
    order : array of int, shape (S,)
        Rank of each location along the curve (0 ... S - 1).
    """
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape (S, 2).")
    n = 2 ** bits
    low = coords.min(axis=0)
    span = float((coords.max(axis=0) - low).max())
    span = span if span > 0 else 1.0
    grid = np.round((coords - low) / span * (n - 1)).astype(np.int64)
    d = _hilbert_index(grid[:, 0], grid[:, 1], n)
    return np.argsort(np.argsort(d, kind="stable"), kind="stable")


def _hilbert_index(x, y, n):
    """Index along the Hilbert curve of integer points (x, y) in [0, n)^2,
    n a power of two."""
    x, y = np.array(x, dtype=np.int64), np.array(y, dtype=np.int64)
    d = np.zeros(x.shape, dtype=np.int64)
    s = n // 2
    while s > 0:
        rx = (x & s) > 0
        ry = (y & s) > 0
        d += s * s * ((3 * rx.astype(np.int64)) ^ ry.astype(np.int64))
        # rotate the quadrant
        flip = (~ry) & rx
        x = np.where(flip, n - 1 - x, x)
        y = np.where(flip, n - 1 - y, y)
        swap = ~ry
        x, y = np.where(swap, y, x), np.where(swap, x, y)
        s //= 2
    return d


def _box_order_key(data_index_shape, shape, time_axis):
    """Ordering key that visits boxes of the given shape one after the
    other: boxes in time order (if there is a time axis), then along a
    Hilbert curve in space; within a box in time order, then in grid order.
    Used for gridded data with missing values: blocks of consecutive valid
    samples then stay inside a box or continue in a neighbouring box."""
    grids = np.meshgrid(*[np.arange(n) for n in data_index_shape], indexing="ij")
    box = [g // s for g, s in zip(grids, shape)]
    within = [g % s for g, s in zip(grids, shape)]
    space = list(range(1, len(data_index_shape))) if time_axis else list(range(len(data_index_shape)))
    zeros = np.zeros(data_index_shape, dtype=np.int64)
    time_box = box[0] if time_axis else zeros
    time_within = within[0] if time_axis else zeros
    if len(space) == 2:
        n = 1
        while n < max(box[space[0]].max(), box[space[1]].max()) + 1:
            n *= 2
        space_box = _hilbert_index(box[space[0]], box[space[1]], n)
    elif len(space) == 1:
        space_box = box[space[0]]
    else:
        space_box = zeros
    if space:
        space_within = np.ravel_multi_index(tuple(within[a] for a in space),
                                            tuple(shape[a] for a in space))
    else:
        space_within = zeros
    # np.lexsort sorts by the last key first
    order = np.lexsort((space_within.ravel(), time_within.ravel(),
                        space_box.ravel(), time_box.ravel()))
    key = np.empty(order.size, dtype=np.int64)
    key[order] = np.arange(order.size)
    return key.reshape(data_index_shape)


# -------------------------------------------------------------- data manager

class _DataManagerSpatioTemporal(IManageData):
    """Data manager for time series on a grid, data of shape (T, ..., N):
    lags are taken along the first axis in every grid cell."""

    def __init__(self, data, pattern):
        self._data = np.array(data, dtype=float)
        self._data.flags["WRITEABLE"] = False
        self.pattern = pattern

    def _lagged(self, var, lag, max_lag):
        T = self._data.shape[0]
        return self._data[max_lag + lag:T + lag, ..., var]

    def get_patterned_data(self, ci):
        max_lag = ci.max_abs_timelag()
        x_var, x_lag = ci.idx_x
        y_var, y_lag = ci.idx_y
        data_x = self._lagged(x_var, x_lag, max_lag)
        data_y = self._lagged(y_var, y_lag, max_lag)
        data_z = None
        if ci.z_dim() > 0:
            data_z = np.stack([self._lagged(v, lag, max_lag) for v, lag in ci.idx_list_z], axis=-1)
        return self.pattern(x_data=data_x, y_data=data_y, z_data=data_z, cache_id=(self, ci))

    def number_of_variables(self) -> int:
        return self._data.shape[-1]

    def total_sample_size(self) -> int:
        return int(np.prod(self._data.shape[:-1]))

    def time_length(self) -> int:
        """Number of time steps (sets the size of the discovery classes)."""
        return self._data.shape[0]


# ------------------------------------------------------------- data loading

def _load(data, mask):
    """Data as float array with NaN for missing and masked values, and the
    variable names of a DataFrame (None for arrays)."""
    from tigramite.data_processing import DataFrame
    names = None
    if isinstance(data, DataFrame):
        if len(data.values) != 1:
            raise ValueError("GLDF needs a single dataset, the DataFrame contains %d."
                             % len(data.values))
        if data.vector_vars is not None and any(len(v) != 1 for v in data.vector_vars.values()):
            raise ValueError("GLDF does not support vector variables.")
        key = list(data.values.keys())[0]
        array = np.array(data.values[key], dtype=float)
        if data.mask is not None:
            if mask is not None:
                raise ValueError("Give the mask either in the DataFrame or as argument.")
            mask = data.mask[key]
        names = list(data.var_names)
    else:
        array = np.array(data, dtype=float)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != array.shape:
            raise ValueError("The mask must have the shape of the data, %s." % (array.shape,))
        array[mask] = np.nan
    return array, names


def _validity(array, is_timeseries, tau_max):
    """Samples without missing values: for time series all variables at all
    lags up to 2 * tau_max (the MCI tests condition on the lagged parents
    of lagged variables), otherwise all variables. Returns (valid, whether
    values are missing)."""
    finite = np.all(np.isfinite(array), axis=-1)
    if not is_timeseries:
        return finite, not finite.all()
    T = finite.shape[0]
    window_length = 2 * tau_max
    valid = np.zeros_like(finite)
    window = finite[window_length:].copy()
    for lag in range(1, window_length + 1):
        window &= finite[window_length - lag:T - lag]
    valid[window_length:] = window
    return valid, not window.all()


# -------------------------------------------------------- pattern resolution

def _index_axes(index_ndim, is_timeseries):
    """The 'time' axis and the 'space' axes of the samples."""
    if is_timeseries or index_ndim != 2:
        return {"time": [0], "space": list(range(1, index_ndim))}
    return {"time": [], "space": [0, 1]}


def _resolve_pattern(pattern, data_index_shape, index_shape, is_timeseries, block_shape,
                     valid=None, tau_max=0, base_block_size=30):
    """Pattern for the data manager, whether the spatiotemporal data manager
    is needed, and the samples per block implied by ``block_shape`` (or
    None). ``data_index_shape`` is the shape of the data without the
    variable axis, ``index_shape`` the same for the samples of the tests
    (time series start at 2 * tau_max). ``valid`` marks the samples without
    missing values (None if nothing is missing)."""
    index_ndim = len(index_shape)
    spatiotemporal = is_timeseries and index_ndim > 1
    if isinstance(pattern, str):
        axes = _index_axes(index_ndim, is_timeseries)
        if pattern == "time":
            blocked = axes["time"]
        elif pattern == "space":
            blocked = axes["space"]
        elif pattern == "space-time":
            blocked = axes["time"] + axes["space"]
            if not axes["time"] or not axes["space"]:
                blocked = []
        else:
            raise ValueError("pattern must be 'time', 'space', 'space-time', an "
                             "ordering key or a pattern class, not %r." % pattern)
        if not blocked:
            raise ValueError("pattern=%r does not fit data with index shape %s. "
                             "Time series methods: (T, N) for 'time'; (T, S, N) or "
                             "(T, H, W, N) for all patterns. Methods without lags: "
                             "(n, N) for 'time', (H, W, N) for 'space', (T, H, W, N) "
                             "for all patterns." % (pattern, tuple(data_index_shape)))
        if block_shape is None:
            shape = None
        else:
            shape = (block_shape,) if np.isscalar(block_shape) else tuple(block_shape)
            if len(shape) != len(blocked) or any(int(s) < 1 for s in shape):
                raise ValueError("block_shape for pattern=%r needs %d positive entries "
                                 "(blocked axes %s of the index shape %s)."
                                 % (pattern, len(blocked), blocked, tuple(data_index_shape)))
        aspect = [None] * index_ndim
        for j, i in enumerate(blocked):
            aspect[i] = 1.0 if shape is None else int(shape[j])
        size = None if shape is None else BoxPattern(aspect).samples_per_block(index_shape, shape)
        if valid is not None:
            if pattern == "time" or index_ndim == 1:
                # consecutive valid samples in time order (cells in grid order)
                key = np.arange(prod(data_index_shape)).reshape(data_index_shape)
            else:
                # boxes visited one after the other; blocks of consecutive valid samples
                box_shape = BoxPattern(aspect).block_shape(
                    data_index_shape, size if size is not None else base_block_size)
                key = _box_order_key(data_index_shape, box_shape, time_axis=bool(axes["time"]))
            return KeyPattern(key, valid), spatiotemporal, size
        if shape is None:
            # the reference implementation for (T, N), (n, N) and (H, W, N)
            if pattern == "time" and index_ndim == 1:
                return _TimePattern, False, None
            if pattern == "space" and index_ndim == 2 and not is_timeseries:
                return _SquarePattern, False, None
        if is_timeseries:
            return (BoxPattern(aspect, time_length=data_index_shape[0], time_offset=2 * tau_max),
                    spatiotemporal, size)
        return BoxPattern(aspect), spatiotemporal, size
    if isinstance(pattern, (np.ndarray, list)):
        key = KeyPattern(pattern, valid)
        if key.key.shape != tuple(data_index_shape):
            raise ValueError("An ordering key needs the shape of the data without "
                             "the variable axis, %s, not %s."
                             % (tuple(data_index_shape), key.key.shape))
        if block_shape is not None and not np.isscalar(block_shape):
            raise ValueError("With an ordering key, block_shape is a single number.")
        return key, spatiotemporal, None if block_shape is None else int(block_shape)
    if not hasattr(pattern, "reproject_blocks"):
        raise ValueError("A pattern class needs a method reproject_blocks, see "
                         "the GLDF tutorial.")
    if valid is not None:
        raise ValueError("Missing or masked values need pattern 'time', 'space', "
                         "'space-time' or an ordering key.")
    if block_shape is not None:
        raise ValueError("block_shape is not available for pattern classes; use block_size.")
    return pattern, spatiotemporal, None


def _shapes(data_shape, method, tau_max):
    """Shape of the data without the variable axis, and of the samples of
    the tests (time series start at 2 * tau_max)."""
    if len(data_shape) < 2:
        raise ValueError("Data must have the variables in the last axis.")
    data_index_shape = tuple(data_shape[:-1])
    index_shape = list(data_index_shape)
    if method in TIME_SERIES_METHODS:
        if len(data_shape) > 4:
            raise ValueError("Time series data must have shape (T, N), (T, S, N) "
                             "or (T, H, W, N).")
        index_shape[0] -= 2 * tau_max
        if index_shape[0] < 2:
            raise ValueError("The time axis is too short for tau_max=%d." % tau_max)
    return data_index_shape, tuple(index_shape)


def _test_kwargs(kwargs, allowed, name):
    kwargs = dict(kwargs or {})
    unknown = sorted(set(kwargs) - set(allowed))
    if unknown:
        raise ValueError("%s: unknown keys %s; allowed are %s."
                         % (name, ", ".join(unknown), ", ".join(sorted(allowed))))
    return {allowed[k]: v for k, v in kwargs.items()}


def _hyperparams(block_size, regimes_are_large, homogeneity_kwargs, weak_kwargs):
    homogeneity_args = dict(regimes_are_large=regimes_are_large, block_size=block_size)
    homogeneity_args.update(homogeneity_kwargs)
    weak_args = dict(regimes_are_large=regimes_are_large, block_size=block_size)
    weak_args.update(weak_kwargs)
    return (Hyperparams_HomogeneityBinomial_ParCorr(**homogeneity_args),
            Hyperparams_WeakInterval_ParCorr(**weak_args))


def _block_sizes(index_shape, patt, n_samples, dim_z, block_size, regimes_are_large,
                 homogeneity_kwargs, weak_kwargs):
    homogeneity, weak = _hyperparams(block_size, regimes_are_large, homogeneity_kwargs, weak_kwargs)
    b_hom = homogeneity.get_opt_blocksize(n_samples, dim_z)
    b_weak = weak.get_opt_blocksize(n_samples, dim_z)

    def describe(b):
        if isinstance(patt, BoxPattern):
            s = patt.block_shape(index_shape, b)
        elif isinstance(patt, type) and issubclass(patt, data_management.CIT_DataPatterned_PesistentInSpace):
            s = patt.get_actual_block_format(b)
        elif isinstance(patt, KeyPattern) or (
                isinstance(patt, type) and issubclass(patt, data_management.CIT_DataPatterned_PersistentInTime)):
            return b, (b,), n_samples // b
        else:
            return b, None, n_samples // b
        counts = [n // k for n, k in zip(index_shape, s)]
        return int(prod(s)), tuple(s), int(prod(counts))

    n_hom, s_hom, count = describe(b_hom)
    n_weak, s_weak, _ = describe(b_weak)
    # the tests rescale the cutoff to the blocks actually made by the pattern
    cutoff = weak.cutoff_for_block_size(weak.hyperparams_for_acceptance_interval(n_samples, dim_z), n_weak, dim_z)
    return {"homogeneity": n_hom, "homogeneity_shape": s_hom, "n_blocks": count,
            "weak_regime": n_weak, "weak_regime_shape": s_weak,
            "weak_regime_cutoff": float(cutoff)}


def get_block_sizes(shape, method="pcmciplus", pattern="time", tau_max=1, dim_z=0,
                    block_size=None, block_shape=None, regimes_are_large=True,
                    homogeneity_test_kwargs=None, weak_regime_test_kwargs=None):
    """Blocks of the GLDF tests for complete data of a given shape.

    GLDF assumes that the unobserved contexts persist: they change rarely
    compared with a block. This function shows the blocks, so that this
    assumption can be checked before a run. Arguments as in
    :func:`run_gldf`. With missing values the blocks consist of the
    requested number of consecutive remaining samples instead;
    ``results['block_sizes']`` of :func:`run_gldf` then gives them.

    Parameters
    ----------
    shape : tuple
        Shape of the data, with the variables in the last axis (e.g.
        ``data.shape``).
    method : str, optional (default: 'pcmciplus')
        Discovery method, see :func:`run_gldf`.
    pattern : str, array or pattern class, optional (default: 'time')
        'time', 'space', 'space-time', an ordering key or a pattern class.
    tau_max : int, optional (default: 1)
        Maximum time lag (time series methods only; the samples of the
        tests start at 2 * tau_max).
    dim_z : int, optional (default: 0)
        Size of the conditioning set. Blocks grow with it.
    block_size : int, optional (default: None)
        Samples per block, see :func:`run_gldf`.
    block_shape : int or tuple, optional (default: None)
        Block shape, see :func:`run_gldf`.
    regimes_are_large : bool, optional (default: True)
        Heuristic for large or for generic contexts.
    homogeneity_test_kwargs : dict, optional (default: None)
        See :func:`run_gldf`.
    weak_regime_test_kwargs : dict, optional (default: None)
        See :func:`run_gldf`.

    Returns
    -------
    blocks : dict
        'homogeneity': samples per block of the homogeneity test and of the
        dependence test, 'homogeneity_shape': their shape on the index grid
        of the samples (a tuple with one number for orders; None for
        pattern classes that do not derive from the persistent patterns
        of ``data_management``), 'n_blocks': number of these blocks, 'weak_regime' and
        'weak_regime_shape': the same for the weak-regime test,
        'weak_regime_cutoff': dependence (Fisher z) below which a block
        counts as independent in the weak-regime test.
    """
    if block_size is not None and block_shape is not None:
        raise ValueError("Give either block_size or block_shape.")
    is_timeseries = method in TIME_SERIES_METHODS
    data_index_shape, index_shape = _shapes(tuple(shape), method, tau_max)
    patt, _, shape_size = _resolve_pattern(pattern, data_index_shape, index_shape,
                                           is_timeseries, block_shape, tau_max=tau_max)
    if shape_size is not None:
        block_size = shape_size
    return _block_sizes(index_shape, patt, int(np.prod(index_shape)), dim_z, block_size,
                        regimes_are_large,
                        _test_kwargs(homogeneity_test_kwargs, _HOMOGENEITY_KEYS, "homogeneity_test_kwargs"),
                        _test_kwargs(weak_regime_test_kwargs, _WEAK_REGIME_KEYS, "weak_regime_test_kwargs"))


# ------------------------------------------------------------- configuration

@dataclass
class _ConfigureGLDF(ConfigureHCCD):
    """Configuration used by :func:`run_gldf`."""
    method: str = "pcmciplus"
    pattern: object = None
    spatiotemporal: bool = False
    method_kwargs: dict = field(default_factory=dict)

    def get_data_manager(self) -> IManageData:
        if self.spatiotemporal:
            return _DataManagerSpatioTemporal(self._data, pattern=self.pattern)
        if self.is_timeseries:
            return data_management.DataManager_NumpyArray_Timeseries(
                self._data, pattern=self.pattern)
        return data_management.DataManager_NumpyArray_IID(
            self._data, pattern=self.pattern)

    def get_universal_cd(self) -> hccd.abstract_cd_t:
        run_args = dict(self.method_kwargs)
        if self.method in TIME_SERIES_METHODS:
            run_args["tau_max"] = self.tau_max
        if self.method == "pcmci":
            return bridge.alg_pcmci(
                data_format=self.get_data_manager(),
                mci_transition_callback=self.get_transitionable_backend(),
                pcmci_obj_run_args=run_args)
        if self.method == "pcmciplus":
            return bridge.alg_pcmciplus(
                data_format=self.get_data_manager(),
                mci_transition_callback=self.get_transitionable_backend(),
                pcmci_obj_run_args=run_args)
        if self.method == "lpcmci":
            return bridge.alg_lpcmci(data_format=self.get_data_manager(),
                                     lpcmci_obj_run_args=run_args)
        if self.method == "pc":
            return bridge.alg_pc(data_format=self.get_data_manager(),
                                 pc_obj_run_args=run_args)
        return bridge.alg_fci(data_format=self.get_data_manager(),
                              fci_obj_run_args=run_args)

    def _run(self, data) -> Result:
        # data of any shape (checked by run_gldf), NaN only in left-out samples
        self._data = np.asarray(data, dtype=float)
        result = Result(hccd_result=self.get_controller().run_hccd(),
                        indicator_resolution=self.get_indicator_resultion())
        result.var_names = None
        return result

    def get_controller(self) -> hccd.Controller:
        if self.method == "lpcmci":
            return hccd.ControllerTimeseriesLPCMCI(
                universal_cd=self.get_universal_cd(),
                testing_backend=self.get_transitionable_backend(),
                state_space_construction=self.get_state_space_construction())
        return super().get_controller()


# --------------------------------------------------------------------- run

def run_gldf(data, method="pcmciplus", pattern="time", tau_max=1, alpha_level=0.01,
             pc_alpha=0.1, block_size=None, block_shape=None,
             min_regime_fraction=0.15, regimes_are_large=True,
             homogeneity_test_kwargs=None, weak_regime_test_kwargs=None,
             mask=None, resolution_block_size=100, var_names=None,
             method_kwargs=None):
    """Causal discovery on non-homogeneous data with GLDF.

    Finds the links of a causal graph that change between unobserved
    contexts (regimes), following Rabel and Runge (2025). The discovery
    method runs on modified conditional independence tests. Each test cuts
    the data into blocks of nearby samples and computes a partial correlation
    per block. It marks a dependence as present everywhere, absent everywhere
    or changing (present in some blocks, absent in others). Only partial
    correlation tests are available. Related methods in tigramite are
    Regime-PCMCI (``RPCMCI``, a known number of regimes) and PCMCI-Omega
    (``PCMCIOmega``, mechanisms that change periodically).

    **The persistence assumption.** The contexts are not observed. Without
    further assumptions the changes are not identifiable (Rabel and Runge,
    Prop. 5.3). GLDF assumes that the contexts persist: they change rarely
    compared with a block, so that most blocks lie inside one context (a
    block is *valid* if all its samples are in the same context; Def. 5.4
    and 5.6; for the weak-regime test, Ass. 5.15 requires blocks much
    smaller than the typical extent of a context). The number of contexts
    and where they are need not be known. ``pattern`` says along which axes
    the contexts persist:

    - 'time': blocks are intervals of time (for data on a grid over all
      cells: the contexts change in time, the same everywhere).
    - 'space': blocks are rectangles of nearby grid cells (for
      spatiotemporal data over all times: the contexts depend on the
      location only); ``block_shape=(bh, bw)`` sets their shape.
    - 'space-time': blocks are boxes in time and space (the contexts change
      slowly in time and in space; products of patterns, Appendix B.1).
    - an ordering key: an array with one value per sample, e.g. an
      exogenous quantity (Appendix B.1), the phase of a cycle, or the
      position of a location along a space-filling curve
      (:func:`hilbert_order`, for scattered locations or irregular
      regions). Samples with similar keys are assumed to be in the same
      context; blocks are intervals of the samples sorted by the key.
    - a pattern class, see the GLDF tutorial.

    Consequences:

    - If the contexts change faster than the blocks, each block mixes them.
      A changing link then looks present everywhere: the change is missed.
      Smaller blocks detect shorter contexts, but each block then has fewer
      samples and the tests have less power.
    - A link that only becomes weaker in some context is reported as
      present. Telling a weak link from a vanishing one has no finite-sample
      error control (Prop. 5.13); a context in which a link vanishes is only
      reported if it covers at least ``min_regime_fraction`` of the blocks
      (Rmk. 5.14).
    - The partial correlation is computed within each block, so only the
      variation within a block counts. On a grid, 'time' blocks often hold
      a single time step: a variable that is the same in all grid cells
      does not vary there, and its links are missed. Use ``block_shape``
      with several time steps (or 'space-time') for such variables.
    - The samples within a block are treated as independent. Noise that is
      correlated between neighbouring grid cells, as is common for gridded
      data, violates this and leads to false links and false changes.
    - For PCMCI, PCMCI+ and LPCMCI the changes are detected only in the
      MCI tests, which condition on the lagged parents, so that the
      residuals are close to independent (§B.6). The other tests (the
      condition-selection phase, PC1, and for LPCMCI all tests without the
      lagged parents) are not marked: a dependence that changes counts as
      present there. This makes the method robust to autocorrelation, but
      costs power: changes that only show in such tests can be missed.

    :func:`get_block_sizes` shows the blocks before a run, and
    ``results['block_sizes']`` after it. Blocks grow with the size of the
    conditioning set.

    **Missing values and masks.** A sample is left out of all tests if a
    variable is missing (NaN, or the missing flag of a DataFrame) or masked
    at this sample, for time series at any lag up to 2 * ``tau_max`` (the
    MCI tests condition on the lagged parents of lagged variables). All
    tests thus use the same samples, so that their blocks can be compared.
    The blocks then consist of the requested number of consecutive
    remaining samples: in time order for 'time', in box order for 'space'
    and 'space-time' (boxes in time order, then along a Hilbert curve in
    space; a block can continue in a neighbouring box), and in the order of
    the key for ordering keys. Missing values also describe irregular
    regions on a grid. The missing samples must not depend on the contexts.

    Parameters
    ----------
    data : array or tigramite DataFrame
        Variables in the last axis. For 'pcmci', 'pcmciplus' and 'lpcmci'
        the first axis is time: (T, N) time series, (T, S, N) or
        (T, H, W, N) time series on a grid (lags in every grid cell; all
        cells follow the same causal model within a context). For 'pc' and
        'fci' (no lags): (n, N) ordered samples, (H, W, N) a spatial grid,
        or (T, H, W, N). A DataFrame must contain a single dataset; its
        variable names are used for plots, its mask and missing values are
        left out.
    method : str, optional (default: 'pcmciplus')
        'pcmci', 'pcmciplus' or 'lpcmci' for time series (lags up to
        ``tau_max``; LPCMCI allows for latent confounders and is
        experimental here), 'pc' or 'fci' without lags (FCI allows for
        latent confounders).
    pattern : str, array or pattern class, optional (default: 'time')
        'time', 'space', 'space-time', an ordering key, or a pattern class
        (see above).
    tau_max : int, optional (default: 1)
        Maximum time lag (time series methods only).
    alpha_level : float, optional (default: 0.01)
        Significance level of the tests (dependence and homogeneity).
    pc_alpha : float, optional (default: 0.1)
        Significance level of the tests outside the MCI tests: the
        condition-selection (PC1) phase of PCMCI and PCMCI+, and for LPCMCI
        the tests without the lagged parents. A single value; no
        optimization.
    block_size : int, optional (default: None)
        Samples per block for an empty conditioning set, for both tests.
        None gives the heuristic choice of ``regimes_are_large``. The blocks
        grow with the conditioning set and contain at least a few more
        samples than conditioning variables. The cutoff of the weak-regime
        test is rescaled so that it stays at the same number of standard
        deviations of the block scores, i.e. cutoff * sqrt(B - 3 - dim(Z))
        stays as in the heuristic (in the paper, the large-cutoff border of
        the valid region of this test follows lines of constant
        cutoff * sqrt(B) at large sample sizes, §D.4.6).
    block_shape : int or tuple, optional (default: None)
        Alternative to ``block_size``: side lengths of a block along the
        blocked axes, e.g. ``bt`` for 'time', ``(bh, bw)`` for 'space'
        (rectangles), ``(bt, bh, bw)`` for 'space-time', a single number for
        an ordering key. Whole axes (e.g. all grid cells for 'time') are
        added. For larger conditioning sets the blocks grow with these
        proportions.
    min_regime_fraction : float, optional (default: 0.15)
        Smallest fraction of the blocks of the weak-regime test that must
        lie below its cutoff for a link to be reported as changing (between
        0 and 0.5).
    regimes_are_large : bool, optional (default: True)
        Heuristic block sizes for large contexts, i.e. lasting for hundreds
        of samples (recommended, especially for time series), or smaller
        ones for generic contexts (§D.3.4 and §D.4.6). With ``block_size``
        or ``block_shape`` it still sets the cutoff of the weak-regime test
        and how its blocks grow with the conditioning set.
    homogeneity_test_kwargs : dict, optional (default: None)
        Parameters of the homogeneity test (§5.2.2): 'alpha' (default
        ``alpha_level``), 'block_size' (default ``block_size``), 'quantile'
        (start value of the quantile beta of the binomial test, default 0.1;
        smaller values are more sensitive to contexts that cover a small
        fraction of the data, Rmk. 5.17), 'min_block_count' (default 5).
    weak_regime_test_kwargs : dict, optional (default: None)
        Parameters of the weak-regime test (§5.2.3), which decides whether a
        changing link vanishes in a context: 'alpha' (error level of its
        acceptance interval, default 0.05), 'block_size' (default
        ``block_size``), 'cutoff' (dependence, as Fisher z, below which a
        block counts as independent, for an empty conditioning set; default
        heuristic). The cutoff should be small compared with the dependence
        in the context where the link is present (Rmk. 5.17).
    mask : array of bool, optional (default: None)
        For arrays: True marks values to leave out, with the shape of the
        data.
    resolution_block_size : int, optional (default: 100)
        Samples per block for the resolution of the changing links (where a
        link is active): sets what ``indicator.resolve()`` returns and the
        plots, not the tests.
    var_names : list of str, optional (default: None)
        Variable names for plots (for arrays; a DataFrame has its own).
    method_kwargs : dict, optional (default: None)
        Further arguments of the discovery method, e.g. ``tau_min``,
        ``link_assumptions`` or ``contemp_collider_rule`` (not ``tau_max``,
        ``pc_alpha`` or ``alpha_level``, which are arguments here).

    Returns
    -------
    results : dict
        'graph': the union graph (all links found in any context; shape
        (N, N, tau_max + 1), for 'pc' and 'fci' (N, N)), 'state_graphs': the
        graphs of the states, 'changing_links': the links that change
        between contexts, 'indicators': one object per changing link with
        ``resolve()`` (where the link is active, an array with the shape of
        the data without the variable axis, NaN where no block is) and
        ``plot_resolution()``, 'block_sizes': see :func:`get_block_sizes`
        (empty conditioning set), 'n_samples': the samples without missing
        values (for time series from time step 2 * tau_max on),
        'var_names', and 'gldf_result': the full result object. See also
        :func:`plot_labeled_union_graph`.
    """
    if method not in TIME_SERIES_METHODS + NON_TIME_SERIES_METHODS:
        raise ValueError("method must be one of %s." % (
            ", ".join(TIME_SERIES_METHODS + NON_TIME_SERIES_METHODS)))
    method_kwargs = dict(method_kwargs or {})
    reserved = [k for k in _RESERVED_KWARGS if k in method_kwargs]
    if reserved:
        raise ValueError("Pass %s as arguments of run_gldf, not in method_kwargs."
                         % ", ".join(reserved))
    homogeneity_kwargs = _test_kwargs(homogeneity_test_kwargs, _HOMOGENEITY_KEYS,
                                      "homogeneity_test_kwargs")
    weak_kwargs = _test_kwargs(weak_regime_test_kwargs, _WEAK_REGIME_KEYS,
                               "weak_regime_test_kwargs")
    if block_size is not None and block_shape is not None:
        raise ValueError("Give either block_size or block_shape.")
    if not 0.0 < min_regime_fraction < 0.5:
        raise ValueError("min_regime_fraction must be between 0 and 0.5.")
    if block_size is not None and block_size < 2:
        raise ValueError("block_size must be at least 2.")
    is_timeseries = method in TIME_SERIES_METHODS
    array, df_names = _load(data, mask)
    data_index_shape, index_shape = _shapes(array.shape, method, tau_max)
    valid, missing = _validity(array, is_timeseries, tau_max)
    n_samples = int(np.count_nonzero(valid))
    # block size of the homogeneity test for an empty conditioning set
    homogeneity, _ = _hyperparams(block_size, regimes_are_large, homogeneity_kwargs, {})
    base_block_size = homogeneity.get_opt_blocksize(n_samples, 0)
    if n_samples // base_block_size < homogeneity.min_block_count:
        raise ValueError("Too few samples (%d) for %d blocks of %d samples."
                         % (n_samples, homogeneity.min_block_count, base_block_size))
    pattern_obj, spatiotemporal, shape_size = _resolve_pattern(
        pattern, data_index_shape, index_shape, is_timeseries, block_shape,
        valid if missing else None, tau_max, base_block_size)
    if shape_size is not None:
        block_size = shape_size

    config = _ConfigureGLDF(
        is_timeseries=is_timeseries, alpha=alpha_level, alpha_pc1=pc_alpha,
        min_regime_fraction=min_regime_fraction,
        indicator_resolution_granularity=resolution_block_size,
        regimes_are_large=regimes_are_large, tau_max=tau_max,
        block_size=block_size, homogeneity_test_kwargs=homogeneity_kwargs,
        weak_regime_test_kwargs=weak_kwargs, method=method, pattern=pattern_obj,
        spatiotemporal=spatiotemporal, method_kwargs=method_kwargs)
    result = config.run(array)

    if df_names is not None:
        result.var_names = df_names
    elif var_names is not None:
        result.var_names = list(var_names)
    block_sizes = _block_sizes(index_shape, pattern_obj, n_samples, 0, block_size,
                               regimes_are_large, homogeneity_kwargs, weak_kwargs)
    indicators = result.model_indicators()
    return {"graph": result.union_graph(),
            "state_graphs": result.state_graphs(),
            "changing_links": [tuple(mi.undirected_link()) for mi in indicators],
            "indicators": indicators,
            "block_sizes": block_sizes,
            "n_samples": n_samples,
            "var_names": result.var_names,
            "gldf_result": result}


def plot_labeled_union_graph(results, **kwargs):
    """Plot the union graph of :func:`run_gldf` with the changing links in
    the colors of their indicators.

    Parameters
    ----------
    results : dict
        Output of :func:`run_gldf`.
    **kwargs
        Arguments of :func:`tigramite.plotting.plot_graph`.
    """
    return results["gldf_result"].plot_labeled_union_graph(**kwargs)
