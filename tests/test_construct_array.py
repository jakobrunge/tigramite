"""
Tests for independence_tests.py.
"""
from __future__ import print_function
from collections import OrderedDict
import numpy as np
import pytest
import sys

import tigramite.data_processing as pp
from tigramite.toymodels import structural_causal_processes as toys

# Pylint settings
# pylint: disable=redefined-outer-name

# Define the verbosity at the global scope
VERBOSITY = 1

# CONSTRUCT ARRAY TESTING FUNCTIONS ############################################
def rand_node(t_min, n_max, t_max=0, n_min=0):
    """
    Generate a random node to test
    """
    rand_node = np.random.randint(n_min, n_max)
    rand_time = np.random.randint(t_min, t_max)
    return (rand_node, rand_time)

def gen_nodes(n_nodes, seed, t_min, n_max):
    """
    Generate some random nodes to tests
    """
    # Set the seed if needed
    np.random.seed(seed)
    # Y nodes are always at (0, 0)
    y_nds = [(0, 0)]
    # X nodes is only one node
    x_nds = [rand_node(t_min, n_max)]
    # Z nodes are multiple nodes
    z_nds = [rand_node(t_min, n_max) for _ in range(n_nodes)]
    return x_nds, y_nds, z_nds


# CONSTRUCT ARRAY TESTING ######################################################
@pytest.fixture(params=[
    # Parameterize the array construction
    #(X, Y, Z) nodes,        t_max, m_val, mask_type
    (gen_nodes(3, 0, -3, 9), 3,     False, None),           # Few nodes
    (gen_nodes(7, 1, -3, 9), 3,     False, None),           # More nodes
    (gen_nodes(7, 2, -3, 3), 3,     False, None),           # Repeated nodes
    (gen_nodes(7, 3, -3, 9), 3,     True,  None),           # Missing vals
    (gen_nodes(7, 4, -3, 9), 3,     True,  ['x']),          # M-val + masked x
    (gen_nodes(7, 4, -3, 9), 3,     True,  ['x','y']),      # M-val + masked xy
    (gen_nodes(3, 5, -4, 9), 2,     False, ['x']),          # masked x
    (gen_nodes(3, 6, -4, 9), 2,     False, ['y']),          # masked y
    (gen_nodes(3, 7, -4, 9), 2,     False, ['z']),          # masked z
    (gen_nodes(3, 7, -4, 9), 2,     False, ['x','y','z'])]) # mask xyz
def cstrct_array_params(request):
    return request.param

def test_construct_array(cstrct_array_params):
    # Unpack the parameters
    (x_nds, y_nds, z_nds), tau_max, missing_vals, mask_type =\
        cstrct_array_params
    # Make some fake data
    data = np.arange(1000).reshape(10, 100).T.astype('float')
    # Get the needed parameters from the data
    T, N = data.shape
    max_lag = 2*tau_max
    n_times = T - max_lag

    # When testing masking and missing value flags, we will remove time slices,
    # starting with the earliest slice.  This counter keeps track of how many
    # rows have been masked.
    n_rows_masked = 0

    # Make a fake mask
    data_mask = np.zeros_like(data, dtype='bool')
    if mask_type is not None:
        for var, nodes in zip(['x', 'y', 'z'], [x_nds, y_nds, z_nds]):
            if var in mask_type:
                # Get the first node
                a_nd, a_tau = nodes[0]
                # Mask the first value of this node
                data_mask[a_tau - n_times + n_rows_masked, a_nd] = True
                n_rows_masked += 1

    # Choose fake missing value as the earliest time entry in the first z-node
    # from the original (non-shifted) datathat is not cutoff by max_lag or
    # masked values from the first z-node
    missing_flag = None
    if missing_vals:
        # Get the node index
        a_nd, _ = z_nds[0]
        # Select the earliest non-cutoff entry from the unshifted data set
        earliest_time = max_lag + n_rows_masked
        missing_flag = data[earliest_time, a_nd]
        # Record that the row with this value and all rows up to max_lag after
        # this value have been cut off as well
        # n_rows_masked += 1

    # Construct the array
    data_f = pp.DataFrame(data, data_mask, missing_flag)
    array, xyz, _ = data_f.construct_array(x_nds, y_nds, z_nds,
                                        tau_max=tau_max,
                                        mask_type=mask_type,
                                        verbosity=VERBOSITY)
    # Ensure x_nds, y_nds, z_ndes are unique
    x_nds = list(OrderedDict.fromkeys(x_nds))
    y_nds = list(OrderedDict.fromkeys(y_nds))
    z_nds = list(OrderedDict.fromkeys(z_nds))
    z_nds = [node for node in z_nds
             if (node not in x_nds) and (node not in y_nds)]

    # Get the expected results
    expect_array = np.array([list(np.arange(data[time-n_times, node],
                                        data[time-n_times, node]+n_times))
                             for node, time in x_nds + y_nds + z_nds]).astype('float')
    expect_xyz = np.array([0 for _ in x_nds] +\
                          [1 for _ in y_nds] +\
                          [2 for _ in z_nds])
    # Apply the mask, which always blocks the latest time of the 0th node of the
    # masked variable, which removes the first n time slices in the returned
    # array
    expect_array = expect_array[:, n_rows_masked:]
    if missing_vals:
        missing_anywhere_base = np.array(np.where(np.any(expect_array==missing_flag, axis=0))[0])
        missing_anywhere = list(missing_anywhere_base)
        # for tau in range(1, max_lag+1):
        #     missing_anywhere += list(np.array(missing_anywhere_base) + tau)
        expect_array = np.delete(expect_array, missing_anywhere, axis=1)

    # Test the results
    np.testing.assert_almost_equal(array, expect_array)
    np.testing.assert_almost_equal(xyz, expect_xyz)


# Regression tests for construct_array #########################################
def _time_series(T=20, N=2):
    """Values encode the time step: variable v at time t is 1000 * v + t."""
    return np.add.outer(np.arange(T), 1000. * np.arange(N))


@pytest.mark.parametrize("cut_off, tau_max, lag", [
    ('tau_max', 1, -2), ('2xtau_max', 1, -3)])
def test_lag_beyond_cut_off_raises(cut_off, tau_max, lag):
    """A lag beyond the samples cut off at the beginning indexed before the
    start of the time series, which numpy wrapped around to its end."""
    dataframe = pp.DataFrame(_time_series())
    with pytest.raises(ValueError, match="exceeds"):
        dataframe.construct_array(X=[(0, lag)], Y=[(1, 0)], Z=[],
                                  tau_max=tau_max, cut_off=cut_off)
    # within the cut-off the samples are those at the stated lags
    array, _, _ = dataframe.construct_array(X=[(0, lag)], Y=[(1, 0)], Z=[],
                                            tau_max=tau_max, cut_off='max_lag')
    np.testing.assert_array_equal(array[0], array[1] - 1000 + lag)


@pytest.mark.parametrize("reference_points, expected_times", [
    # consecutive reference points: time steps 10, 11, 12 removed
    (None, [t for t in range(2, 20) if t not in (10, 11, 12)]),
    # every second time step: 10 and 12 removed, but not 14
    (list(range(0, 20, 2)), [2, 4, 6, 8, 14, 16, 18]),
])
def test_remove_missing_upto_maxlag_in_time_steps(reference_points,
                                                   expected_times):
    """Samples up to max_lag time steps after a missing value are removed;
    before, max_lag sample positions were removed, which are more time steps
    if the reference points are not consecutive."""
    data = _time_series()
    data[10, 1] = -999.
    dataframe = pp.DataFrame(data, missing_flag=-999.,
                             remove_missing_upto_maxlag=True,
                             reference_points=reference_points)
    array, _, _ = dataframe.construct_array(X=[(0, 0)], Y=[(1, 0)], Z=[],
                                            tau_max=1)
    np.testing.assert_array_equal(array[0], expected_times)


def test_remove_missing_upto_maxlag_at_the_end():
    """A missing value within max_lag time steps of the end raised
    IndexError."""
    data = _time_series()
    data[-1, 1] = -999.
    dataframe = pp.DataFrame(data, missing_flag=-999.,
                             remove_missing_upto_maxlag=True)
    array, _, _ = dataframe.construct_array(X=[(0, -1)], Y=[(1, 0)], Z=[],
                                            tau_max=2)
    np.testing.assert_array_equal(array[1] - 1000, np.arange(4, 19))


def test_explicit_data_type():
    """Passing data_type raised TypeError (unexpected keyword argument of
    the internal check)."""
    data_type = np.zeros((20, 2), dtype=int)
    data_type[:, 1] = 1
    dataframe = pp.DataFrame(_time_series())
    _, _, type_array = dataframe.construct_array(
        X=[(0, -1)], Y=[(1, 0)], Z=[], tau_max=1, data_type=data_type)
    np.testing.assert_array_equal(type_array[0], 0)
    np.testing.assert_array_equal(type_array[1], 1)


def test_use_indices_of_all_datasets():
    """The used reference points were stored only for the last dataset."""
    data = {0: _time_series(), 1: _time_series(), 2: _time_series(T=2)}
    dataframe = pp.DataFrame(data, analysis_mode='multiple')
    dataframe.construct_array(X=[(0, -1)], Y=[(1, 0)], Z=[], tau_max=2)
    used = dataframe.use_indices_dataset_dict
    assert sorted(used) == [0, 1, 2]
    np.testing.assert_array_equal(used[0], np.arange(4, 20))
    np.testing.assert_array_equal(used[1], np.arange(4, 20))
    assert len(used[2]) == 0


def test_bootstrap_draws_every_sample():
    """The last possible block start was never drawn, so the last sample
    never entered a bootstrap sample."""
    dataframe = pp.DataFrame(_time_series())
    drawn = set()
    for seed in range(200):
        dataframe.bootstrap = {'boot_blocklength': 1,
                               'random_state': np.random.default_rng(seed)}
        array, _, _ = dataframe.construct_array(X=[(0, 0)], Y=[(1, 0)], Z=[],
                                                tau_max=0)
        drawn |= set(array[0].astype(int))
    assert drawn == set(range(20))


def test_2xtau_max_future_with_lag_beyond_2xtau_max_raises():
    """cut_off='2xtau_max_future' cannot keep as many samples as
    '2xtau_max' if a lag exceeds 2 * tau_max (was a bare AssertionError)."""
    dataframe = pp.DataFrame(_time_series())
    with pytest.raises(ValueError, match="2xtau_max_future"):
        dataframe.construct_array(X=[(0, -3)], Y=[(1, 0)], Z=[], tau_max=1,
                                  cut_off='2xtau_max_future')
    # with lags within 2 * tau_max as many samples as for '2xtau_max'
    array, _, _ = dataframe.construct_array(X=[(0, -1)], Y=[(1, 0)], Z=[],
                                            tau_max=1,
                                            cut_off='2xtau_max_future')
    array_2x, _, _ = dataframe.construct_array(X=[(0, -1)], Y=[(1, 0)], Z=[],
                                               tau_max=1, cut_off='2xtau_max')
    assert array.shape == array_2x.shape
    np.testing.assert_array_equal(array[1], np.arange(1, 19) + 1000)


@pytest.mark.parametrize("seed", range(5))
def test_remove_missing_upto_maxlag_with_bootstrap(seed):
    """A bootstrap draw contains only samples that are valid without
    bootstrap: the time steps after a missing value are excluded on the time
    series, not only after missing values that happen to be drawn."""
    rng = np.random.default_rng(seed)
    data = _time_series(T=200, N=3)
    data[rng.random(data.shape) < 0.03] = -999.
    dataframe = pp.DataFrame(data, missing_flag=-999.,
                             remove_missing_upto_maxlag=True)
    nodes = dict(X=[(0, -1)], Y=[(1, 0)], Z=[(2, -2)], tau_max=2)
    array, _, _ = dataframe.construct_array(**nodes)
    valid_times = set((array[1] - 1000).astype(int))
    for draw in range(10):
        dataframe.bootstrap = {'boot_blocklength': 3,
                               'random_state': np.random.default_rng(draw)}
        array, _, _ = dataframe.construct_array(**nodes)
        assert set((array[1] - 1000).astype(int)) <= valid_times
