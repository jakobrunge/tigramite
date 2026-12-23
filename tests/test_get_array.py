"""CondIndTest._get_array with remove_constant_data=True: constant rows (all
values equal) are removed. The reference is the previous implementation,
which removed the rows with a computed standard deviation of zero."""
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.independence_tests.cmiknn import CMIknn


def _reference(array, xyz, XYZ, type_array):
    zero_components = np.where((array == array[:, :1]).all(axis=1))[0]
    X, Y, Z = XYZ
    x_indices = np.where(xyz == 0)[0]
    newX = [X[e] for e, ind in enumerate(x_indices) if ind not in zero_components]
    y_indices = np.where(xyz == 1)[0]
    newY = [Y[e] for e, ind in enumerate(y_indices) if ind not in zero_components]
    z_indices = np.where(xyz == 2)[0]
    newZ = [Z[e] for e, ind in enumerate(z_indices) if ind not in zero_components]
    nonzero_type = (None if type_array is None
                    else np.delete(type_array, zero_components, axis=0))
    return (np.delete(array, zero_components, axis=0),
            np.delete(xyz, zero_components, axis=0),
            (newX, newY, newZ), nonzero_type)


def _data(seed, T=200, N=6):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((T, N))
    data[:, 1] = 0.            # constant zero
    data[:, 3] = 0.1           # constant, std computed as non-zero
    data[: T // 2, 4] = 5.     # constant in the first half only
    return data, rng


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("with_types", [False, True])
def test_get_array_remove_constant_data(seed, with_types):
    data, rng = _data(seed)
    data_type = (rng.integers(0, 2, size=data.shape) if with_types else None)
    mask = np.zeros(data.shape, dtype=bool)
    mask[rng.random(data.shape[0]) < 0.3, 4] = True
    test = CMIknn(mask_type='y')
    test.set_dataframe(pp.DataFrame(data, data_type=data_type, mask=mask))
    N = data.shape[1]
    for _ in range(40):
        nodes = [(int(v), -int(l)) for v, l in
                 zip(rng.choice(N, 7), rng.integers(0, 3, 7))]
        X, Y, Z = nodes[:2], [(int(rng.integers(N)), 0)], nodes[2:]
        out = test._get_array(X, Y, Z, tau_max=2, remove_constant_data=True)
        array, xyz, XYZ, type_array = out[:4]
        expected = _reference(array, xyz, XYZ, type_array)
        np.testing.assert_array_equal(out[4], expected[0])
        np.testing.assert_array_equal(out[5], expected[1])
        assert out[6] == expected[2]
        if with_types:
            np.testing.assert_array_equal(out[7], expected[3])
            assert not np.shares_memory(out[7], type_array)
        else:
            assert out[7] is None
        # copies, not views of the full array
        assert not np.shares_memory(out[4], array)
        assert not np.shares_memory(out[5], xyz)


def test_get_array_constant_rows_removed():
    data, _ = _data(0)
    test = CMIknn()
    test.set_dataframe(pp.DataFrame(data))
    out = test._get_array([(0, -1)], [(2, 0)], [(1, -1), (3, -2), (5, 0)],
                          tau_max=2, remove_constant_data=True)
    array = out[0]
    # The rows of 0 and of 0.1 are removed, although the computed standard
    # deviation of the row of 0.1 is not zero
    assert np.all(array[3] == 0.1) and array.std(axis=1)[3] != 0.
    assert out[6] == ([(0, -1)], [(2, 0)], [(5, 0)])


@pytest.mark.parametrize("value", [0., 0.1, 0.3, 1. / 3.])
def test_constant_variable_is_independent(value):
    """A constant X gives val=0 and pval=1, also for values whose computed
    standard deviation is not exactly zero."""
    from tigramite.independence_tests.parcorr import ParCorr
    rng = np.random.default_rng(1)
    data = rng.standard_normal((300, 3))
    data[:, 0] = value
    test = ParCorr()
    test.set_dataframe(pp.DataFrame(data))
    val, pval = test.run_test([(0, -1)], [(1, 0)], [(2, -1)], tau_max=1)
    assert val == 0. and pval == 1.
