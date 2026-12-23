"""Smoke tests for categorical/discrete support in plot_densityplots.

These exercise the new code paths added to setup_density_matrix.add_densityplot:
categorical marginals (bar plots), categorical-vs-categorical panels
(frequency heatmaps), and mixed categorical-vs-continuous panels (conditional
densities), in addition to the original continuous-vs-continuous 2D KDE. The
tests only assert that plotting runs without error and returns the matrix
object (rendering is done on the headless Agg backend); they validate the
plumbing and the categorical-inference logic, not pixel output.
"""
import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tigramite.data_processing import DataFrame
import tigramite.plotting as tp


def _mixed_dataframe(seed=0, T=400):
    """3 variables: X0 continuous, X1 categorical (3 levels), X2 categorical
    (2 levels), so all panel kinds (cont-cont, cont-cat, cat-cat) occur."""
    rng = np.random.RandomState(seed)
    x0 = rng.randn(T)
    x1 = rng.randint(0, 3, T).astype(float)
    x2 = (x0 + rng.randn(T) > 0).astype(float)
    data = np.column_stack([x0, x1, x2])
    data_type = np.zeros((T, 3), dtype=int)
    data_type[:, 1] = 1
    data_type[:, 2] = 1
    return DataFrame(data, var_names=["X0", "X1", "X2"], data_type=data_type)


def test_density_categorical_inferred_from_data_type():
    pytest.importorskip("seaborn")
    df = _mixed_dataframe()
    matrix = tp.plot_densityplots(dataframe=df, setup_args={"figsize": (6, 5)})
    assert matrix is not None
    plt.close("all")


def test_density_categorical_explicit_override():
    pytest.importorskip("seaborn")
    df = _mixed_dataframe()
    matrix = tp.plot_densityplots(
        dataframe=df, setup_args={"figsize": (6, 5)},
        add_densityplot_args={"categorical": np.array([False, True, True])})
    assert matrix is not None
    plt.close("all")


def test_density_all_continuous_unchanged_path():
    """With no data_type and no categorical flag, every panel is the original
    continuous 2D KDE / marginal KDE path."""
    pytest.importorskip("seaborn")
    rng = np.random.RandomState(1)
    data = rng.randn(300, 3)
    df = DataFrame(data, var_names=["A", "B", "C"])
    matrix = tp.plot_densityplots(dataframe=df, setup_args={"figsize": (6, 5)})
    assert matrix is not None
    plt.close("all")


def test_density_categorical_bad_shape_raises():
    pytest.importorskip("seaborn")
    df = _mixed_dataframe()
    with pytest.raises(ValueError, match="categorical"):
        tp.plot_densityplots(
            dataframe=df, setup_args={"figsize": (6, 5)},
            add_densityplot_args={"categorical": np.array([True, False])})
    plt.close("all")


def test_density_categorical_heatmap_orientation_and_levels():
    """Column variable j on the x-axis, row variable i on the y-axis (as for
    the continuous panels), one cell per pair of levels, also for unequally
    spaced levels."""
    pytest.importorskip("seaborn")
    rng = np.random.RandomState(2)
    T = 500
    a = rng.randint(0, 2, T).astype(float)                 # levels 0, 1
    b = np.array([0., 1., 5.])[rng.randint(0, 3, T)]       # levels 0, 1, 5
    data = np.column_stack([a, b])
    df = DataFrame(data, var_names=["A", "B"],
                   data_type=np.ones((T, 2), dtype=int))
    matrix = tp.plot_densityplots(
        dataframe=df, setup_args={"figsize": (5, 5)},
        add_densityplot_args={"matrix_lags": np.zeros((2, 2), dtype=int)})
    ax = matrix.axes_dict[(0, 1)]
    H = ax.images[0].get_array()
    assert H.shape == (2, 3)
    expected = np.array([[np.mean((a == u) & (b == v)) for v in (0, 1, 5)]
                         for u in (0, 1)])
    np.testing.assert_allclose(H, expected)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "1", "5"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["0", "1"]
    plt.close("all")


def test_density_mixed_panel_orientation():
    """Continuous column variable: its values are on the x-axis; continuous
    row variable: its values are on the y-axis."""
    pytest.importorskip("seaborn")
    rng = np.random.RandomState(3)
    T = 400
    cat = rng.randint(0, 2, T).astype(float)
    cont = 100. + rng.randn(T) + cat
    data = np.column_stack([cat, cont])
    data_type = np.zeros((T, 2), dtype=int)
    data_type[:, 0] = 1
    df = DataFrame(data, var_names=["C", "Y"], data_type=data_type)
    matrix = tp.plot_densityplots(
        dataframe=df, setup_args={"figsize": (5, 5)},
        add_densityplot_args={"matrix_lags": np.zeros((2, 2), dtype=int)})
    # row 0 categorical, column 1 continuous: x-axis holds Y (around 100)
    lines = matrix.axes_dict[(0, 1)].get_lines()
    xs = np.concatenate([ln.get_xdata() for ln in lines if len(ln.get_xdata())])
    assert 90 < np.median(xs) < 110
    # row 1 continuous, column 0 categorical: y-axis holds Y
    lines = matrix.axes_dict[(1, 0)].get_lines()
    ys = np.concatenate([ln.get_ydata() for ln in lines if len(ln.get_ydata())])
    assert 90 < np.median(ys) < 110
    plt.close("all")
