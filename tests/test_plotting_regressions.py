"""Regression tests for the plotting functions."""
import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
from matplotlib import pyplot as plt   # noqa: E402

import tigramite.data_processing as pp   # noqa: E402
from tigramite import plotting as tp   # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def test_mediation_graph_link_labels():
    """The labels were built from the repr of numpy integers, which under
    NumPy 2 reads 'np.int64(2),np.int64(1)'."""
    path_val_matrix = np.zeros((3, 3, 3))
    path_val_matrix[0, 1, 1] = 0.5
    path_val_matrix[0, 1, 2] = -0.8
    path_val_matrix[1, 2, 1] = 0.4
    fig, ax = plt.subplots()
    tp.plot_mediation_graph(path_val_matrix=path_val_matrix,
                            path_node_array=np.zeros(3), fig_ax=(fig, ax))
    labels = [text.get_text() for text in ax.texts]
    assert '2,1' in labels and '1' in labels
    assert not any('int' in label for label in labels)
    fig, ax = plt.subplots()
    tp.plot_mediation_graph(path_val_matrix=path_val_matrix,
                            path_node_array=np.zeros(3), fig_ax=(fig, ax),
                            lag_array=np.array([0, 10, 20]))
    assert '20,10' in [text.get_text() for text in ax.texts]


def test_plot_timeseries_selected_variables():
    """The first len(selected_variables) columns were plotted and labelled."""
    T = 30
    data = np.column_stack([np.arange(T), 100. + np.arange(T),
                            1000. + np.arange(T)])
    dataframe = pp.DataFrame(data, var_names=['A', 'B', 'C'])
    fig, axes = tp.plot_timeseries(dataframe, selected_variables=[1, 2],
                                   var_units=['a', 'b', 'c'])
    assert [ax.get_ylabel() for ax in axes] == ['B [b]', 'C [c]']
    assert [ax.lines[0].get_ydata()[0] for ax in axes] == [100., 1000.]


def test_plot_timeseries_vector_variables_selected():
    data = np.column_stack([np.arange(20.), 100. + np.arange(20.),
                            1000. + np.arange(20.)])
    dataframe = pp.DataFrame(data, vector_vars={0: [(0, 0)], 1: [(1, 0), (2, 0)]},
                             var_names=['A', 'BC'])
    fig, axes = tp.plot_timeseries(dataframe, selected_variables=[1])
    assert [ax.lines[0].get_ydata()[0] for ax in axes] == [100., 1000.]
    assert axes[0].get_ylabel() == 'BC'


def test_plot_timeseries_single_panel():
    dataframe = pp.DataFrame(np.random.default_rng(0).standard_normal((30, 1)))
    fig, ax = tp.plot_timeseries(dataframe)
    assert len(ax.lines) == 1
    dataframe = pp.DataFrame(np.random.default_rng(0).standard_normal((30, 3)))
    fig, ax = tp.plot_timeseries(dataframe, selected_variables=[2])
    assert len(ax.lines) == 1


def test_plot_timeseries_missing_values():
    """Missing values are NaN in the dataframe; the mean line was NaN and the
    grey fill of masked samples was not drawn."""
    data = np.random.default_rng(0).standard_normal((60, 2))
    data[[5, 20, 40], 0] = 999.
    mask = np.zeros(data.shape, dtype=bool)
    mask[10:15] = True
    dataframe = pp.DataFrame(data, missing_flag=999., mask=mask)
    fig, axes = tp.plot_timeseries(dataframe, show_meanline=True,
                                   grey_masked_samples='fill')
    mean_line = axes[0].lines[0].get_ydata()
    valid = ~mask[:, 0] & (data[:, 0] != 999.)
    np.testing.assert_allclose(mean_line, data[valid, 0].mean())
    assert len(axes[0].collections) == 1


@pytest.mark.parametrize("function, kwargs", [
    (tp.plot_graph, {}),
    (tp.plot_time_series_graph, {}),
])
def test_save_name_saves_the_given_figure(function, kwargs, tmp_path):
    """pyplot.savefig saved the current figure of pyplot, which is another
    one if the user created a further figure."""
    graph = np.zeros((2, 2, 2), dtype='<U3')
    graph[0, 1, 1] = '-->'
    fig, ax = plt.subplots(figsize=(3, 3))
    plt.figure(figsize=(7, 2))
    save_name = str(tmp_path / "graph.png")
    function(graph.copy(), fig_ax=(fig, ax), save_name=save_name, **kwargs)
    image = plt.imread(save_name)
    assert image.shape[0] == image.shape[1]
    assert (image[..., :3].min(axis=2) < 0.99).sum() > 0


def test_lagfuncs_with_lag_array():
    val_matrix = np.random.default_rng(0).random((2, 2, 4))
    matrix = tp.plot_lagfuncs(val_matrix,
                              setup_args={'lag_array': np.arange(4) * 5})
    assert matrix is not None


def test_scatterplots_gridlines_and_integer_data_with_mask():
    rng = np.random.default_rng(0)
    dataframe = pp.DataFrame(rng.standard_normal((50, 2)))
    tp.plot_scatterplots(dataframe, setup_args={'plot_gridlines': True})
    data = rng.integers(0, 3, (60, 2))
    mask = np.zeros(data.shape, dtype=bool)
    mask[:5] = True
    dataframe = pp.DataFrame(data, mask=mask)
    tp.plot_scatterplots(dataframe)
    tp.plot_densityplots(dataframe, add_densityplot_args={'categorical': [True, True]})
    # the dataframe is not modified
    assert dataframe.values[0].dtype.kind == 'i'


def test_write_csv_integer_values(tmp_path):
    graph = np.zeros((2, 2, 2), dtype='<U3')
    graph[0, 1, 1] = '-->'
    save_name = str(tmp_path / "graph.csv")
    tp.write_csv(graph, save_name=save_name,
                 val_matrix=(graph != '').astype(int),
                 link_width=(graph != '').astype(int))
    rows = open(save_name).read().splitlines()
    assert rows[1].split(',')[:4] == ['0', '1', '1', '-->']
    assert [float(v) for v in rows[1].split(',')[4:]] == [1., 1.]
