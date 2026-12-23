"""PCMCIbase._get_dag_from_cpdag (model selection in run_optimize_alpha_of):
every adjacency is oriented, also for conflicting (x-x) links and circle
components that are not chordal."""
import numpy as np
import pytest

from tigramite import data_processing as pp
from tigramite.pcmciplus import PCMCIplus
from tigramite.independence_tests.parcorr import ParCorr

REVERSE = {'-->': '<--', 'o-o': 'o-o', 'x-x': 'x-x'}


def _graph(N, edges):
    g = np.full((N, N, 2), '', dtype='<U3')
    for i, j, link in edges:
        g[i, j, 0] = link
        g[j, i, 0] = REVERSE[link]
    return g


def _is_acyclic(adj):
    A = adj.astype(int)
    return all(np.trace(np.linalg.matrix_power(A, k)) == 0
               for k in range(1, len(A) + 1))


@pytest.fixture
def pcmciplus():
    data = np.random.default_rng(0).standard_normal((100, 4))
    return PCMCIplus(pp.DataFrame(data), ParCorr())


@pytest.mark.parametrize("edges", [
    [(0, 1, 'x-x'), (1, 2, 'o-o')],
    [(0, 1, 'o-o'), (1, 2, 'o-o'), (2, 3, 'o-o'), (3, 0, 'o-o')],
    [(0, 1, 'x-x'), (1, 2, 'x-x'), (2, 3, 'x-x'), (3, 0, 'o-o'), (0, 2, 'o-o')],
])
def test_all_adjacencies_oriented(pcmciplus, edges):
    g = _graph(4, edges)
    dag = pcmciplus._get_dag_from_cpdag(g, variable_order=[0, 1, 2, 3])
    contemp = dag[:, :, 0]
    assert set(np.unique(contemp)) <= {'', '-->', '<--'}
    # same skeleton as the input
    assert np.array_equal(contemp != '', g[:, :, 0] != '')
    for i, j in zip(*np.where(contemp == '-->')):
        assert contemp[j, i] == '<--'
    assert _is_acyclic(contemp == '-->')
