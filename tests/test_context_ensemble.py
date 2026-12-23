"""structural_causal_process_ensemble with temporal and spatial context
variables (node_classification), which replaces the removed ContextModel."""
import numpy as np
import pytest
from numpy.random import SeedSequence

from tigramite.toymodels import structural_causal_processes as toys


def lin(x):
    return x


# System 0, 1, 2; temporal contexts 3, 4; spatial context 5
LINKS = {0: [((0, -1), 0.3, lin), ((3, -1), 0.6, lin), ((4, -1), 0.9, lin)],
         1: [((1, -1), 0.4, lin)],
         2: [((2, -1), 0.3, lin), ((1, -2), -0.5, lin), ((4, -1), 0.5, lin),
             ((5, 0), 0.6, lin)],
         3: [((3, -1), 0.5, lin)],
         4: [],
         5: []}
NODES = {0: "system", 1: "system", 2: "system",
         3: "time_context", 4: "time_context", 5: "space_context"}


def _ensemble(M=4, T=200, seed=1, links=LINKS, nodes=NODES, **kwargs):
    return toys.structural_causal_process_ensemble(
        realizations=M, ensemble_seed=seed, node_classification=nodes,
        links=links, T=T, **kwargs)


def test_contexts_shared_and_constant():
    data, nonvalid = _ensemble()
    assert data.shape == (4, 200, 6) and not nonvalid
    for m in range(1, 4):
        # temporal contexts are the same time series in all datasets
        np.testing.assert_array_equal(data[0][:, [3, 4]], data[m][:, [3, 4]])
    for m in range(4):
        # spatial context is constant in time
        assert np.ptp(data[m][:, 5]) == 0
    # ... and differs between datasets
    assert len(np.unique(data[:, 0, 5])) == 4


def test_system_noise_independent_across_datasets():
    """ContextModel used the same seed for the system variables of every
    dataset, so a system variable without context ancestors was identical
    in all datasets."""
    data, _ = _ensemble()
    assert not np.array_equal(data[0][:, 1], data[1][:, 1])
    assert abs(np.corrcoef(data[0][:, 1], data[1][:, 1])[0, 1]) < 0.3


def test_system_equations_hold():
    data, _ = _ensemble(T=300)
    for m in range(4):
        x = data[m]
        # X1 is an AR(1) process with unit noise
        resid = x[1:, 1] - 0.4 * x[:-1, 1]
        assert 0.7 < resid.var() < 1.3
        # X2 depends on the spatial context of its dataset
        resid = (x[2:, 2] - 0.3 * x[1:-1, 2] + 0.5 * x[:-2, 1]
                 - 0.5 * x[1:-1, 4] - 0.6 * x[2:, 5])
        assert 0.7 < resid.var() < 1.3


def test_reproducible_and_seed_none():
    a, _ = _ensemble(seed=5)
    b, _ = _ensemble(seed=5)
    c, _ = _ensemble(seed=6)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    d, _ = _ensemble(seed=None)
    assert d.shape == a.shape
    e, _ = _ensemble(seed=SeedSequence(5))
    assert e.shape == a.shape


def test_any_node_order():
    """Context variables need not come after the system variables."""
    perm = {0: 3, 1: 4, 2: 5, 3: 0, 4: 1, 5: 2}
    links = {perm[j]: [((perm[i], lag), c, f) for ((i, lag), c, f) in LINKS[j]]
             for j in LINKS}
    nodes = {perm[j]: t for j, t in NODES.items()}
    data, _ = _ensemble(links=links, nodes=nodes)
    np.testing.assert_array_equal(data[0][:, 0], data[2][:, 0])
    assert np.ptp(data[1][:, 2]) == 0


def test_without_node_classification_unchanged():
    links = {0: [((0, -1), 0.5, lin)], 1: [((1, -1), 0.5, lin), ((0, 0), 0.5, lin)]}
    data, _ = toys.structural_causal_process_ensemble(
        realizations=3, ensemble_seed=2, links=links, T=50)
    for m in range(3):
        single, _ = toys.structural_causal_process(links, T=50, seed=3 * 2 + m)
        np.testing.assert_array_equal(data[m], single)


def test_intervention_on_system_variable():
    data, _ = _ensemble(intervention={1: np.full(200, 2.)},
                        intervention_type='hard')
    assert np.all(data[:, :, 1] == 2.)
    with pytest.raises(ValueError, match="system"):
        _ensemble(intervention={3: np.zeros(200)})


@pytest.mark.parametrize("links, match", [
    ({**LINKS, 3: [((0, -1), 0.5, lin)]}, "temporal context"),
    ({**LINKS, 3: [((5, 0), 0.5, lin)]}, "temporal context"),
    ({**LINKS, 5: [((5, -1), 0.5, lin)]}, "spatial context"),
    ({**LINKS, 5: [((0, 0), 0.5, lin)]}, "spatial context"),
])
def test_invalid_context_links(links, match):
    with pytest.raises(ValueError, match=match):
        _ensemble(links=links)


def test_invalid_node_classification_and_noises():
    with pytest.raises(ValueError, match="same keys"):
        _ensemble(nodes={j: t for j, t in NODES.items() if j != 5})
    with pytest.raises(ValueError, match="values"):
        _ensemble(nodes={**NODES, 5: "context"})
    with pytest.raises(ValueError, match="callables"):
        _ensemble(noises=np.zeros((240, 6)))

