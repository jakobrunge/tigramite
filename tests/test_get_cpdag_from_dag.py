"""PCMCIbase.get_cpdag_from_dag: CPDAG of a stationary DAG template."""
import numpy as np
import pytest

from tigramite.pcmci_base import PCMCIbase


def _blank(N, p):
    g = np.zeros((N, N, p + 1), dtype='<U3')
    g[:] = ""
    return g


def _obj():
    return PCMCIbase.__new__(PCMCIbase)   # the method uses no instance state


def _edge(g, a, b):
    g[a, b, 0] = "-->"
    g[b, a, 0] = "<--"


def test_cpdag_compelled_and_reversible():
    # chain 0 -> 1 -> 2 (reversible) plus collider 0 -> 3 <- 2 (compelled);
    # a lagged autolink 3_{t-1} -> 3_t is kept and only reinforces the
    # already compelled collider at 3 (a lagged link into 1 would instead make
    # 0 -> 1 compelled via the unshielded collider 0_t -> 1_t <- 1_{t-1})
    g = _blank(4, 1)
    _edge(g, 0, 1); _edge(g, 1, 2); _edge(g, 0, 3); _edge(g, 2, 3)
    g[3, 3, 1] = "-->"
    cp = _obj().get_cpdag_from_dag(g)
    assert cp[0, 3, 0] == "-->" and cp[3, 0, 0] == "<--"
    assert cp[2, 3, 0] == "-->" and cp[3, 2, 0] == "<--"
    assert cp[0, 1, 0] == "o-o" and cp[1, 0, 0] == "o-o"
    assert cp[1, 2, 0] == "o-o" and cp[2, 1, 0] == "o-o"
    assert (cp[:, :, 1:] == g[:, :, 1:]).all()
    # input not mutated
    assert g[0, 1, 0] == "-->"


def test_cpdag_lagged_premise_orients_r1():
    # 0_{t-1} -> 1_t and 1_t - 2_t with 0, 2 non-adjacent: R1 gives 1 -> 2
    g = _blank(3, 1)
    g[0, 1, 1] = "-->"
    _edge(g, 1, 2)
    cp = _obj().get_cpdag_from_dag(g)
    assert cp[1, 2, 0] == "-->" and cp[2, 1, 0] == "<--"


def test_cpdag_rejects_contemporaneous_cycle():
    g = _blank(3, 1)
    _edge(g, 0, 1); _edge(g, 1, 2); _edge(g, 2, 0)
    with pytest.raises(ValueError, match="cycle"):
        _obj().get_cpdag_from_dag(g)


def test_cpdag_rejects_non_dag_marks():
    for mark in ("x-x", "o-o"):
        g = _blank(3, 1)
        g[0, 1, 0] = mark
        g[1, 0, 0] = mark
        with pytest.raises(ValueError, match="fully oriented"):
            _obj().get_cpdag_from_dag(g)
    g = _blank(3, 1)
    g[0, 1, 1] = "o-o"
    with pytest.raises(ValueError, match="lagged"):
        _obj().get_cpdag_from_dag(g)


def test_cpdag_rejects_unmirrored_or_self_marks():
    g = _blank(3, 1)
    g[0, 1, 0] = "-->"          # mirror missing
    with pytest.raises(ValueError, match="mirrored"):
        _obj().get_cpdag_from_dag(g)
    g = _blank(3, 1)
    g[0, 0, 0] = "-->"
    with pytest.raises(ValueError, match="self-link"):
        _obj().get_cpdag_from_dag(g)
    with pytest.raises(ValueError, match="shape"):
        _obj().get_cpdag_from_dag(np.zeros((3, 2, 2), dtype='<U3'))
