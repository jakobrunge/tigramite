"""Tests for the link budget of generate_structural_causal_process.

Each directed pair (i, j) carries at most one cross-link (<= N(N-1) total);
contemporaneous links must be acyclic (<= N(N-1)/2); lagged links may close
feedback cycles, including i -> j and j -> i for N=2.
"""
import itertools
import pytest
import tigramite.toymodels.structural_causal_processes as toys


def _cross_links(links):
    """Return {(i, j): lag} for all cross-links i -> j (auto-links dropped)."""
    out = {}
    for j, parents in links.items():
        for (i, lag), _, _ in parents:
            if i != j:
                assert (i, j) not in out, "two links on one directed pair"
                out[(i, j)] = lag
    return out


def _is_acyclic(N, edges):
    """Brute-force oracle: a digraph is acyclic iff some vertex permutation
    orients every edge forward."""
    for order in itertools.permutations(range(N)):
        pos = {v: k for k, v in enumerate(order)}
        if all(pos[i] < pos[j] for i, j in edges):
            return True
    return False


def _gen(**kw):
    kw.setdefault('dependency_coeffs', [0.3])
    kw.setdefault('auto_coeffs', [0.5])
    return toys.generate_structural_causal_process(**kw)[0]


@pytest.mark.parametrize('seed', range(20))
def test_n2_lagged_bidirected_feedback(seed):
    cl = _cross_links(_gen(N=2, L=2, contemp_fraction=0., max_lag=3,
                           seed=seed))
    assert set(cl) == {(0, 1), (1, 0)}
    assert all(lag < 0 for lag in cl.values())


@pytest.mark.parametrize('seed', range(20))
def test_n2_contemp_plus_reverse_lagged(seed):
    cl = _cross_links(_gen(N=2, L=2, contemp_fraction=0.5, max_lag=2,
                           seed=seed))
    assert set(cl) == {(0, 1), (1, 0)}
    assert sorted(lag == 0 for lag in cl.values()) == [False, True]


@pytest.mark.parametrize('seed', range(20))
def test_contemp_excess_dropped_not_converted(seed):
    # frac=1 asks for 2 contemp links on N=2; only 1 is acyclic, and no
    # lagged link may be substituted for the dropped one.
    cl = _cross_links(_gen(N=2, L=2, contemp_fraction=1., max_lag=2,
                           seed=seed))
    assert len(cl) == 1 and list(cl.values()) == [0]


@pytest.mark.parametrize('seed', range(10))
def test_n3_full_budget_forced_structure(seed):
    # L = N(N-1) = 6, frac = 0.5: 3 contemp links (a full DAG tournament)
    # and the 3 reverse directions lagged.
    cl = _cross_links(_gen(N=3, L=6, contemp_fraction=0.5, max_lag=2,
                           seed=seed))
    contemp = [e for e, lag in cl.items() if lag == 0]
    lagged = [e for e, lag in cl.items() if lag < 0]
    assert len(contemp) == 3 and len(lagged) == 3
    assert set(lagged) == {(j, i) for i, j in contemp}
    assert _is_acyclic(3, contemp)


@pytest.mark.parametrize('N', [1, 2, 3, 4, 5])
@pytest.mark.parametrize('L', [0, 1, 3, 6, 10, 20, 25])
@pytest.mark.parametrize('frac', [0., 0.3, 0.5, 0.8, 1.])
@pytest.mark.parametrize('max_lag', [0, 1, 3])
def test_budget_invariants(N, L, frac, max_lag):
    n_dir = N * (N - 1)
    eff = min(L, n_dir)
    f = 1. if max_lag == 0 else frac
    exp_contemp = min(int(f * eff), n_dir // 2)
    exp_lagged = eff - int(f * eff)
    for seed in range(5):
        cl = _cross_links(_gen(N=N, L=L, contemp_fraction=frac,
                               max_lag=max_lag, seed=seed))
        contemp = [e for e, lag in cl.items() if lag == 0]
        lagged = [e for e, lag in cl.items() if lag < 0]
        assert len(contemp) == exp_contemp
        assert len(lagged) == exp_lagged
        assert all(-max_lag <= lag for lag in cl.values())
        assert _is_acyclic(N, contemp)


# Golden outputs produced by the pre-change implementation; the change must
# leave every configuration with L <= N(N-1)/2, contemp_fraction == 0, or
# max_lag == 0 bit-identical for a given seed.
GOLDEN = [
    (dict(N=4, L=5, contemp_fraction=0.3, max_lag=2, seed=3),
     {0: [(0, -1, 0.5)],
      1: [(0, -2, -0.5), (1, -1, 0.5), (2, -1, -0.5), (3, 0, 0.5)],
      2: [(2, -1, 0.5), (3, -1, 0.5)],
      3: [(1, -1, -0.5), (3, -1, 0.7)]}),
    (dict(N=3, L=4, contemp_fraction=0., max_lag=2, seed=7),
     {0: [(0, -1, 0.7), (1, -2, -0.5)],
      1: [(0, -1, 0.5), (1, -1, 0.7)],
      2: [(0, -1, -0.5), (1, -1, 0.5), (2, -1, 0.5)]}),
    (dict(N=3, L=5, contemp_fraction=0.5, max_lag=0, seed=11),
     {0: [], 1: [(0, 0, -0.5), (2, 0, 0.5)], 2: [(0, 0, 0.5)]}),
]


@pytest.mark.parametrize('kw,expected', GOLDEN)
def test_backward_compatible_golden(kw, expected):
    links, _ = toys.generate_structural_causal_process(**kw)
    got = {j: sorted((p, lag, c) for (p, lag), c, _ in v)
           for j, v in links.items()}
    assert got == expected
