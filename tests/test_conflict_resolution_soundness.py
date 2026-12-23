"""Soundness properties of conflict_resolution='automatic'.

These tests pin the statements of the accompanying soundness note:

* Lemma (closed form): the batch resolution routine returns, per link, the
  direction of the strictly larger maximal confidence and 'x-x' on a tie,
  independently of the order of the proposals; it is equivariant under
  relabelling of the variables.
* Lagged R1 premises are certain (regression test for a lookup by variable
  pair that used the confidence of a contemporaneous arrow instead).
* Confidence of a collider = largest separating p-value (NaN/None ignored).
* Theorem (oracle equivalence): with a d-separation oracle, automatic mode
  returns the CPDAG, computed here by an independent brute-force enumeration
  of the Markov equivalence class (no PCMCI code involved), and coincides
  with conflict_resolution=True.
"""
import itertools

import numpy as np
import pytest

from tigramite.pcmci import PCMCI
from tigramite.pcmciplus import PCMCIplus
from tigramite.pcalg_engine import _separation_confidence
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.oracle_conditional_independence import \
    OracleCI
import tigramite.data_processing as pp


def _lin(x):
    return x


def _pcmci(N, T=50):
    rng = np.random.RandomState(0)
    return PCMCI(pp.DataFrame(rng.randn(T, N)), ParCorr(), verbosity=0)


def _blank(N, tau_max=1):
    return np.full((N, N, tau_max + 1), '', dtype='<U3')


def _set(g, a, b, mark):
    g[a, b, 0] = mark
    g[b, a, 0] = {'-->': '<--', '<--': '-->'}.get(mark, mark)


# ---------------------------------------------------------------------------
# Closed form of the batch resolution
# ---------------------------------------------------------------------------
def _closed_form(N, proposals, tol=1e-12):
    """Per link: no proposal -> 'o-o'; proposals in one direction only ->
    that direction (whatever their confidence, also -inf); both directions
    -> direction of the strictly larger maximum, 'x-x' within tol."""
    best = {}
    for (a, b, c) in proposals:
        best[(a, b)] = max(best[(a, b)], c) if (a, b) in best else c
    out = {}
    for a in range(N):
        for b in range(a + 1, N):
            has_ab, has_ba = (a, b) in best, (b, a) in best
            if not has_ab and not has_ba:
                out[(a, b)] = 'o-o'
            elif not has_ba:
                out[(a, b)] = '-->'
            elif not has_ab:
                out[(a, b)] = '<--'
            elif best[(a, b)] > best[(b, a)] + tol:
                out[(a, b)] = '-->'
            elif best[(b, a)] > best[(a, b)] + tol:
                out[(a, b)] = '<--'
            else:
                out[(a, b)] = 'x-x'
    return out


@pytest.mark.parametrize("seed", range(40))
def test_resolve_matches_closed_form_and_is_order_free(seed):
    rng = np.random.RandomState(seed)
    N = 5
    p = _pcmci(N)
    levels = [0.01, 0.2, 0.2, 0.5, np.inf, -np.inf]   # includes exact ties
    proposals = []
    for _ in range(rng.randint(1, 15)):
        a, b = rng.choice(N, 2, replace=False)
        c = levels[rng.randint(len(levels))] if rng.rand() < 0.5 \
            else float(rng.rand())
        proposals.append((int(a), int(b), c))
    expected = _closed_form(N, proposals)
    for trial in range(5):
        order = rng.permutation(len(proposals))
        g = _blank(N)
        for a in range(N):
            for b in range(a + 1, N):
                _set(g, a, b, 'o-o')
        committed = {}
        p._resolve_arrowhead_proposals(graph=g,
                                       proposals=[proposals[i] for i in order],
                                       committed=committed, tied=set())
        got = {(a, b): g[a, b, 0] for a in range(N) for b in range(a + 1, N)}
        assert got == expected
        # committed confidences are the per-direction maxima
        for (a, b), c in committed.items():
            assert c == max(cc for (x, y, cc) in proposals if (x, y) == (a, b))


@pytest.mark.parametrize("seed", range(20))
def test_resolve_is_equivariant_under_relabelling(seed):
    rng = np.random.RandomState(100 + seed)
    N = 5
    p = _pcmci(N)
    proposals = [(int(a), int(b), float(rng.choice([0.1, 0.3, rng.rand()])))
                 for a, b in (rng.choice(N, 2, replace=False)
                              for _ in range(10))]
    perm = rng.permutation(N)

    def run(props):
        g = _blank(N)
        for a in range(N):
            for b in range(a + 1, N):
                _set(g, a, b, 'o-o')
        p._resolve_arrowhead_proposals(graph=g, proposals=props,
                                       committed={}, tied=set())
        return g

    g0 = run(proposals)
    gp = run([(int(perm[a]), int(perm[b]), c) for (a, b, c) in proposals])
    for a in range(N):
        for b in range(N):
            assert gp[perm[a], perm[b], 0] == g0[a, b, 0]


def test_resolve_ignores_non_open_targets():
    p = _pcmci(3)
    g = _blank(3)
    _set(g, 0, 1, '-->')          # background knowledge
    _set(g, 1, 2, 'x-x')          # conflict from an earlier phase
    committed = {}
    changed = p._resolve_arrowhead_proposals(
        graph=g, proposals=[(1, 0, 0.9), (2, 1, 0.9)], committed=committed,
        tied=set())
    assert not changed and committed == {}
    assert g[0, 1, 0] == '-->' and g[1, 2, 0] == 'x-x'


# ---------------------------------------------------------------------------
# Confidence of colliders
# ---------------------------------------------------------------------------
def test_separation_confidence_is_largest_valid_pvalue():
    assert _separation_confidence([0.02, 0.7, 0.3]) == 0.7
    assert _separation_confidence([0.7, 0.3, 0.02]) == 0.7
    assert _separation_confidence([np.nan, 0.4]) == 0.4
    assert _separation_confidence([0.4, np.nan]) == 0.4
    assert _separation_confidence([None, 0.1]) == 0.1
    assert _separation_confidence([np.nan]) == -np.inf
    assert _separation_confidence([]) == -np.inf


# ---------------------------------------------------------------------------
# Lagged R1 premises are certain
# ---------------------------------------------------------------------------
def test_lagged_r1_premise_is_certain():
    """0_{t-1} --> 1_t o-o 2_t (0 not adjacent to 2) proposes 1 --> 2 with a
    certain premise. 3_t --> 2_t o-o 1_t proposes 2 --> 1 with confidence
    0.6. A weak contemporaneous arrow 0_t --> 1_t (0.05) must not be used as
    the confidence of the lagged premise."""
    N = 4
    p = _pcmci(N)
    g = _blank(N)
    _set(g, 0, 1, '-->')
    g[0, 1, 1] = '-->'
    _set(g, 1, 2, 'o-o')
    _set(g, 3, 2, '-->')
    out = p._pcalg_rules_timeseries_automatic(
        graph=g, ambiguous_triples=[],
        link_reliability={(0, 1): 0.05, (3, 2): 0.6})
    assert out[1, 2, 0] == '-->' and out[2, 1, 0] == '<--'


def test_two_certain_r1_firings_tie_as_conflict():
    """Both contradictory R1 conclusions have only lagged premises: exact tie,
    reported as 'x-x' (it cannot be broken without the variable order)."""
    N = 3
    p = _pcmci(N)
    g = _blank(N)
    _set(g, 1, 2, 'o-o')
    g[0, 1, 1] = '-->'          # 0_{t-1} --> 1_t, 0 not adjacent to 2
    g[0, 2, 1] = ''
    # second lagged premise into 2 from a variable not adjacent to 1
    g = np.concatenate([g, _blank(N)[:, :, :1]], axis=2)  # tau_max = 2
    g[0, 2, 2] = '-->'          # 0_{t-2} --> 2_t, 0_{t-2} not adjacent to 1_t
    out = p._pcalg_rules_timeseries_automatic(
        graph=g, ambiguous_triples=[], link_reliability={})
    assert out[1, 2, 0] == 'x-x' and out[2, 1, 0] == 'x-x'


# ---------------------------------------------------------------------------
# Oracle equivalence with an independent brute-force CPDAG
# ---------------------------------------------------------------------------
def _random_links(N, seed, tau_max):
    rng = np.random.RandomState(seed)
    order = list(rng.permutation(N))
    links = {j: ([((j, -1), 0.4, _lin)] if rng.rand() < 0.6 else [])
             for j in range(N)}
    for j in range(N):
        for i in range(N):
            if i != j:
                for lag in range(1, tau_max + 1):
                    if rng.rand() < 0.3 / tau_max:
                        links[j].append(((i, -lag), 0.3, _lin))
    for a in range(N):
        for b in range(a + 1, N):
            if rng.rand() < 0.45:
                links[order[b]].append(((order[a], 0), 0.3, _lin))
    return links


def _bruteforce_cpdag(links, N, tau_max):
    lagged = {(i, j, -lag) for j, l in links.items()
              for ((i, lag), _, _) in l if lag != 0}
    cdir = {(i, j) for j, l in links.items() for ((i, lag), _, _) in l
            if lag == 0}
    skel = sorted({tuple(sorted(e)) for e in cdir})
    cskel = {frozenset(e) for e in skel}

    def adjacent(a, b):
        (i, ta), (j, tb) = a, b
        if ta == tb:
            return frozenset((i, j)) in cskel
        return (i, j, tb - ta) in lagged if ta < tb else (j, i, ta - tb) in lagged

    def colliders(orient):
        out = set()
        for k in range(N):
            par = [(i, -lag) for (i, j, lag) in lagged if j == k]
            par += [(i, 0) for (i, j) in orient if j == k]
            for a, b in itertools.combinations(par, 2):
                if not adjacent(a, b):
                    out.add((frozenset((a, b)), k))
        return out

    def acyclic(edges):
        nodes, e = set(range(N)), set(edges)
        while nodes:
            src = [v for v in nodes if not any(j == v and i in nodes
                                               for (i, j) in e)]
            if not src:
                return False
            nodes -= set(src)
        return True

    truth = colliders(cdir)
    members = []
    for bits in itertools.product([0, 1], repeat=len(skel)):
        o = {(a, b) if bit == 0 else (b, a) for (a, b), bit in zip(skel, bits)}
        if acyclic(o) and colliders(o) == truth:
            members.append(o)
    g = _blank(N, tau_max)
    for (i, j, lag) in lagged:
        g[i, j, lag] = '-->'
    for (a, b) in skel:
        dirs = {(a, b) in m for m in members}
        _set(g, a, b, '-->' if dirs == {True} else
             '<--' if dirs == {False} else 'o-o')
    return g


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("rule", ['majority', 'conservative'])
def test_oracle_automatic_equals_bruteforce_cpdag(seed, rule):
    N, tau_max = 4, 1 + seed % 2
    links = _random_links(N, seed, tau_max)
    truth = _bruteforce_cpdag(links, N, tau_max)
    graphs = {}
    for cr in ['automatic', True]:
        pcmci = PCMCIplus(pp.DataFrame(np.random.RandomState(0).randn(100, N)),
                      OracleCI(links=links, tau_max=tau_max), verbosity=0)
        graphs[cr] = pcmci.run_pcmciplus(
            tau_min=0, tau_max=tau_max, contemp_collider_rule=rule,
            conflict_resolution=cr)['graph']
    assert (graphs['automatic'] == 'x-x').sum() == 0
    np.testing.assert_array_equal(graphs['automatic'], graphs[True])
    np.testing.assert_array_equal(graphs['automatic'], truth)
