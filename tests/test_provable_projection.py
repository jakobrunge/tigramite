"""Independent validation for the exact stationary-graph projection
(arXiv:2310.05526, with the VAR-reachability common-ancestor engine) in
Tigramite's OracleCI / CausalEffects / graphs.

These tests do NOT compare against Tigramite's own engine. They build
INDEPENDENT ground-truth oracles from scratch on an explicit unrolling of the
infinite graph (bidirected templates become latent forks built here):

  * dag_dsep / dag_dsep_converged : d-separation in the unrolled DAG, via a
        self-contained Bayes-ball implementation; OracleCI._is_dsep must agree.
  * reachability, common ancestors (ts-DAGs and ts-ADMGs, including graphs
        with periods >= 10 and common ancestors far beyond the maximum lag),
        the window marginal (latent projection with unobserved component
        series), and stationary-MAG ancestrality, by breadth-first search on
        the unrolled graph.

Answers that can only switch from "no" to "yes" as the unrolling deepens are
accepted as "no" only once they persist over a much deeper unroll. Every test
also asserts that both answers occurred, so it cannot pass vacuously.

Run with:  pytest -q test_provable_projection.py
"""
import random
import warnings
from collections import deque
from itertools import combinations

import numpy as np
import pytest

from tigramite.independence_tests.oracle_conditional_independence import OracleCI

warnings.simplefilter("ignore")


# --------------------------------------------------------------------------- #
#  Independent ground truth: d-separation in the unrolled latent SCM DAG       #
# --------------------------------------------------------------------------- #
def _bayes_ball_dsep(parents, children, X, Y, Z):
    """Plain Bayes-ball (Shachter 1998) d-separation on a finite DAG given as
    parent/child adjacency dicts. Returns True iff X and Y are d-separated
    given Z. Independent of any Tigramite graph code."""
    from collections import deque
    Zs = set(Z)
    # state: (node, came_from_child) -- came_from_child=True means the ball
    # arrived via an edge out of the node (from a child), i.e. moving "up".
    visited = set()
    queue = deque((x, True) for x in X)
    while queue:
        node, from_child = queue.popleft()
        if (node, from_child) in visited:
            continue
        visited.add((node, from_child))
        if node not in Zs and node in Y:
            return False
        if from_child:
            # arriving from a child: if not in Z, pass to parents (up) and
            # children (down)
            if node not in Zs:
                for p in parents.get(node, ()):
                    queue.append((p, True))
                for c in children.get(node, ()):
                    queue.append((c, False))
        else:
            # arriving from a parent: if not in Z pass to children; if in Z
            # (or a descendant of Z is... no: exact rule) bounce to parents
            if node not in Zs:
                for c in children.get(node, ()):
                    queue.append((c, False))
            else:
                for p in parents.get(node, ()):
                    queue.append((p, True))
    return True


def dag_dsep(links, X, Y, Z, deep=22):
    """d-separation among observed vertices in the infinite SCM, approximated by
    a deep finite unroll and Bayes-ball reachability. Returns None if a
    queried vertex falls outside the unrolled window."""
    N = len(links)
    nodes = {(v, s) for v in range(N) for s in range(-deep, 1)}
    parents = {}
    children = {}
    for j in links:
        for lp in links[j]:
            (i, lag) = lp[0] if len(lp) == 3 else lp
            coeff = lp[1] if len(lp) == 3 else 1.0
            if coeff == 0:
                continue
            for s in range(-deep, 1):
                if -deep <= s + lag <= 0:
                    parents.setdefault((j, s), set()).add((i, s + lag))
                    children.setdefault((i, s + lag), set()).add((j, s))
    Xs = {tuple(x) for x in X}
    Ys = {tuple(y) for y in Y}
    Zs = {tuple(z) for z in Z}
    for s in Xs | Ys | Zs:
        if s not in nodes:
            return None
    return _bayes_ball_dsep(parents, children, Xs, Ys, Zs)


# --------------------------------------------------------------------------- #
#  Independent MAG m-separation (ancestral-graph criterion)                    #
# --------------------------------------------------------------------------- #
_MARKS = {"-->": ("tail", "arrow"), "<--": ("arrow", "tail"),
          "<->": ("arrow", "arrow"), "---": ("tail", "tail")}


def build_mag_edges(graph, N, tau_max, window):
    """Instantiate the stationary MAG template graph[i,j,tau] (edge between
    (i, s-tau) and (j, s)) at every shift s whose both endpoints lie in
    [-window, 0]. Vertices are (v, lag<=0); each endpoint carries a mark."""
    adj = {}

    def add(u, w, mu, mw):
        adj[(u, w)] = (mu, mw)
        adj[(w, u)] = (mw, mu)

    for i in range(N):
        for j in range(N):
            for tau in range(tau_max + 1):
                e = graph[i, j, tau]
                if e not in _MARKS:
                    continue
                mu, mw = _MARKS[e]
                for s in range(-window, 1):
                    u = (i, s - tau)
                    w = (j, s)
                    if -window <= s - tau <= 0 and -window <= s <= 0 and u != w:
                        add(u, w, mu, mw)
    return adj


def _mag_ancestors(adj, nodes):
    parents = {}
    for (u, w), (mu, mw) in adj.items():
        if mu == "tail" and mw == "arrow":      # u --> w
            parents.setdefault(w, set()).add(u)
    anc = set()
    stack = list(nodes)
    seen = set(nodes)
    while stack:
        x = stack.pop()
        anc.add(x)
        for p in parents.get(x, ()):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return anc


def mag_msep(adj, X, Y, Z):
    """m-separation: True iff no m-connecting path X..Y given Z. A path is
    m-connecting iff every non-collider is not in Z and every collider is an
    ancestor of (or in) Z."""
    from collections import deque

    Xs = [tuple(x) for x in X]
    Ys = set(tuple(y) for y in Y)
    Zs = set(tuple(z) for z in Z)
    ancZ = _mag_ancestors(adj, Zs)

    neighbors = {}
    for (u, w), (mu, mw) in adj.items():
        neighbors.setdefault(u, []).append((w, mu, mw))

    visited = set()
    dq = deque()
    for x in Xs:
        if x in Ys:
            return False
        for (w, mu, mw) in neighbors.get(x, []):
            st = (x, w, mw)
            if st not in visited:
                visited.add(st)
                dq.append(st)

    while dq:
        (_prev, cur, arr_mark) = dq.popleft()
        if cur in Ys:
            return False
        for (nxt, dep_mark, nxt_mark) in neighbors.get(cur, []):
            collider = (arr_mark == "arrow" and dep_mark == "arrow")
            if collider:
                if cur not in ancZ:
                    continue
            else:
                if cur in Zs:
                    continue
            st = (cur, nxt, nxt_mark)
            if st not in visited:
                visited.add(st)
                dq.append(st)
    return True


# --------------------------------------------------------------------------- #
#  Random graph generators                                                     #
# --------------------------------------------------------------------------- #
def _random_links(rng, N, max_cross_lag=3, density=0.5, auto=True):
    links = {}
    for j in range(N):
        l = [((j, -1), 0.5, "l")] if auto else []
        for i in range(N):
            if i != j and rng.random() < density:
                l.append(((i, -rng.randint(1, max_cross_lag)), 0.4, "l"))
        links[j] = l
    return links


# --------------------------------------------------------------------------- #
#  Tests                                                                       #
# --------------------------------------------------------------------------- #
def dag_dsep_converged(links, X, Y, Z, deep0=22):
    """dag_dsep on a deep enough unroll. d-connection can only appear as the
    unroll deepens, so d-separation is accepted once it persists over an
    8 times deeper unroll."""
    deep = deep0
    a = dag_dsep(links, X, Y, Z, deep=deep)
    while deep <= 3000:
        b = dag_dsep(links, X, Y, Z, deep=8 * deep)
        if a == b:
            return a
        deep *= 8
        a = b
    raise RuntimeError("unrolling did not converge")


@pytest.mark.parametrize("seed,auto", [(1, True), (2, True), (3, False),
                                       (4, False)])
def test_oracle_dsep_matches_independent_dag(seed, auto):
    """OracleCI d-separation == independent Bayes-ball d-separation (DAG
    case). Without autodependency the Psi sequence can have long periods and
    out-of-window confounders can lie deep in the past."""
    rng = random.Random(seed)
    checked = separated = 0
    for _ in range(8):
        N = rng.randint(2, 3)
        links = _random_links(rng, N, max_cross_lag=3 if auto else 4,
                              auto=auto)
        try:
            o = OracleCI(links=links, verbosity=0)
        except ValueError:
            continue
        mcl = o.max_condition_lag
        near = [(v, -t) for v in range(N) for t in range(mcl // 2 + 1)]
        full = [(v, -t) for v in range(N) for t in range(mcl + 1)]
        cnt = 0
        for X in [[a] for a in near]:
            for Y in [[b] for b in near if b != X[0]]:
                zpool = [w for w in full if w not in (X[0], Y[0])]
                for zc in range(0, 2):
                    for Z in combinations(zpool, zc):
                        cnt += 1
                        if cnt % 9:
                            continue
                        Z = list(Z)
                        truth = dag_dsep_converged(links, X, Y, Z)
                        if truth is None:
                            continue
                        assert o._is_dsep(X, Y, Z) == truth, (links, X, Y, Z)
                        checked += 1
                        separated += truth
    assert 0 < separated < checked



def test_deep_confounder_b1():
    """In the style of Example B.1 of arXiv:2310.05526: a confounder deeper
    than tau_max is detected (the projection encodes it as a bidirected edge;
    a truncated search would miss it)."""
    links = {0: [((0, -5), .5, "l"), ((1, -1), .5, "l")],
             1: [((1, -3), .5, "l")]}
    o = OracleCI(links=links, tau_max=5, verbosity=0)
    # X0_{t-1} and X1_t share the deep confounder X1_{t-12}: NOT d-separated.
    assert o._is_dsep([(0, -1)], [(1, 0)], []) is False


def test_pcmciplus_regime_conditions_to_2taumax():
    """Conditions at lags between tau_max and 2*tau_max (PCMCI+ parent regime)
    are representable and give correct d-separation."""
    links = {0: [((0, -1), .5, "l"), ((1, -2), .4, "l")],
             1: [((1, -1), .5, "l"), ((0, -2), .4, "l")]}
    o = OracleCI(links=links, tau_max=2, verbosity=0)  # max_condition_lag = 4
    for Z in ([(0, -3)], [(1, -4)], []):
        truth = dag_dsep(links, [(0, 0)], [(1, 0)], Z)
        assert o._is_dsep([(0, 0)], [(1, 0)], Z) == truth, Z


def test_out_of_window_query_answered_exactly():
    """A query deeper than max_condition_lag is answered on the exact finite
    graph of the window that contains it, which is built on demand (no
    heuristic fallback; such a query used to raise). See
    test_oracle_window_on_demand.py."""
    links = {0: [((0, -1), .5, "l"), ((1, -1), .4, "l")],
             1: [((1, -1), .5, "l")]}
    o = OracleCI(links=links, tau_max=1, verbosity=0)  # max_condition_lag = 2
    for Z in ([(0, -9)], [(1, -1), (0, -1)], [(1, -7), (0, -1)]):
        truth = dag_dsep(links, [(0, 0)], [(1, 0)], Z)
        assert o._is_dsep([(0, 0)], [(1, 0)], Z) == truth, Z
    assert o.max_condition_lag == 2



# =========================================================================== #
#  Engine-level tests: VAR reachability, common ancestors, window marginals,  #
#  and stationary-MAG ancestrality against explicit unrolling.                #
#                                                                             #
#  Ground truth is computed here from scratch: the infinite graph is unrolled #
#  to a finite depth, bidirected templates become latent forks built here    #
#  (not via canonical_ts_dag), and ancestor sets are found by plain BFS.      #
#  Common ancestry and latent confounding can only appear, never disappear,  #
#  as the unrolling deepens; a negative answer is accepted only if it        #
#  persists over a much deeper unroll (_converged). Answers that involve     #
#  only a bounded time range (reachability, ancestrality, directed edges of  #
#  the marginal) are exact at the depth used.                                 #
# =========================================================================== #
from tigramite.time_series_graph_projection import (
    TsADMG, VARReachability, have_common_ancestor, ts_admg,
    check_stationary_mag)


def _random_templates(rng, N, L, indeg, auto, contemp=0.0, parallel=0.0):
    """Directed templates ((i, lag), j) of a random stationary ts-DAG with
    maximum lag exactly L. Contemporaneous edges only go from lower to higher
    index, so Phi(0) is acyclic."""
    directed = set()
    if auto:
        directed |= {((j, 1), j) for j in range(N)}
    q = min(1.0, indeg / max(1, N - 1))
    for j in range(N):
        for i in range(N):
            if i != j and rng.random() < q:
                lag = rng.randint(1, L)
                directed.add(((i, lag), j))
                if L > 1 and rng.random() < parallel:
                    directed.add(((i, rng.choice(
                        [s for s in range(1, L + 1) if s != lag])), j))
            if i < j and rng.random() < contemp:
                directed.add(((i, 0), j))
    if not any(lag == L for (_, lag), _ in directed):
        i, j = rng.sample(range(N), 2)
        directed.add(((i, L), j))
    return directed


def _random_bidirected(rng, N, L, nb, directed):
    """nb bidirected templates ((i, lag), j), i != j, on cells not occupied
    by a directed template; contemporaneous ones are stored once."""
    occupied = set()
    for (i, lag), j in directed:
        occupied.add((i, lag, j))
        if lag == 0:
            occupied.add((j, 0, i))
    out = set()
    for _ in range(100 * nb):
        if len(out) == nb:
            break
        i, j = rng.sample(range(N), 2)
        lag = rng.randint(0, L)
        if lag == 0 and i > j:
            i, j = j, i
        if (i, lag, j) not in occupied:
            out.add(((i, lag), j))
            occupied.add((i, lag, j))
            if lag == 0:
                occupied.add((j, 0, i))
    return out


def _unrolled_parents(directed, bidirected, N, depth):
    """Parent lists of the unrolled graph on times [-depth, 0]. Vertex
    (v, s) is X_v at time s; bidirected template number k contributes the
    latent fork ('lat', k, s) at the time s of its earlier endpoint."""
    par = {}
    for (i, lag), j in directed:
        for s in range(-depth + lag, 1):
            par.setdefault((j, s), []).append((i, s - lag))
    for k, ((i, lag), j) in enumerate(sorted(bidirected)):
        for s in range(-depth + lag, 1):
            lat = ("lat", k, s - lag)
            par.setdefault((i, s - lag), []).append(lat)
            par.setdefault((j, s), []).append(lat)
    return par


def _ancestors(par, start):
    """All ancestors of start (including start) by breadth-first search."""
    seen = {start}
    queue = deque([start])
    while queue:
        for p in par.get(queue.popleft(), ()):
            if p not in seen:
                seen.add(p)
                queue.append(p)
    return seen


def _converged(fn, depth0, factor=8, cap=40000):
    """fn(depth) for a property that can only switch from False to True as
    the depth grows: True is exact; False is accepted once it persists over
    a factor-times deeper unroll."""
    depth = depth0
    a = fn(depth)
    while depth <= cap:
        b = fn(factor * depth)
        if a == b:
            return a
        depth *= factor
        a = b
    raise RuntimeError("unrolling did not converge")


def _common_ancestor_truth(directed, bidirected, N, L, i, tau_i, j):
    """(answer, depth of the shallowest common ancestor or None) for the
    vertices X_i(t - tau_i) and X_j(t)."""
    def common(depth):
        par = _unrolled_parents(directed, bidirected, N, depth)
        return _ancestors(par, (i, -tau_i)) & _ancestors(par, (j, 0))

    depth0 = tau_i + 8 * N * max(L, 1) + 50
    answer = _converged(lambda d: bool(common(d)), depth0)
    if not answer:
        return False, None
    shallowest = min(-(x[2] if x[0] == "lat" else x[1])
                     for x in common(8 * depth0))
    return True, shallowest


def _max_lag(directed, bidirected=()):
    return max([lag for (_, lag), _ in directed]
               + [lag for (_, lag), _ in bidirected] + [1])


def _mixed_graph(rng):
    """Random ensemble: with or without autodependency, contemporaneous and
    parallel lagged edges."""
    N, L = rng.randint(2, 5), rng.randint(1, 5)
    return N, _random_templates(rng, N, L, rng.choice([1.0, 2.0]),
                                auto=rng.random() < 0.5, contemp=0.2,
                                parallel=0.3)


def _long_period_graph(rng, min_period=10):
    """Adversarial ensemble: no autodependency and sparse long lags, kept
    only if the period of the Psi sequence is at least min_period, so that
    transients are long and common ancestors lie deep in the past. (The
    engine is used only to select graphs, not to judge them.)"""
    while True:
        N, L = rng.randint(4, 7), rng.randint(5, 8)
        directed = _random_templates(rng, N, L, 1.0, auto=False, contemp=0.1)
        if VARReachability(TsADMG(list(range(N)), directed, set())).P \
                >= min_period:
            return N, directed


@pytest.mark.parametrize("seed", [11, 12])
def test_reachability_matches_unrolling(seed):
    """Psi(tau)[a, k] == 1 iff X_k(t - tau) is an ancestor of X_a(t). Only
    times in [t - tau, t] are involved, so the unrolling is exact."""
    rng = random.Random(seed)
    checked = positives = 0
    for _ in range(40):
        N, directed = _mixed_graph(rng)
        var = VARReachability(TsADMG(list(range(N)), directed, set()))
        horizon = var.t0 + 2 * var.P + 5
        for _ in range(15):
            a, k = rng.randrange(N), rng.randrange(N)
            tau = rng.randint(0, horizon)
            par = _unrolled_parents(directed, set(), N, tau)
            truth = (k, -tau) in _ancestors(par, (a, 0))
            got = bool(var._psi_at(tau)[var._idx[a], var._idx[k]])
            assert got == truth, (directed, a, k, tau)
            checked += 1
            positives += truth
    assert 0 < positives < checked


@pytest.mark.parametrize("seed", [21, 22])
def test_common_ancestors_random_graphs(seed):
    """have_common_ancestor == common ancestor in the unrolled DAG."""
    rng = random.Random(seed)
    answers = []
    for _ in range(30):
        N, directed = _mixed_graph(rng)
        G = TsADMG(list(range(N)), directed, set())
        var = VARReachability(G)
        L = _max_lag(directed)
        for _ in range(6):
            i, j = rng.randrange(N), rng.randrange(N)
            tau_i = rng.randint(0, 2 * L + 1)
            truth, _ = _common_ancestor_truth(directed, set(), N, L,
                                              i, tau_i, j)
            got = have_common_ancestor(G, (i, tau_i), (j, 0), _var=var)
            assert got == truth, (directed, i, tau_i, j)
            answers.append(truth)
    assert any(answers) and not all(answers)


def test_common_ancestors_long_periods():
    """Graphs with periods >= 10: shallowest common ancestors lie far beyond
    any fixed multiple of the maximum lag, and negative answers rest on
    residue classes rather than on depth."""
    rng = random.Random(31)
    deep = negatives = 0
    for _ in range(15):
        N, directed = _long_period_graph(rng)
        G = TsADMG(list(range(N)), directed, set())
        var = VARReachability(G)
        L = _max_lag(directed)
        for _ in range(8):
            i, j = rng.randrange(N), rng.randrange(N)
            tau_i = rng.randint(0, 2 * L + 1)
            truth, shallowest = _common_ancestor_truth(directed, set(), N, L,
                                                       i, tau_i, j)
            got = have_common_ancestor(G, (i, tau_i), (j, 0), _var=var)
            assert got == truth, (directed, i, tau_i, j)
            negatives += not truth
            deep += truth and shallowest > 4 * L
    assert deep > 0 and negatives > 0


@pytest.mark.parametrize("seed", [41, 42])
def test_common_ancestors_admg(seed):
    """ADMG common ancestry (a bidirected edge counts as a latent common
    cause) == common ancestor in the unrolled DAG with latent forks."""
    rng = random.Random(seed)
    answers = []
    for _ in range(25):
        N, directed = _mixed_graph(rng)
        L = _max_lag(directed)
        bidirected = _random_bidirected(rng, N, L + 1, rng.randint(1, 3),
                                        directed)
        G = TsADMG(list(range(N)), directed, bidirected)
        var = VARReachability(G)
        Lb = _max_lag(directed, bidirected)
        for _ in range(6):
            i, j = rng.randrange(N), rng.randrange(N)
            tau_i = rng.randint(0, 2 * Lb + 1)
            truth, _ = _common_ancestor_truth(directed, bidirected, N, Lb,
                                              i, tau_i, j)
            got = have_common_ancestor(G, (i, tau_i), (j, 0), _var=var)
            assert got == truth, (directed, bidirected, i, tau_i, j)
            answers.append(truth)
    assert any(answers) and not all(answers)


def _oracle_marginal(directed, bidirected, N, observed, p, depth):
    """Latent projection of the unrolled graph onto the window vertices of
    the observed variables: u -> v iff a directed path u ~> v has no inner
    window vertex; u <-> v iff u and v have a common ancestor outside the
    window that reaches each of them along such a path."""
    par = _unrolled_parents(directed, bidirected, N, depth)
    window = {(v, -s) for v in observed for s in range(p + 1)}
    edges, latent_ancestors = set(), {}
    for v in window:
        seen, queue = set(), deque(par.get(v, ()))
        while queue:
            w = queue.popleft()
            if w in seen:
                continue
            seen.add(w)
            if w in window:
                edges.add(((w[0], -w[1]), (v[0], -v[1])))
            else:
                queue.extend(par.get(w, ()))
        latent_ancestors[v] = {w for w in seen if w not in window}
    W = sorted(window)
    bi = {frozenset({(a[0], -a[1]), (b[0], -b[1])})
          for n, a in enumerate(W) for b in W[n + 1:]
          if latent_ancestors[a] & latent_ancestors[b]}
    return edges, bi


@pytest.mark.parametrize("seed", [51, 52])
def test_window_marginal_matches_latent_projection(seed):
    """ts_admg (canonical DAG, simple marginal, finite latent projection)
    == latent projection of the unrolled graph, for ADMG inputs with
    unobserved component series."""
    rng = random.Random(seed)
    n_bi = n_dir = 0
    for _ in range(20):
        N, directed = _mixed_graph(rng)
        N = max(N, 3)
        L = _max_lag(directed)
        bidirected = _random_bidirected(rng, N, L, rng.randint(0, 2),
                                        directed)
        observed = sorted(rng.sample(range(N), rng.randint(2, N)))
        p = rng.randint(1, 3)
        marg = ts_admg(TsADMG(list(range(N)), directed, bidirected),
                       observed, p)
        Lb = _max_lag(directed, bidirected)
        oracle_dir, _ = _oracle_marginal(directed, bidirected, N, observed,
                                         p, p + 1)
        oracle_bi = _converged(
            lambda d: frozenset(_oracle_marginal(
                directed, bidirected, N, observed, p, d)[1]),
            p + 8 * N * Lb + 20, factor=4)
        assert set(marg.directed) == oracle_dir, (directed, observed, p)
        assert set(marg.bidirected) == set(oracle_bi), \
            (directed, bidirected, observed, p)
        n_bi += len(oracle_bi)
        n_dir += len(oracle_dir)
    assert n_bi > 0 and n_dir > 0


@pytest.mark.parametrize("seed", [61, 62])
def test_stationary_mag_ancestrality(seed):
    """check_stationary_mag reports an ancestrality violation for a
    bidirected template X_i(t - tau) <-> X_j(t) iff one endpoint is an
    ancestor of the other in the unrolled directed part (exact: only times
    in [t - tau, t] are involved)."""
    rng = random.Random(seed)
    outcomes = []
    contemporaneous_cases = set()
    for _ in range(80):
        N, L = rng.randint(2, 5), rng.randint(1, 4)
        directed = _random_templates(rng, N, L, 1.5, auto=rng.random() < 0.5,
                                     contemp=0.5)
        bidirected = set()
        for b in _random_bidirected(rng, N, L, rng.randint(1, 3), directed):
            (i, tau), j = b
            if rng.random() < 0.5:
                tau = 0                   # favour contemporaneous templates
            if tau == 0 and rng.random() < 0.5:
                i, j = j, i               # both orientations of lag-0 pairs
            if (((i, tau), j) not in directed and ((j, 0), i) not in directed
                    and ((j, 0), i) not in bidirected and i != j):
                bidirected.add(((i, tau), j))
        if not bidirected:
            continue
        expected = set()
        for (i, tau), j in bidirected:
            par = _unrolled_parents(directed, set(), N, tau)
            forward = (i, -tau) in _ancestors(par, (j, 0))
            backward = (j, 0) in _ancestors(par, (i, -tau))
            if forward or backward:
                expected.add(((i, tau), j))
            if tau == 0:
                contemporaneous_cases.add((forward, backward))
        violations = check_stationary_mag(
            TsADMG(list(range(N)), directed, bidirected),
            raise_on_violation=False)
        flagged = {b for b in bidirected
                   if any("X^%r_{t-%d} <-> X^%r_t" % (b[0][0], b[0][1], b[1])
                          in msg or (b[0][1] == 0 and
                                     "X^%r_t <-> X^%r_t" % (b[0][0], b[1])
                                     in msg)
                          for msg in violations)}
        assert flagged == expected, (directed, bidirected, violations)
        assert all("ancestrality" in msg for msg in violations), violations
        outcomes.append(bool(expected))
    assert any(outcomes) and not all(outcomes)
    # both directions of a contemporaneous violation occurred
    assert {(True, False), (False, True)} <= contemporaneous_cases


def test_persistent_latent_needs_hidden_series():
    """Bidirected templates have no memory. A hidden persistent series L,
    L(t-1) -> L(t), L(t) -> X(t), L(t) -> Y(t), confounds every pair of
    window vertices; the stationary ADMG with only X(t) <-> Y(t) does not.
    The documented recipe (L as a variable of a stationary DAG, its window
    cells hidden) makes CausalEffects find no valid adjustment set for
    X(t-1) -> Y(t), whereas the memoryless ADMG reading admits one."""
    pytest.importorskip("sklearn")
    from itertools import combinations as _comb
    from tigramite.causal_effects import CausalEffects

    X, Y, L = 0, 1, 2
    D = TsADMG([X, Y, L], {((L, 1), L), ((L, 0), X), ((L, 0), Y)}, set())
    for p in range(1, 5):
        window = [(v, s) for v in (X, Y) for s in range(p + 1)]
        assert set(ts_admg(D, [X, Y], p).bidirected) == \
            {frozenset(e) for e in _comb(window, 2)}
    A = TsADMG([X, Y], set(), {((X, 0), Y)})
    assert [have_common_ancestor(A, (X, k), (Y, 0)) for k in range(6)] == \
        [True] + [False] * 5

    tau_max = 3
    g = np.full((3, 3, 2), "", dtype="<U3")
    g[L, L, 1] = "-->"
    g[L, X, 0], g[X, L, 0] = "-->", "<--"
    g[L, Y, 0], g[Y, L, 0] = "-->", "<--"
    g[X, Y, 1] = "-->"
    ce = CausalEffects(g, graph_type="stationary_dag", X=[(X, -1)],
                       Y=[(Y, 0)], tau_max=tau_max,
                       hidden_variables=[(L, -k) for k in range(tau_max + 1)])
    assert ce.get_optimal_set() is False
    h = np.full((2, 2, 2), "", dtype="<U3")
    h[X, Y, 0] = h[Y, X, 0] = "<->"
    h[X, Y, 1] = "-->"
    ca = CausalEffects(h, graph_type="stationary_admg", X=[(X, -1)],
                       Y=[(Y, 0)], tau_max=tau_max)
    assert ca.get_optimal_set() is not False


def _random_links_contemp(rng, N):
    """Random links with lagged and acyclic contemporaneous edges."""
    order = list(range(N))
    rng.shuffle(order)
    links = {j: [((j, -1), 0.5, "l")] if rng.random() < 0.7 else []
             for j in range(N)}
    for j in range(N):
        for i in range(N):
            if i == j:
                continue
            if rng.random() < 0.35:
                links[j].append(((i, -rng.randint(1, 3)), 0.4, "l"))
            if order.index(i) < order.index(j) and rng.random() < 0.3:
                links[j].append(((i, 0), 0.4, "l"))
    return links


@pytest.mark.parametrize("seed", [11, 12])
def test_oracle_set_queries_hidden_contemp(seed):
    """OracleCI.run_test == independent Bayes-ball d-separation for
    set-valued X, Y and Z (as produced by vector_vars), with hidden
    variables and contemporaneous links."""
    rng = random.Random(seed)
    checked = separated = 0
    for _ in range(12):
        N = rng.randint(3, 5)
        links = _random_links_contemp(rng, N)
        nobs = rng.randint(2, N)
        obs = sorted(rng.sample(range(N), nobs))
        o = OracleCI(links=links, observed_vars=obs, verbosity=0)
        p = o.max_condition_lag
        near = [(v, -t) for v in range(nobs) for t in range(p // 2 + 1)]
        full = [(v, -t) for v in range(nobs) for t in range(p + 1)]
        for _ in range(25):
            Y = [(rng.randrange(nobs), 0)]
            if rng.random() < 0.5:
                Y.append(rng.choice([n for n in near if n not in Y]))
            X = rng.sample([n for n in near if n not in Y], rng.randint(1, 2))
            pool = [w for w in full if w not in X + Y]
            Z = rng.sample(pool, min(len(pool), rng.randint(0, 3)))
            _, pval = o.run_test(X, Y, Z)
            scm = lambda L: [(obs[v], lag) for (v, lag) in L]
            truth = dag_dsep_converged(links, scm(X), scm(Y), scm(Z))
            if truth is None:
                continue
            assert (pval == 1.) == truth, (links, obs, X, Y, Z)
            checked += 1
            separated += truth
    assert 0 < separated < checked
