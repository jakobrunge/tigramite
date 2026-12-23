"""The MAG construction of the projection module (reachability search)
against its former implementation, which enumerated the collider paths.

The former implementation is the one that was compared with the verified
Lean executable (see the module docstring of
tigramite.time_series_graph_projection). It is kept here as the reference:
equal output of the two carries that comparison over to the search.
"""
import numpy as np
import pytest

from tigramite.time_series_graph_projection import tsg_mag_from_tsg_admg_array


def _reference_mag(arr):
    """Former tsg_mag_from_tsg_admg_array: depth-first enumeration of the
    simple collider paths. Its run time grows factorially with the size of a
    bidirected clique, so it is only called on small graphs here."""
    N = arr.shape[0]
    P1 = arr.shape[2]
    verts = [(i, ta) for i in range(N) for ta in range(P1)]

    marks = {}
    adj = {u: set() for u in verts}
    directed_pairs = set()
    for i in range(N):
        for j in range(N):
            for ta in range(P1):
                for tb in range(P1):
                    e = arr[i, j, ta, tb]
                    if e in ("-->", "<->", "+->"):
                        u, v = (i, ta), (j, tb)
                        if u == v:
                            continue
                        opts = set()
                        if e in ("-->", "+->"):
                            opts.add(("t", "h"))
                            directed_pairs.add((u, v))
                        if e in ("<->", "+->"):
                            opts.add(("h", "h"))
                        marks.setdefault((u, v), set()).update(opts)
                        marks.setdefault((v, u), set()).update(
                            {(b, a) for (a, b) in opts})
                        adj[u].add(v)
                        adj[v].add(u)

    an = {u: {u} for u in verts}
    changed = True
    while changed:
        changed = False
        for (u, v) in directed_pairs:
            before = len(an[v])
            an[v] |= an[u]
            if len(an[v]) != before:
                changed = True

    def _inducing_path(u, v):
        if v in adj[u]:
            return True
        anc_uv = an[u] | an[v]
        stack = [(u, frozenset((u,)))]
        while stack:
            w, seen = stack.pop()
            for x in adj[w]:
                if x in seen:
                    continue
                opts = marks[(w, x)]
                if x == v:
                    if any(w == u or mw == "h" for (mw, mx) in opts):
                        return True
                    continue
                ok = any((w == u or mw == "h") and mx == "h"
                         for (mw, mx) in opts)
                if not ok:
                    continue
                if x not in anc_uv:
                    continue
                stack.append((x, seen | {x}))
        return False

    out = np.zeros_like(arr)
    out[:] = ""
    for a in range(len(verts)):
        for b in range(a + 1, len(verts)):
            u, v = verts[a], verts[b]
            if not _inducing_path(u, v):
                continue
            if u in an[v]:
                eu, ev = "-->", "<--"
            elif v in an[u]:
                eu, ev = "<--", "-->"
            else:
                eu, ev = "<->", "<->"
            (i, ta), (j, tb) = u, v
            out[i, j, ta, tb] = eu
            out[j, i, tb, ta] = ev
    return out


def _put(arr, u, v, kind):
    """kind 'd': u --> v, 'b': u <-> v, 'db': both edges."""
    (i, ta), (j, tb) = u, v
    forward, backward = {'d': ('-->', '<--'), 'b': ('<->', '<->'),
                         'db': ('+->', '<-+')}[kind]
    arr[i, j, ta, tb] = forward
    arr[j, i, tb, ta] = backward


def _random_ts_admg(rng, time_respecting):
    """Random array [N, N, P1, P1]. With time_respecting, directed edges go
    forward in time or along a random order of the variables (acyclic);
    otherwise any pair can get any edge."""
    N = int(rng.integers(1, 5))
    P1 = int(rng.integers(1, 4))
    while N * P1 > 9:
        P1 -= 1
    p_dir, p_bi = rng.uniform(0.05, 0.5), rng.uniform(0., 0.5)
    arr = np.zeros((N, N, P1, P1), dtype='<U3')
    position = rng.permutation(N)
    verts = [(i, ta) for i in range(N) for ta in range(P1)]
    for a in range(len(verts)):
        for b in range(a + 1, len(verts)):
            u, v = verts[a], verts[b]
            if time_respecting:
                # larger lag index = earlier in time
                if (u[1] < v[1]) or (u[1] == v[1]
                                     and position[u[0]] > position[v[0]]):
                    u, v = v, u
            elif rng.random() < 0.5:
                u, v = v, u
            r = rng.random()
            if r < p_dir:
                _put(arr, u, v, 'd')
            elif r < p_dir + p_bi:
                _put(arr, u, v, 'b')
            elif r < p_dir + p_bi + 0.07:
                _put(arr, u, v, 'db')
    return arr


def _random_clique(rng):
    """Bidirected clique with parents, children and spouses outside."""
    K = int(rng.integers(2, 7))
    N = K + int(rng.integers(1, 4))
    arr = np.zeros((N, N, 1, 1), dtype='<U3')
    for a in range(K):
        for b in range(a + 1, K):
            if rng.random() < 0.9:
                _put(arr, (a, 0), (b, 0), 'b')
    for e in range(K, N):
        for a in range(K):
            r = rng.random()
            if r < 0.3:
                _put(arr, (a, 0), (e, 0), 'd')
            elif r < 0.45:
                _put(arr, (e, 0), (a, 0), 'd')
            elif r < 0.6:
                _put(arr, (a, 0), (e, 0), 'b')
    return arr


@pytest.mark.parametrize("seed", range(4))
def test_equal_to_path_enumeration(seed):
    rng = np.random.default_rng(seed)
    n_nonempty = 0
    for k in range(120):
        if k % 3 == 0:
            arr = _random_ts_admg(rng, time_respecting=True)
        elif k % 3 == 1:
            arr = _random_ts_admg(rng, time_respecting=False)
        else:
            arr = _random_clique(rng)
        mag = tsg_mag_from_tsg_admg_array(arr.copy())
        np.testing.assert_array_equal(mag, _reference_mag(arr.copy()))
        n_nonempty += int((mag != '').any())
    assert n_nonempty > 90


def _clique_with_parents_of_v(K):
    """u = 0 and v = 1 are not adjacent. u <-> c_1, the vertices c_1 .. c_K
    form a bidirected clique and are parents of v."""
    N = K + 2
    arr = np.zeros((N, N, 1, 1), dtype='<U3')
    _put(arr, (0, 0), (2, 0), 'b')
    for a in range(2, N):
        _put(arr, (a, 0), (1, 0), 'd')
        for b in range(a + 1, N):
            _put(arr, (a, 0), (b, 0), 'b')
    return arr


def test_bidirected_clique_small_equal_to_enumeration():
    arr = _clique_with_parents_of_v(6)
    np.testing.assert_array_equal(tsg_mag_from_tsg_admg_array(arr.copy()),
                                  _reference_mag(arr.copy()))


def test_bidirected_clique_large():
    """The enumeration visited every simple path through the clique before
    it could say that there is no inducing path between u and v, so its run
    time grew steeply with each additional vertex. The search expands every
    vertex once."""
    K = 14
    arr = _clique_with_parents_of_v(K)
    mag = tsg_mag_from_tsg_admg_array(arr.copy())
    # every path from u into v ends with a tail at the last clique vertex
    assert mag[0, 1, 0, 0] == '' and mag[1, 0, 0, 0] == ''
    # the clique vertices are parents of v and spouses of each other
    assert all(mag[c, 1, 0, 0] == '-->' for c in range(2, K + 2))
    assert mag[2, 3, 0, 0] == '<->'
    # u is adjacent to c_1 only: on u <-> c_1 <-> c the collider c_1 is an
    # ancestor of v, but not of u or c
    assert mag[0, 2, 0, 0] == '<->'
    assert all(mag[0, c, 0, 0] == '' for c in range(3, K + 2))

    # with an additional bidirected edge c_K <-> v the path
    # u <-> c_1 <-> c_K <-> v is inducing: u <-> v
    arr = _clique_with_parents_of_v(K)
    _put(arr, (K + 1, 0), (1, 0), 'db')
    mag = tsg_mag_from_tsg_admg_array(arr.copy())
    assert mag[0, 1, 0, 0] == '<->' and mag[1, 0, 0, 0] == '<->'


def test_stationary_mag_through_graphs():
    """The array that Graphs hands to the construction for a stationary MAG
    with contemporaneous and lagged confounding."""
    from tigramite.graphs import Graphs
    N, tau_max = 3, 3
    graph = np.zeros((N, N, 2), dtype='<U3')
    for i in range(N):
        graph[i, i, 1] = '-->'
    for i in range(N - 1):
        graph[i, i + 1, 0] = '<->'
        graph[i + 1, i, 0] = '<->'
        graph[i, i + 1, 1] = '<->'
    admg = Graphs(graph, graph_type='stationary_admg', tau_max=tau_max).graph
    mag = Graphs(graph, graph_type='stationary_mag', tau_max=tau_max).graph
    np.testing.assert_array_equal(mag, _reference_mag(admg))
    np.testing.assert_array_equal(mag, tsg_mag_from_tsg_admg_array(admg))
