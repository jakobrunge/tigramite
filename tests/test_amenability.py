import numpy as np
import pytest
from tigramite.graphs import Graphs


def make_empty_tsg_graph(N=3, tau_max=1):
    """Create an empty time-series DMG of shape (N, N, tau_max+1, tau_max+1)."""
    g = np.zeros((N, N, tau_max + 1, tau_max + 1), dtype="<U3")
    g[:] = ""
    return g

def test_no_path():
    """If there is no path between the end nodes it is always amenable."""
    N = 3
    graph = make_empty_tsg_graph(N, tau_max=1)

    G = Graphs(graph, graph_type="tsg_mag")
    assert G.is_amenable([(0, 0)], [(1, -1)]) is True


def test_dag_is_always_amenable():
    """DAGs, tsg_dags, and stationary_dags should always be amenable."""
    N = 3
    graph = np.zeros((N, N), dtype="<U3")
    graph[:] = ""

    graph[0, 1] = "-->"
    graph[1, 0] = "<--"

    G = Graphs(graph, graph_type="dag")
    assert G.is_amenable([(0, 0)], [(1, 0)]) is True


def test_visible_first_edge():
    """A simple MAG where the first edge is visible should be amenable."""
    N = 3
    graph = make_empty_tsg_graph(N, tau_max=1)

    # Make X -> Y a visible edge
    graph[0, 1, 0, 0] = "-->"
    graph[1, 0, 0, 0] = "<--"

    #edge Z -> X making the other edge visible
    graph[2, 0, 0, 0] = "-->"
    graph[0, 2, 0, 0] = "<--"

    G = Graphs(graph, graph_type="tsg_mag", tau_max=1)
    assert G.is_amenable([(0, 0)], [(1, 0)]) is True


def test_invisible_first_edge():
    """
    Construct an MAG where X -> Y is NOT visible:

    X -> Y
    X <-> Z  (spouse)
    Z -> Y   (parent of Y)

    According to the definition, the first edge X->Y is invisible.
    """
    N = 3
    graph = make_empty_tsg_graph(N, tau_max=0)

    # X0 -> X1
    graph[0, 1, 0, 0] = "-->"
    graph[1, 0, 0, 0] = "<--"

    # Spouse: X0 <-> X2
    graph[0, 2, 0, 0] = "<->"
    graph[2, 0, 0, 0] = "<->"

    # Z -> Y (0<-2)
    graph[2, 1, 0, 0] = "-->"
    graph[1, 2, 0, 0] = "<--"

    G = Graphs(graph, graph_type="tsg_mag", tau_max=0)

    assert G.is_amenable([(0, 0)], [(1, 0)]) is False


def test_multiple_paths_first_edges_checked():
    """
    Test a structure with multiple proper possibly-directed paths.
    All first edges must be visible.
    """
    N = 4
    graph = make_empty_tsg_graph(N, tau_max=1)

    # Path 1: 0 -> 1 -> 3
    graph[0, 1, 0, 0] = "-->"
    graph[1, 0, 0, 0] = "<--"

    graph[1, 3, 0, 0] = "-->"
    graph[3, 1, 0, 0] = "<--"

    # Path 2: 0 -> 2 -> 3
    graph[0, 2, 0, 0] = "-->"
    graph[2, 0, 0, 0] = "<--"

    graph[2, 3, 0, 0] = "-->"
    graph[3, 2, 0, 0] = "<--"

    #edge into 0 not adjacent to 3 making to first edges visible
    graph[0, 0, 1, 0] = "<->"
    graph[0, 0, 0, 1] = "<->"

    G = Graphs(graph, graph_type="tsg_mag", tau_max=1)

    assert G.is_amenable([(0, 0)], [(3, 0)]) is True
    
# ---------------------------------------------------------------------------
# Reference implementation, written directly from the definitions and
# independent of tigramite.graphs:
#
#   Zhang (2008), Def. 3.1: a directed edge X -> Y in a MAG is *visible* iff
#   there is a vertex V not adjacent to Y such that either V *-> X, or there
#   is a collider path between V and X that is into X and on which every
#   non-endpoint vertex is a parent of Y.
#
#   Amenability (Perkovic et al., 2018): every proper possibly directed path
#   from X to Y starts with a visible edge. Without circle marks a possibly
#   directed path is a directed path; *proper* means that only its first
#   vertex is in X.
#
# Graphs are dicts {"-->": [(u, v), ...], "<->": [(u, v), ...]} over integer
# vertices; (u, v) in "-->" means u -> v.
# ---------------------------------------------------------------------------

def _neighbourhoods(g):
    pa, ch, sp, adj = {}, {}, {}, {}
    for u, v in g["-->"]:
        ch.setdefault(u, set()).add(v)
        pa.setdefault(v, set()).add(u)
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    for u, v in g["<->"]:
        sp.setdefault(u, set()).add(v)
        sp.setdefault(v, set()).add(u)
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    return pa, ch, sp, adj


def reference_is_visible(g, x, y):
    """Visibility of the directed edge x -> y (Zhang 2008, Def. 3.1)."""
    pa, ch, sp, adj = _neighbourhoods(g)
    if y not in ch.get(x, ()):
        return False
    adj_y = adj.get(y, set())
    pa_y = pa.get(y, set())

    def into(w):
        # vertices u with an edge u *-> w (arrowhead at w)
        return pa.get(w, set()) | sp.get(w, set())

    # V *-> X with V not adjacent to Y
    for v in into(x):
        if v != y and v not in adj_y:
            return True
    # Collider path V *-> W_k <-> ... <-> W_1 <-> X with every W a parent of Y.
    frontier = [w for w in sp.get(x, set()) if w in pa_y]
    seen = set(frontier) | {x}
    while frontier:
        w = frontier.pop()
        for u in into(w):
            if u in seen or u == y:
                continue
            if u not in adj_y:
                return True                      # u is the endpoint V
            if u in pa_y and w in sp.get(u, set()):
                seen.add(u)                      # u <-> w: u is a collider
                frontier.append(u)
    return False


def reference_has_proper_directed_path(g, X, Y):
    """Whether some proper directed path leads from X to Y."""
    return bool(_first_edges_of_proper_paths(g, X, Y))


def _first_edges_of_proper_paths(g, X, Y):
    pa, ch, sp, adj = _neighbourhoods(g)
    X, Y = set(X), set(Y)
    # Y and the ancestors of Y along directed paths that avoid X
    an_y = set(Y)
    stack = list(Y)
    while stack:
        n = stack.pop()
        for p in pa.get(n, ()):
            if p not in an_y and p not in X:
                an_y.add(p)
                stack.append(p)
    return [(x, c) for x in X for c in ch.get(x, ())
            if c not in X and c in an_y]


def reference_is_amenable(g, X, Y):
    """Amenability of (X, Y) (Perkovic et al. 2018), MAG without circles."""
    return all(reference_is_visible(g, x, c)
               for x, c in _first_edges_of_proper_paths(g, X, Y))


# Hand-checked visibility of X -> Y with X = 1, Y = 2 (V = 0, W = 3).
VISIBILITY_CASES = [
    ("V->X->Y", {"-->": [(0, 1), (1, 2)], "<->": []}, True),
    ("X->Y", {"-->": [(1, 2)], "<->": []}, False),
    ("V<->X->Y", {"-->": [(1, 2)], "<->": [(0, 1)]}, True),
    ("V->X->Y, V->Y", {"-->": [(0, 1), (1, 2), (0, 2)], "<->": []}, False),
    ("V<->W<->X->Y, W->Y",
     {"-->": [(1, 2), (3, 2)], "<->": [(0, 3), (3, 1)]}, True),
    ("V<->W<->X->Y, W<->Y",
     {"-->": [(1, 2)], "<->": [(0, 3), (3, 1), (3, 2)]}, False),
    ("V->W<->X->Y, W->Y",
     {"-->": [(1, 2), (3, 2), (0, 3)], "<->": [(3, 1)]}, True),
    ("V->W->X->Y, W->Y",
     {"-->": [(1, 2), (3, 2), (0, 3), (3, 1)], "<->": []}, False),
]


def _contemporaneous_tsg_mag(g, N=4):
    """tsg_mag array (tau_max=0) for a graph dict over vertices 0..N-1."""
    graph = make_empty_tsg_graph(N, tau_max=0)
    for u, v in g["-->"]:
        graph[u, v, 0, 0] = "-->"
        graph[v, u, 0, 0] = "<--"
    for u, v in g["<->"]:
        graph[u, v, 0, 0] = "<->"
        graph[v, u, 0, 0] = "<->"
    return graph


@pytest.mark.parametrize("name,g,visible", VISIBILITY_CASES,
                         ids=[c[0] for c in VISIBILITY_CASES])
def test_reference_visibility(name, g, visible):
    """The reference itself is checked on textbook cases."""
    assert reference_is_visible(g, 1, 2) is visible


@pytest.mark.parametrize("name,g,visible", VISIBILITY_CASES,
                         ids=[c[0] for c in VISIBILITY_CASES])
def test_is_amenable_textbook_cases(name, g, visible):
    """X -> Y starts the only proper directed path from X to Y, so (X, Y) is
    amenable iff X -> Y is visible."""
    G = Graphs(_contemporaneous_tsg_mag(g), graph_type="tsg_mag", tau_max=0)
    assert G.is_amenable([(1, 0)], [(2, 0)]) is visible


def generate_random_ancestral_graph(N, tau_max, edge_prob, bidirected_prob,
                                    seed):
    """Random ancestral time-series graph without circle marks.

    Vertex n = i + lag * N stands for (i, -lag). Directed edges go from a
    larger to a smaller index, i.e. forward in time or contemporaneously, so
    the directed part is acyclic. A bidirected edge is added only between
    non-adjacent vertices neither of which is an ancestor of the other, so
    the graph is ancestral (no almost-cycles) by construction.

    Returns the tigramite tsg_mag array and the reference dict.
    """
    rng = np.random.default_rng(seed)
    M = N * (tau_max + 1)
    graph = make_empty_tsg_graph(N, tau_max)
    g = {"-->": [], "<->": []}

    def put(a, b, mark_ab, mark_ba):
        i, lagi = a % N, a // N
        j, lagj = b % N, b // N
        graph[i, j, lagi, lagj] = mark_ab
        graph[j, i, lagj, lagi] = mark_ba

    for a in range(M):
        for b in range(a):
            if rng.random() < edge_prob:
                put(a, b, "-->", "<--")
                g["-->"].append((a, b))

    pa, _, _, adj = _neighbourhoods(g)
    ancestors = {}
    for v in range(M):                       # parents have larger indices
        anc, stack = set(), [v]
        while stack:
            for p in pa.get(stack.pop(), ()):
                if p not in anc:
                    anc.add(p)
                    stack.append(p)
        ancestors[v] = anc

    for a in range(M):
        for b in range(a):
            if (b not in adj.get(a, set()) and a not in ancestors[b]
                    and rng.random() < bidirected_prob):
                put(a, b, "<->", "<->")
                g["<->"].append((a, b))
    return graph, g


@pytest.mark.parametrize(
    "N,tau_max,edge_prob,bidirected_prob,realisations,node_set_size,seed", [
        (4, 2, 0.3, 0.3, 200, 1, 42),
        (5, 2, 0.25, 0.3, 200, 2, 7),
    ])
def test_is_amenable_randomized(N, tau_max, edge_prob, bidirected_prob,
                                realisations, node_set_size, seed):
    """Graphs.is_amenable agrees with the definition-based reference.

    Y is drawn downstream of X, so that proper directed paths from X to Y
    occur. The test checks at the end that both amenable and non-amenable
    queries with such paths were drawn, so it cannot pass vacuously.
    """
    rng = np.random.default_rng(seed)
    M = N * (tau_max + 1)
    to_node = lambda n: (int(n) % N, -(int(n) // N))
    n_amenable_with_path = n_not_amenable = 0
    for r in range(realisations):
        graph, g = generate_random_ancestral_graph(
            N, tau_max, edge_prob, bidirected_prob, seed=seed * 100_003 + r)
        G = Graphs(graph, graph_type="tsg_mag", tau_max=tau_max, verbosity=0)

        # X among the vertices with index >= node_set_size, Y downstream
        # (smaller index) of the latest-index vertex of X, disjoint from X.
        X = [int(v) for v in rng.choice(np.arange(node_set_size, M),
                                        size=node_set_size, replace=False)]
        candidates = [v for v in range(max(X)) if v not in X]
        Y = [int(v) for v in rng.choice(candidates, size=min(
            node_set_size, len(candidates)), replace=False)]

        ref = reference_is_amenable(g, X, Y)
        got = G.is_amenable([to_node(v) for v in X], [to_node(v) for v in Y])
        assert got == ref, (g, X, Y)
        if not ref:
            n_not_amenable += 1
        elif reference_has_proper_directed_path(g, X, Y):
            n_amenable_with_path += 1

    assert n_not_amenable > 0
    assert n_amenable_with_path > 0
