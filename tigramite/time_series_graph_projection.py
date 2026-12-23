"""Projection of infinite stationary time-series graphs to finite marginals.

Tigramite module implementing the marginal ts-ADMG projection of

    A. Gerhardus, J. Wahl, S. Faltenbacher, U. Ninad, J. Runge,
    "Projecting infinite time series graphs to finite marginal graphs
    using number theory", arXiv:2310.05526 (2023),

i.e. Algorithms 1 and 2 (canonical ts-DAG, simple marginal ts-ADMG, finite
latent projection) of that reference. The only non-trivial sub-problem, the
common-ancestor query in the infinite stationary ts-DAG (Problem 2 of the
reference), is answered here by an exact boolean VAR-reachability engine
(``VARReachability``) rather than by the cone/Diophantine method of the
reference: the boolean path matrices of a stationary ts-DAG form an
eventually periodic sequence, so a cycle-detected finite scan decides
common ancestorship exactly. This provides a provably correct, finite-time
answer replacing the previously used finite-window heuristic, which searched
for common ancestors only up to a fixed depth and could miss confounders far
in the past (Examples B.1/B.2 of the reference; the tutorial
tutorials/causal_effect_estimation/stationary_graph_projection.ipynb shows
an example with a confounder 42 steps back).

Formal verification
-------------------
The VAR-reachability algorithm is formally verified in the proof assistant
Lean 4 with Mathlib: an executable Lean version of it is proved to return
the eventual period (t0, P) of the Psi matrices and to answer every
common-ancestor query correctly, also for ts-ADMGs via their canonical
ts-DAG. Further verified are the finite marginal ts-ADMG on a window
(Algorithms 1 and 2 of the reference), which equals the latent projection
of the infinite graph onto the observed window vertices, and the MAG
computed from it, which is ancestral, maximal and has the same
m-separations. The proofs use no added axioms.

This Python implementation is not itself proved correct. It was compared
with the verified Lean executable by differential testing: on random
stationary ts-DAGs and ts-ADMGs (including graphs without autodependency
and graphs with long periods) both agree on every t0, P and answer of the
common-ancestor queries, and on further graphs on all entries of the
marginal ts-ADMG and MAG arrays (``project_to_tsg_admg_array``,
``tsg_mag_from_tsg_admg_array``, ``faithful_tsg_admg_from_stationary_graph``,
``stationary_admg_projection_from_links``, ``ts_mag_projection``).

``tsg_mag_from_tsg_admg_array`` was compared in its first version, which
enumerated the collider paths. It now finds them by a reachability search
(see its docstring). The two versions return the same array for each of
a large set of further ts-ADMG arrays, and the first version is kept as
the reference in tests/test_mag_construction_reachability.py.

Public API
----------
have_common_ancestor_in_stationary_dag(links, i, tau_i, j) -> bool
    Whether (i, t-tau_i) and (j, t) have a common ancestor in the infinite
    stationary ts-DAG given by a Tigramite ``links`` dict (directed only).

stationary_admg_projection_from_links(links, observed_vars, p) -> dict
    Finite marginal ts-ADMG on the window [t-p, t], as a dict with keys
    'directed' and 'bidirected'.

project_to_tsg_admg_array(...)
    Finite marginal ts-ADMG on a window as a Tigramite 4-D graph array
    (used by ``Graphs``, ``CausalEffects`` and ``OracleCI``).

check_stationary_mag(...), tsg_mag_from_tsg_admg_array(...)
    Ancestrality check of a stationary ts-MAG on the infinite graph, and the
    MAG of a finite marginal ts-ADMG array.

The low-level engine (TsADMG, ts_admg, have_common_ancestor, ...) and the
converters with a leading underscore are internal; they are used by
``graphs.py`` and the oracle and are exposed for testing.
"""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

Vertex = Tuple[object, int]          # (variable, absolute_or_relative_time)


# --------------------------------------------------------------------------- #
#  Infinite ts-ADMG / ts-DAG container                                        #
# --------------------------------------------------------------------------- #
@dataclass
class TsADMG:
    """Infinite stationary ts-ADMG given by its edges into time step t.

    directed_edges  : iterable of ((i, lag), j)  ==>  (i, t-lag) -> (j, t)
    bidirected_edges: iterable of ((i, lag), j)  ==>  (i, t-lag) <-> (j, t)
    """
    variables: List[object]
    directed_edges: Set[Tuple[Tuple[object, int], object]] = field(default_factory=set)
    bidirected_edges: Set[Tuple[Tuple[object, int], object]] = field(default_factory=set)

    def __post_init__(self):
        self.variables = list(self.variables)
        self.directed_edges = set(self.directed_edges)
        self.bidirected_edges = set(self.bidirected_edges)
        for (i, lag), j in self.directed_edges:
            if lag < 0:
                raise ValueError("directed edge lag must be >= 0")
            if lag == 0 and i == j:
                raise ValueError("self-edges are not allowed")
        for (i, lag), j in self.bidirected_edges:
            if lag < 0:
                raise ValueError("bidirected edge lag must be >= 0")

    @property
    def is_ts_dag(self) -> bool:
        return len(self.bidirected_edges) == 0

    @property
    def max_lag(self) -> int:
        lags = [lag for (_, lag), _ in self.directed_edges]
        lags += [lag for (_, lag), _ in self.bidirected_edges]
        return max(lags) if lags else 0


@dataclass
class MarginalTsADMG:
    """Finite marginal ts-ADMG on O = I_O x {t-tau | 0<=tau<=p}.

    Vertices are (var, tau) with tau the lag back from t (0..p).
    directed   : set of ((i, tau_i), (j, tau_j))      i.e. (i,t-tau_i) -> (j,t-tau_j)
    bidirected : set of frozenset({(i, tau_i), (j, tau_j)})
    """
    observed_vars: List[object]
    p: int
    directed: Set[Tuple[Vertex, Vertex]] = field(default_factory=set)
    bidirected: Set[FrozenSet[Vertex]] = field(default_factory=set)

    def add_directed(self, u: Vertex, v: Vertex):
        self.directed.add((u, v))

    def add_bidirected(self, u: Vertex, v: Vertex):
        self.bidirected.add(frozenset((u, v)))

    def __repr__(self):
        ds = sorted(f"{u}->{v}" for u, v in self.directed)
        bs = sorted("<->".join(map(str, sorted(e, key=str))) for e in self.bidirected)
        return ("MarginalTsADMG(p=%d\n  directed=[%s]\n  bidirected=[%s])"
                % (self.p, ", ".join(ds), ", ".join(bs)))


# --------------------------------------------------------------------------- #
#  HAVE-COMMON-ANCESTOR (Problem 2 of the reference)                          #
#  VAR-reachability engine (boolean Psi matrices).                            #
#                                                                             #
#  Treat the stationary ts-DAG as a structural VAR with BINARY coefficient    #
#  matrices phi(s)[j,i] = 1 iff X_i(t-s) -> X_j(t). The boolean path matrices  #
#  psi satisfy the same recurrence as tigramite.models.LinearMediation, with  #
#  boolean AND/OR:                                                            #
#      psi[0]   = reflexive-transitive closure of phi[0]                       #
#      psi[tau] = OR_{s=1..min(tau,L)} psi[0] . phi[s] . psi[tau-s]            #
#  Then psi[tau][a,k]=1 iff there is a directed path X_k(t-tau) ~> X_a(t).     #
#                                                                             #
#  (i,tau_i) and (j,0) share a common ancestor iff exists variable k and      #
#  absolute depth m >= tau_i with psi[m-tau_i][i,k] AND psi[m][j,k].           #
#                                                                             #
#  The psi-sequence is eventually periodic (finite window state), so a finite  #
#  cycle-detected scan m in [tau_i, tau_i + t0 + P) is complete and exact.     #
# --------------------------------------------------------------------------- #
class VARReachability:
    """Boolean VAR reachability for an infinite stationary ts-DAG or ts-ADMG.

    A ts-ADMG input (bidirected edges present) is first replaced by its
    canonical ts-DAG (Def. 3.4, ``canonical_ts_dag``): every bidirected
    template X^i_{t-tau} <-> X^j_t becomes a latent fork
    L_{t-tau} -> X^i_{t-tau}, L_{t-tau} -> X^j_t. Common-ancestor queries on
    the original variables are then answered in the canonical ts-DAG, which is
    exactly the common-ancestor relation of the ADMG in which a bidirected
    edge counts as a latent common cause (the reduction of Prop. 3.5 of the
    reference).

    What is computed (boolean matrix products; OR over sums), with
    Phi(s)[j, i] = 1 iff X^i_{t-s} -> X^j_t and N variables, maximum lag L:

        Psi(0)   = I OR Phi(0) OR Phi(0)^2 OR ... OR Phi(0)^(N-1)
        Psi(tau) = OR_{s=1..min(tau,L)} Psi(0) Phi(s) Psi(tau-s),   tau >= 1

    so that Psi(tau)[a, k] = 1 iff X^k_{t-tau} is an ancestor of X^a_t. The
    sequence is eventually periodic, Psi(tau + P) = Psi(tau) for tau >= t0;
    (t0, P) are found by hashing the last L matrices until they repeat.
    Common ancestry is then decided by

        X^i_{t-tau_i} and X^j_t share a common ancestor
            <=>  [Psi(m - tau_i) Psi(m)^T][i, j] = 1
                 for some m in [tau_i, tau_i + t0 + P),

    since the (i, j) entry is OR_k Psi(m - tau_i)[i, k] AND Psi(m)[j, k],
    i.e. some X^k_{t-m} is an ancestor of both. Psi is built once; each
    query costs O((t0 + P) N).

    Why the finite scan is exact. (1) Eventual periodicity: for tau > L,
    Psi(tau) is determined by the L previous matrices Psi(tau-1), ...,
    Psi(tau-L) (the recurrence above). There are only finitely many such
    tuples of boolean N x N matrices, so some tuple occurs twice, and from
    then on the sequence repeats (pigeonhole principle). Equivalently,
    Psi(tau) is a block of the tau-th power of the boolean companion matrix
    of the recurrence, and the powers of a boolean matrix A are eventually
    periodic: A^(k+P) = A^k for all k >= t0, with t0 the index (of
    convergence) and P the period of A; see e.g. K. H. Kim, Boolean Matrix
    Theory and Applications, Marcel Dekker (1982), or R. A. Brualdi and
    H. J. Ryser, Combinatorial Matrix Theory, Cambridge University Press
    (1991). (2) Finite query window: X^k_{t-m} is a common ancestor for some
    m >= tau_i (a common ancestor is at least as old as both vertices). For
    m >= tau_i + t0 both m - tau_i and m are >= t0, so the pair
    (Psi(m - tau_i), Psi(m)) repeats with period P in m, and the values of
    m in [tau_i, tau_i + t0 + P) cover all cases.

    The algorithm is formally verified in Lean 4, and this implementation
    agrees with the verified Lean executable on t0, P and all answers in
    differential tests (see the module docstring).
    """

    def __init__(self, ts_dag: TsADMG):
        if not ts_dag.is_ts_dag:
            ts_dag = canonical_ts_dag(ts_dag)
        self.variables = list(ts_dag.variables)
        self.N = len(self.variables)
        self._idx = {v: k for k, v in enumerate(self.variables)}
        N = self.N

        lags = [lag for (_, lag), _ in ts_dag.directed_edges]
        self.L = max(lags) if lags else 1
        L = self.L

        phi = np.zeros((L + 1, N, N), dtype=bool)
        for (i, lag), j in ts_dag.directed_edges:
            phi[lag, self._idx[j], self._idx[i]] = True
        self.phi = phi

        # contemporaneous reflexive-transitive closure
        R = phi[0].copy()
        np.fill_diagonal(R, True)
        for _ in range(N):
            R2 = R | (R @ R)
            if np.array_equal(R2, R):
                break
            R = R2

        psi = [R]
        seen = {}
        tau = 0
        # theoretical cap 2**(N*N*L); in practice t0+P is tiny (cycle-detected)
        while True:
            tau += 1
            acc = np.zeros((N, N), dtype=bool)
            p0 = psi[0]
            for s in range(1, min(tau, L) + 1):
                acc |= p0 @ phi[s] @ psi[tau - s]
            psi.append(acc)
            if tau >= L:
                window = tuple(psi[tau - k].tobytes() for k in range(L))
                if window in seen:
                    self.t0 = seen[window]
                    self.P = tau - self.t0
                    break
                seen[window] = tau
        self.psi = psi

    def _psi_at(self, t: int) -> np.ndarray:
        """psi[t] with periodic continuation for t beyond what was stored."""
        if t < len(self.psi):
            return self.psi[t]
        return self.psi[self.t0 + ((t - self.t0) % self.P)]

    def have_common_ancestor(self, i, tau_i: int, j) -> bool:
        """Whether (i, t-tau_i) and (j, t) share a common ancestor. Exact.

        Parameters
        ----------
        i : variable
            Variable of the earlier vertex.
        tau_i : int
            Lag of the earlier vertex, >= 0.
        j : variable
            Variable of the vertex at time t.
        """
        ii = self._idx[i]
        jj = self._idx[j]
        scan_hi = tau_i + self.t0 + self.P
        for m in range(tau_i, scan_hi):
            A = self._psi_at(m - tau_i)
            B = self._psi_at(m)
            if np.any(A[ii, :] & B[jj, :]):
                return True
        return False


def have_common_ancestor_var(ts_dag: TsADMG, u: Vertex, v: Vertex,
                             _var: Optional[VARReachability] = None) -> bool:
    """VAR-reachability common-ancestor query, matching the API of
    have_common_ancestor. u=(i,tau_i) meaning (i,t-tau_i); v=(j,tau_j)
    meaning (j,t-tau_j). Builds a VARReachability if one is not supplied via _var (pass a
    shared instance to amortise the psi build across many pair queries).

    Parameters
    ----------
    ts_dag : TsADMG
        Infinite stationary ts-DAG or ts-ADMG.
    u : tuple (i, tau_i)
        Vertex (i, t-tau_i).
    v : tuple (j, tau_j)
        Vertex (j, t-tau_j).
    _var : VARReachability, optional (default: None)
        Precomputed engine for the same graph.

    """
    (i, tau_i) = u
    (j, tau_j) = v
    # normalise so the later (smaller-lag) vertex sits at t, mirroring
    # have_common_ancestor's shifting; common-ancestorship is shift-invariant.
    shift = min(tau_i, tau_j)
    tau_i -= shift
    tau_j -= shift
    if tau_j != 0:
        # put j at t; symmetric in the two vertices
        d = tau_j
        tau_i -= d
        tau_j -= d
    if _var is None:
        _var = VARReachability(ts_dag)
    if tau_i >= 0:
        return _var.have_common_ancestor(i, tau_i, j)
    # tau_i < 0 means i sits later than j: swap roles (symmetry)
    return _var.have_common_ancestor(j, -tau_i, i)


def have_common_ancestor(ts_dag: TsADMG, u: Vertex, v: Vertex,
                         _var: Optional[VARReachability] = None) -> bool:
    """Whether (i, t-tau) and (j, t-tau_j) have a common ancestor in the infinite
    ts-DAG (Problem 2 of the reference), in the sense of Remark 3.9.

    A ts-ADMG input is first reduced to its canonical ts-DAG (Def. 3.4), so a
    bidirected edge counts as a latent common cause. Answered exactly by the
    VAR-reachability engine; pass a shared ``VARReachability`` instance via
    ``_var`` (built on the same graph) to amortise the psi build across many
    pair queries.

    u = (i, tau)  meaning (i, t-tau);   v = (j, tau_j) meaning (j, t-tau_j).

    Parameters
    ----------
    ts_dag : TsADMG
        Infinite stationary ts-DAG or ts-ADMG.
    u : tuple (i, tau)
        Vertex (i, t-tau).
    v : tuple (j, tau_j)
        Vertex (j, t-tau_j).
    _var : VARReachability, optional (default: None)
        Precomputed engine for the same graph.

    """
    return have_common_ancestor_var(ts_dag, u, v, _var=_var)


# --------------------------------------------------------------------------- #
#  Canonical ts-DAG of a ts-ADMG  (Def. 3.4)                                  #
# --------------------------------------------------------------------------- #
def canonical_ts_dag(admg: TsADMG) -> TsADMG:
    """D_c^ts(A): replace every X^i_{t-tau} <-> X^j_t with
    X^i_{t-tau} <- L -> X^j_t  via an auxiliary latent variable L=(i,j,tau).

    The fork sits at L_{t-tau}: L_{t-tau} -> X^i_{t-tau} and L_{t-tau} -> X^j_t.
    In template form (edges into the reference step t) this is:
        L_t      -> X^i_t   (lag 0 into i)   [stationary shift of the first]
        L_{t-tau}-> X^j_t   (lag tau into j)
    so L_{t-tau} is a genuine common ancestor of X^i_{t-tau} and X^j_t.

    Every instance of a template gets its own parentless latent, and these
    latents are independent across time; this is what makes the canonical
    ts-DAG equivalent to the ts-ADMG (same m-separations and window
    marginals). Hence the bidirected templates are the COMPLETE specification
    of latent confounding, with finite memory. A persistent (autodependent)
    latent L(t-1) -> L(t) confounds the series at every lag, which no finite
    set of templates expresses; model it instead as an unobserved variable of
    the ts-DAG, with its autodependency, and marginalise it (observed_vars of
    ts_admg, or hidden variables in OracleCI / CausalEffects).
    """
    new_vars = list(admg.variables)
    new_directed = set(admg.directed_edges)
    for (i, tau), j in admg.bidirected_edges:
        if tau > 0 or (tau == 0 and str(i) < str(j)):
            ii, jj, tt = i, j, tau
        else:
            ii, jj, tt = j, i, tau
        aux = ("L", ii, jj, tt)
        new_vars.append(aux)
        new_directed.add(((aux, 0), ii))
        new_directed.add(((aux, tt), jj))
    return TsADMG(new_vars, new_directed, set())


# --------------------------------------------------------------------------- #
#  ADMG latent projection of a FINITE ADMG  (Def. 2.1)                        #
# --------------------------------------------------------------------------- #
def _finite_admg_latent_projection(vertices: Set[Vertex],
                                   directed: Set[Tuple[Vertex, Vertex]],
                                   bidirected: Set[FrozenSet[Vertex]],
                                   observed: Set[Vertex]
                                   ) -> Tuple[Set[Tuple[Vertex, Vertex]],
                                              Set[FrozenSet[Vertex]]]:
    """sigma_ADMG(O, .) for a finite ADMG given as (V, ->, <->).

    Implemented on the canonical DAG: replace i<->j with i<-l_ij->j, then
    project onto O by the directed/confounding-path rule of Def. 2.1."""
    # canonical DAG
    V = set(vertices)
    E = set(directed)
    lat = set()
    for e in bidirected:
        a, b = tuple(e)
        l = ("lat", frozenset(e))
        V.add(l)
        lat.add(l)
        E.add((l, a))
        E.add((l, b))

    succ: Dict[Vertex, Set[Vertex]] = {v: set() for v in V}
    pred: Dict[Vertex, Set[Vertex]] = {v: set() for v in V}
    for a, b in E:
        succ[a].add(b)
        pred[b].add(a)

    obs = set(observed)

    # directed edge i->j iff directed path with all middles latent (not in O)
    def reachable_through_latent(start) -> Set[Vertex]:
        # observed vertices reachable from `start` via paths whose interior
        # vertices are all outside O
        out = set()
        visited_interior = set()
        # BFS over children; we may stop at observed (record) but may also
        # continue only through non-observed nodes
        from collections import deque
        dq = deque([start])
        while dq:
            x = dq.popleft()
            for c in succ[x]:
                if c in obs:
                    out.add(c)
                    # cannot pass *through* an observed vertex as interior
                else:
                    if c not in visited_interior:
                        visited_interior.add(c)
                        dq.append(c)
        return out

    new_dir: Set[Tuple[Vertex, Vertex]] = set()
    for o in obs:
        for tgt in reachable_through_latent(o):
            if tgt != o:
                new_dir.add((o, tgt))

    # bidirected edge i<->j iff confounding path (common latent ancestor
    # reaching i and j via directed paths through latent interior)
    # Compute, for each vertex, the set of observed vertices reachable
    # downward through latent-only interiors; a confounder is a vertex c
    # (any) with two distinct latent-interior directed paths to i and j whose
    # only observed endpoints are i and j.  Equivalent: there exist o1=i,o2=j
    # both in reachable_through_latent(c) for some c, OR c itself observed
    # acts as directed (handled above).  For bidirected we need a *common
    # ancestor through latent interior* where the root may be latent.
    # Use ancestor sets in the canonical DAG restricted to latent interiors.
    def latent_reachers(target) -> Set[Vertex]:
        # Vertices c that can be the *fork* of a confounding path into target,
        # i.e. there is a directed path c -> ... -> target whose interior
        # vertices (strictly between c and target) are all latent. The arm may
        # start at an observed c (length-1 path c->target) or at a latent c
        # reached through latent interiors. An observed vertex encountered as an
        # interior node terminates that branch (it cannot be a latent middle).
        res = set()
        from collections import deque
        # first hop: direct parents (these are valid forks; interior empty)
        dq = deque()
        for par in pred[target]:
            res.add(par)
            if par not in obs:
                dq.append(par)
        seen = set(dq)
        # continue only through latent interiors
        while dq:
            x = dq.popleft()
            for par in pred[x]:
                res.add(par)
                if par not in obs and par not in seen:
                    seen.add(par)
                    dq.append(par)
        return res

    reach_to: Dict[Vertex, Set[Vertex]] = {o: latent_reachers(o) for o in obs}

    new_bi: Set[FrozenSet[Vertex]] = set()
    obs_list = sorted(obs, key=str)
    for a_idx in range(len(obs_list)):
        for b_idx in range(a_idx + 1, len(obs_list)):
            oi, oj = obs_list[a_idx], obs_list[b_idx]
            common = reach_to[oi] & reach_to[oj]
            # A confounding path oi <- ... -> oj requires every MIDDLE vertex to
            # be latent (Def. 2.1). The fork (root) of that path is a middle
            # vertex, hence must itself be latent. An observed common ancestor
            # therefore does NOT induce a bidirected edge (it gives directed
            # edges instead). So restrict the shared forks to latent vertices.
            common = {c for c in common if c not in obs and c != oi and c != oj}
            if common:
                new_bi.add(frozenset((oi, oj)))
    return new_dir, new_bi


# --------------------------------------------------------------------------- #
#  Algorithm 2:  SIMPLE-TS-ADMG                                               #
# --------------------------------------------------------------------------- #
def simple_ts_admg(ts_dag: TsADMG, p: int) -> MarginalTsADMG:
    """Simple finite marginal ts-ADMG A_{O'}(D),  O' = I x T_O
    (no unobservable components); Sec. 3.3.3 / Alg. 2. Common-ancestor
    queries are answered by the exact VAR-reachability engine.

    Directed edges are the edges of D inside the window [t-p, t]. With Phi,
    Psi, t0, P as in VARReachability, the bidirected edges between window
    vertices (0 <= tau_i, tau_j <= p) are (Prop. 3.8 of the reference)

        X^i_{t-tau_i} <-> X^j_{t-tau_j}
            <=>  [A A'^T][i, j] = 1,   A  = Phi(s)  Psi(m - tau_i - s),
                                       A' = Phi(s') Psi(m - tau_j - s'),
                 for some lags s, s' with tau_i + s > p, tau_j + s' > p and
                 some m in [M, M + t0 + P), M = max(tau_i + s, tau_j + s').

    Here A[i, k] = 1 iff X^k_{t-m} is an ancestor of a parent of
    X^i_{t-tau_i} at lag s, which lies before the window; so the condition
    says that two such parents share a common ancestor.
    ts_admg reduces ADMG inputs and unobserved components to this case
    (canonical ts-DAG, then a finite latent projection).

    Parameters
    ----------
    ts_dag : TsADMG
        Infinite stationary ts-DAG (no bidirected edges).
    p : int
        Window length; the window is [t-p, t].

    """
    I = list(ts_dag.variables)
    out = MarginalTsADMG(observed_vars=I, p=p)
    if not ts_dag.is_ts_dag:
        raise ValueError(
            "simple_ts_admg is defined for ts-DAGs (Alg. 2). For a stationary "
            "ts-ADMG use ts_admg(), which applies the canonical ts-DAG "
            "construction (Def. 3.4) and marginalises the auxiliary latents; "
            "for plain common-ancestor queries on an ADMG, "
            "have_common_ancestor / VARReachability accept ADMGs directly.")

    # --- directed edges: read off directly (Prop. 3.7) ---
    # (i,t-tau_i) -> (j,t-tau_j) in A_{O'} iff that edge is in D and both
    # endpoints are within the window.
    for (i, lag), j in ts_dag.directed_edges:
        # template edge (i, t-lag) -> (j, t); shift so both lie in [t-p, t]
        # endpoint j at lag tau_j, i at tau_j+lag; need tau_j>=0, tau_j+lag<=p
        for tau_j in range(0, p - lag + 1):
            out.add_directed((i, tau_j + lag), (j, tau_j))

    # --- bidirected edges via common-ancestor search (Prop. 3.8) ---
    # Build the reachability engine ONCE and reuse it across all pair queries.
    _var = VARReachability(ts_dag)

    def _has_common_anc(w1, w2):
        return have_common_ancestor_var(ts_dag, w1, w2, _var=_var)

    # parents-into helper on the ts-DAG template
    def parents_of(var) -> List[Tuple[object, int]]:
        # returns list of (parent_var, lag) for edges into var at time t
        return [(pi, lag) for (pi, lag), c in ts_dag.directed_edges if c == var]

    for i in I:
        for j in I:
            for dtau in range(0, p + 1):           # Delta tau = |tau_i - tau_j|
                if not (str(i) < str(j) or dtau > 0):
                    continue
                for tau_j in range(0, p - dtau + 1):
                    # window vertices (i, tau_j + dtau) and (j, tau_j)
                    found = False
                    # parents of v1 and v2 strictly before the window
                    for (k, lk) in parents_of(i):
                        tau_k = tau_j + dtau + lk      # lag of parent of v1 from t
                        if tau_k <= p:
                            continue
                        for (l, ll) in parents_of(j):
                            tau_l = tau_j + ll
                            if tau_l <= p:
                                continue
                            # shift the temporally-later parent to time t
                            if tau_k > tau_l or (tau_k == tau_l and str(k) < str(l)):
                                w1 = (k, tau_k - tau_l)
                                w2 = (l, 0)
                            else:
                                w1 = (k, 0)
                                w2 = (l, tau_l - tau_k)
                            if _has_common_anc(w1, w2):
                                found = True
                                break
                        if found:
                            break
                    if found:
                        # add bidirected edges for this and all backward shifts
                        for ttau_j in range(tau_j, p - dtau + 1):
                            out.add_bidirected((i, ttau_j + dtau), (j, ttau_j))
    return out


# --------------------------------------------------------------------------- #
#  Algorithm 1:  TS-ADMG  (top-level)                                         #
# --------------------------------------------------------------------------- #
def ts_admg(admg: TsADMG, observed_vars: Sequence[object], p: int,
            hidden_cells: Optional[Set[Vertex]] = None) -> MarginalTsADMG:
    """Finite marginal ts-ADMG A_O(A) of an infinite ts-ADMG A on
    O = I_O x {t-tau | 0<=tau<=p}  (Problem 1 / Alg. 1).

    Steps (Fig. 4):
      1. D  <- canonical ts-DAG of A                       (Def. 3.4)
      2. A' <- simple marginal ts-ADMG of D over L^temp    (Alg. 2)
      3. A_O <- sigma_ADMG(O, A')  marginalising L^unob     (Def. 2.1)

    Parameters
    ----------
    admg : TsADMG
        Infinite stationary ts-ADMG.
    observed_vars : sequence
        Observed variables; all other variables are marginalised.
    p : int
        Window length; the window is [t-p, t].
    hidden_cells : set of (var, tau), optional (default: None)
        Vertices inside the window that are additionally treated as latent
        (hidden specific time steps, as in Tigramite's per-(var, lag)
        ``hidden_variables``). They are removed from the observed set, so
        confounding paths may route through them.
    """
    I_O = list(observed_vars)
    D = canonical_ts_dag(admg)

    # step 2: simple marginal ts-ADMG over the *full* variable set of D
    Aprime = simple_ts_admg(D, p)

    # step 3: project A' onto O = I_O x T_O, marginalising temporally observed
    # but unobservable vertices (original latent components + auxiliaries).
    window = range(0, p + 1)
    all_vertices: Set[Vertex] = set()
    for v in D.variables:
        for tau in window:
            all_vertices.add((v, tau))
    observed: Set[Vertex] = {(v, tau) for v in I_O for tau in window}
    if hidden_cells:
        observed -= set(hidden_cells)

    new_dir, new_bi = _finite_admg_latent_projection(
        vertices=all_vertices,
        directed=set(Aprime.directed),
        bidirected=set(Aprime.bidirected),
        observed=observed,
    )
    result = MarginalTsADMG(observed_vars=I_O, p=p)
    result.directed = new_dir
    result.bidirected = new_bi
    return result


# ===================================================================== #
#  Tigramite-format adapters                                            #
# ===================================================================== #
def check_stationary_mag(mag: TsADMG, raise_on_violation: bool = True):
    """Check that a stationary ts-graph with directed and bidirected edge
    templates (no undirected edges, i.e. no selection bias) is a valid
    stationary MAG-candidate: an ANCESTRAL mixed graph with at most one edge
    per pair of unrolled vertices.

    Checks performed (violations returned as a list of strings):
      1. no self edges;
      2. at most one edge template per unrolled vertex pair;
      3. the contemporaneous directed part Phi(0) is acyclic;
      4. ancestrality of every bidirected template X^i_{t-tau_b} <-> X^j_t:
         since all directed edges point forward in time, ancestrality fails
         iff  Psi(tau_b)[j, i] = 1  or, for tau_b = 0 only, Psi(0)[i, j] = 1,
         where Psi are the boolean reachability matrices of the DIRECTED part
         alone (an ancestor of a vertex never lies later in time, so only
         these entries can witness a violation).

    Maximality is NOT checked: it is not required for the canonical-DAG
    semantics or the projection.

    Parameters
    ----------
    mag : TsADMG
        Stationary ts-graph with directed and bidirected edge templates.
    raise_on_violation : bool, optional (default: True)
        If True, raise ValueError on the first set of violations; otherwise
        return them.

    """
    violations = []
    directed = set(mag.directed_edges)
    bidirected = set(mag.bidirected_edges)

    for (i, tau), j in directed:
        if i == j and tau == 0:
            violations.append("directed self edge on %r" % (i,))
    for (i, tau), j in bidirected:
        if i == j and tau == 0:
            violations.append("bidirected self edge on %r" % (i,))

    def _cells(edges):
        cells = set()
        for (i, tau), j in edges:
            if tau == 0:
                cells.add((frozenset((i, j)), 0))
            else:
                cells.add(((i, j), tau))
        return cells
    for c in _cells(directed) & _cells(bidirected):
        violations.append("directed and bidirected edge on the same cell %r"
                         % (c,))

    contemp = {}
    for (i, tau), j in directed:
        if tau == 0:
            contemp.setdefault(j, set()).add(i)
    nodes = set(mag.variables)
    parents = {v: set(contemp.get(v, ())) & nodes for v in nodes}
    changed = True
    while changed and nodes:
        changed = False
        for v in list(nodes):
            if not (parents[v] & nodes):
                nodes.discard(v)
                changed = True
    if nodes:
        violations.append("contemporaneous directed part has a cycle among %r"
                         % (sorted(nodes, key=str),))
        if raise_on_violation:
            raise ValueError("not a stationary MAG: " + "; ".join(violations))
        return violations

    if bidirected:
        directed_only = TsADMG(list(mag.variables), directed, set())
        var = VARReachability(directed_only)
        idx = var._idx
        for (i, tau_b), j in bidirected:
            if i == j and tau_b == 0:
                continue
            if var._psi_at(tau_b)[idx[j], idx[i]]:
                violations.append(
                    "bidirected X^%r_{t-%d} <-> X^%r_t violates ancestrality: "
                    "X^%r_{t-%d} is an ancestor of X^%r_t"
                    % (i, tau_b, j, i, tau_b, j))
            if tau_b == 0 and var._psi_at(0)[idx[i], idx[j]]:
                violations.append(
                    "bidirected X^%r_t <-> X^%r_t violates ancestrality: "
                    "X^%r_t is an ancestor of X^%r_t" % (i, j, j, i))

    if violations and raise_on_violation:
        raise ValueError("not a stationary MAG: " + "; ".join(violations))
    return violations


def is_stationary_mag(mag: TsADMG) -> bool:
    """Whether the stationary ts-graph is a valid ancestral mixed graph
    without selection bias (maximality not checked)."""
    return len(check_stationary_mag(mag, raise_on_violation=False)) == 0


def ts_mag_projection(mag: TsADMG, observed_vars: Sequence[object], p: int,
                      hidden_cells: Optional[Set[Vertex]] = None) -> MarginalTsADMG:
    """Finite marginal ts-ADMG of an infinite stationary ts-MAG without
    selection bias. Validates ancestrality (check_stationary_mag), then
    interprets M through its canonical ts-DAG D(M) (Richardson & Spirtes
    2002): m-separation in M coincides with d-separation in D(M), so the
    finite marginal preserves the m-separation model of the infinite
    stationary MAG among the window vertices. Output is a ts-ADMG; use
    tsg_mag_from_tsg_admg_array to obtain the window MAG (needed e.g. for
    edge-visibility / amenability reasoning).

    Parameters
    ----------
    mag : TsADMG
        Infinite stationary ts-MAG (directed and bidirected edge templates).
    observed_vars : sequence
        Observed variables; all other variables are marginalised.
    p : int
        Window length; the window is [t-p, t].
    hidden_cells : set of (var, tau), optional (default: None)
        Vertices inside the window that are additionally treated as latent
        (hidden specific time steps, as in Tigramite's per-(var, lag)
        ``hidden_variables``). They are removed from the observed set, so
        confounding paths may route through them.

    """
    check_stationary_mag(mag, raise_on_violation=True)
    return ts_admg(mag, observed_vars, p, hidden_cells=hidden_cells)


def tsg_mag_from_tsg_admg_array(arr):
    """MAG of a finite ts-ADMG given as a 4-D array [N, N, p+1, p+1] with
    '-->'/'<--'/'<->'/'+->'/'<-+' entries (all window vertices observed). Returns a 4-D
    array of the same shape containing the MAG.

    Standard ADMG -> MAG construction: u, v are adjacent in the MAG iff the
    ADMG contains a primitive inducing path between them (a path on which
    every non-endpoint vertex is a collider and an ancestor of u or of v);
    the edge is oriented u --> v if u is an ancestor of v, and u <-> v if
    neither is an ancestor of the other. The result has the same
    m-separation model as the input ADMG and is ancestral and maximal.

    The inducing paths are found by a reachability search. Whether a path
    can be continued from a vertex w to a vertex x depends only on the edges
    between w and x and on whether x is an ancestor of u or v, not on the
    vertices visited before w. Every vertex is therefore expanded at most
    once per pair (u, v): a path that returns to a vertex contains a shorter
    path with the same end points, obtained by cutting out the loop. The run
    time per pair is linear in the number of bidirected edges. (Enumerating
    the simple collider paths instead takes factorial time in the size of a
    bidirected clique.)
    """
    N = arr.shape[0]
    P1 = arr.shape[2]
    verts = [(i, ta) for i in range(N) for ta in range(P1)]

    # edge-mark OPTIONS per ordered pair: a set of (mark_at_u, mark_at_v)
    # with 'h' head / 't' tail. The ADMG vocabulary includes '+->' (a directed
    # AND a bidirected edge between the same pair), which contributes BOTH
    # options; a path may use either parallel edge.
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

    # ancestor sets via directed edges
    an = {u: {u} for u in verts}
    changed = True
    while changed:
        changed = False
        for (u, v) in directed_pairs:         # u --> v
            before = len(an[v])
            an[v] |= an[u]
            if len(an[v]) != before:
                changed = True

    # The three kinds of steps of a path u *-> x_1 <-> ... <-> x_k <-* v on
    # which x_1, ..., x_k are colliders. A step uses ONE of the parallel
    # edges between two vertices:
    #   head_at_far[w]:  x with an edge between w and x that has a head at x
    #                    (first step, w = u is an end point: any mark at w)
    #   both_heads[w]:   x with an edge that has heads at w and at x
    #                    (step between two colliders)
    #   head_at_near[w]: x with an edge that has a head at w
    #                    (last step, x = v is an end point: any mark at x)
    head_at_far = {u: set() for u in verts}
    both_heads = {u: set() for u in verts}
    head_at_near = {u: set() for u in verts}
    for (w, x), opts in marks.items():
        for (mw, mx) in opts:
            if mx == "h":
                head_at_far[w].add(x)
            if mw == "h":
                head_at_near[w].add(x)
            if mw == "h" and mx == "h":
                both_heads[w].add(x)

    def _inducing_path(u, v):
        if v in adj[u]:
            return True
        anc_uv = an[u] | an[v]
        # Search over the vertices that can be reached from u along a path
        # whose internal vertices are colliders and ancestors of u or v.
        # Each vertex is expanded once (see the docstring). u and v are not
        # adjacent here, so v is not reached in the first step.
        visited = {u}
        stack = []
        for x in head_at_far[u]:
            if x in anc_uv:
                visited.add(x)
                stack.append(x)
        while stack:
            w = stack.pop()
            # w is a collider if the path ends here with a head at w
            if v in head_at_near[w]:
                return True
            for x in both_heads[w]:
                if x not in visited and x != v and x in anc_uv:
                    visited.add(x)
                    stack.append(x)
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


def _ts_dag_from_links(links):
    """Build a TsADMG (directed-only) from a Tigramite ``links`` dict.

    ``links`` maps each variable index j to a list of entries either
    ``((i, lag), coeff, func)`` or ``(i, lag)`` with lag <= 0, meaning
    (i, t+lag) -> (j, t).  Zero-coefficient links are skipped.
    """
    variables = list(links.keys())
    directed = set()
    for j in links:
        for link_props in links[j]:
            if len(link_props) == 3:
                (i, lag) = link_props[0]
                coeff = link_props[1]
            else:
                (i, lag) = link_props
                coeff = 1.
            if coeff == 0.:
                continue
            directed.add(((i, abs(int(lag))), j))
    return TsADMG(variables, directed, set())


def have_common_ancestor_in_stationary_dag(links, i, tau_i, j):
    """Whether (i, t-tau_i) and (j, t) share a common ancestor (Remark 3.9)
    in the infinite stationary ts-DAG defined by ``links``.

    Parameters
    ----------
    links : dict
        Tigramite links dict (directed SCM; latents already expanded to
        observed nodes, as OracleCI does internally).
    i, j : int
        Variable indices.
    tau_i : int
        Non-negative lag of the first vertex back from t.

    Returns
    -------
    bool
    """
    ts = _ts_dag_from_links(links)
    return have_common_ancestor(ts, (i, int(abs(tau_i))), (j, 0))


def stationary_admg_projection_from_links(links, observed_vars, p):
    """Finite marginal ts-ADMG on [t-p, t] from a Tigramite ``links`` dict.

    Returns a dict ``{'directed': set of ((i,tau_i),(j,tau_j)),
    'bidirected': set of frozenset({(i,tau_i),(j,tau_j)})}``,
    with tau the lag back from t (0..p).

    Parameters
    ----------
    links : dict
        Tigramite links dict {j: [((i, -tau), coeff, func), ...]}.
    observed_vars : sequence
        Observed variables; all other variables are marginalised.
    p : int
        Window length; the window is [t-p, t].

    """
    ts = _ts_dag_from_links(links)
    marg = ts_admg(ts, list(observed_vars), int(p))
    return {"directed": marg.directed, "bidirected": marg.bidirected}


def _ts_dag_from_graph_array(graph):
    """Directed TsADMG (canonical ts-DAG) from a Tigramite '<U3' graph array."""
    return canonical_ts_dag(_ts_mixed_from_graph_array(graph))


def _ts_mixed_from_graph_array(graph):
    """Mixed TsADMG (directed + bidirected templates, NOT canonicalised) from
    a Tigramite '<U3' stationary graph array."""
    N = graph.shape[0]
    tau_max = graph.shape[2] - 1
    variables = list(range(N))
    directed = set()
    bidirected = set()
    for i in range(N):
        for j in range(N):
            for tau in range(tau_max + 1):
                e = graph[i, j, tau]
                if e == "" or e is None:
                    continue
                if e == "-->":
                    directed.add(((i, tau), j))
                elif e == "<--":
                    directed.add(((j, tau), i))
                elif e == "<->":
                    if tau > 0 or i < j:
                        bidirected.add(((i, tau), j))
                elif e == "+->":
                    directed.add(((i, tau), j))
                    if tau > 0 or i < j:
                        bidirected.add(((i, tau), j))
                elif e == "<-+":
                    directed.add(((j, tau), i))
                    if tau > 0:
                        bidirected.add(((j, tau), i))
                    elif i < j:
                        bidirected.add(((i, tau), j))
    return TsADMG(variables, directed, bidirected)


# ===================================================================== #
# ===================================================================== #
#  Default integration entry points                                     #
# ===================================================================== #
def project_to_tsg_admg_array(admg_or_links, p, observed_vars=None,
                              is_links=False, hidden_cells=None):
    """Tigramite 4-D ``tsg_admg`` array [N,N,p+1,p+1] of the finite marginal
    ts-ADMG on [t-p, t], computed exactly via the projection (no deep
    unrolling). This is the object that should be handed to CausalEffects /
    OracleCI instead of unrolling the stationary graph to a large tau_max.

    Parameters
    ----------
    admg_or_links : TsADMG or dict
        Infinite stationary ts-ADMG, or a Tigramite ``links`` dict
        {j: [((i, -tau), coeff, func), ...] or [(i, -tau), ...]}.
    p : int
        Window length; the window is [t-p, t].
    observed_vars : list, optional (default: None)
        Observed variables. If None, all variables except the auxiliary
        latents of the canonical ts-DAG are observed.
    is_links : bool, optional (default: False)
        Treat admg_or_links as a links dict (also inferred for dicts).
    hidden_cells : set of (var, tau), optional (default: None)
        Vertices inside the window that are additionally treated as latent
        (hidden specific time steps, as in Tigramite's per-(var, lag)
        ``hidden_variables``). They are removed from the observed set, so
        confounding paths may route through them.

    """
    import numpy as np
    if is_links or isinstance(admg_or_links, dict):
        admg = _ts_dag_from_links(admg_or_links)
    elif hasattr(admg_or_links, "variables") and hasattr(admg_or_links, "directed_edges"):
        admg = admg_or_links
    else:
        raise TypeError("admg_or_links must be a TsADMG-like object or links dict")
    if observed_vars is None:
        # Exclude auxiliary latent variables introduced by the canonical ts-DAG
        # reduction of bidirected edges (Def. 3.4); these are keyed as
        # ("L", i, j, tau) tuples and must be marginalised, not observed.
        observed_vars = [v for v in admg.variables
                         if not (isinstance(v, tuple) and len(v) > 0 and v[0] == "L")]
    marg = ts_admg(admg, list(observed_vars), int(p), hidden_cells=hidden_cells)
    var_index = {v: k for k, v in enumerate(observed_vars)}
    N = len(observed_vars)
    G = np.zeros((N, N, p + 1, p + 1), dtype='<U3')
    G[:] = ""
    rev = {"-->": "<--", "<--": "-->", "<->": "<->", "+->": "<-+", "<-+": "+->"}

    def put(a, b, marker):
        (vi, ti), (vj, tj) = a, b
        if vi not in var_index or vj not in var_index:
            return
        ia, ib = var_index[vi], var_index[vj]
        G[ia, ib, ti, tj] = marker
        G[ib, ia, tj, ti] = rev[marker]

    for (u, v) in marg.directed:
        put(u, v, "-->")
    for e in marg.bidirected:
        a, b = tuple(e)
        (vi, ti), (vj, tj) = a, b
        if vi not in var_index or vj not in var_index:
            continue
        ia, ib = var_index[vi], var_index[vj]
        existing = G[ia, ib, ti, tj]
        if existing == "-->":
            put(a, b, "+->")
        elif existing == "<--":
            put(b, a, "+->")
        else:
            put(a, b, "<->")
    return G


def faithful_tsg_admg_from_stationary_graph(graph, observed_vars=None, p=None):
    """Convenience: from a Tigramite stationary graph array, return an exact
    finite ``tsg_admg`` array on window p (default: graph.shape[2]-1), computed
    via the exact projection. Hand the result to CausalEffects(graph_type='tsg_admg')
    or OracleCI to avoid unrolling the infinite graph to a large tau_max.

    Parameters
    ----------
    graph : array of shape (N, N, tau_max+1)
        Tigramite stationary graph array ('-->', '<->', '+->' and mirrored
        entries).
    observed_vars : list, optional (default: None)
        Observed variables. If None, all variables of the graph are observed.
    p : int, optional (default: None)
        Window length; the window is [t-p, t]. If None, graph.shape[2]-1.

    """
    if p is None:
        p = graph.shape[2] - 1
    ts = _ts_dag_from_graph_array(graph)
    return project_to_tsg_admg_array(ts, p=int(p), observed_vars=observed_vars)
