"""Tigramite causal discovery for time series."""

# Author: Irene Gema Castillo Mansilla, Urmi Ninad, Jakob Runge
#
# License: GNU General Public License v3.0
#
# This module contains code adapted from TS-BOSS
# (https://github.com/irenecastillo/TS-BOSS) and BOSS
# (https://github.com/bja43/boss), both under the MIT License:
#
#   Copyright (c) 2026 Irene Gema Castillo Mansilla (TS-BOSS)
#   Copyright (c) 2024 Bryan Andrews (BOSS)
#
#   Permission is hereby granted, free of charge, to any person obtaining a
#   copy of this software and associated documentation files (the
#   "Software"), to deal in the Software without restriction, including
#   without limitation the rights to use, copy, modify, merge, publish,
#   distribute, sublicense, and/or sell copies of the Software, and to permit
#   persons to whom the Software is furnished to do so, subject to the
#   following conditions:
#
#   The above copyright notice and this permission notice shall be included
#   in all copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
#   OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
#   MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
#   NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
#   DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
#   OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
#   USE OR OTHER DEALINGS IN THE SOFTWARE.

import warnings

import numpy as np

from ..pcmci_base import PCMCIbase
from .._too_few_samples import ill_conditioned
from ..results import discovery_run
from ..warning_codes import _warn


class _BIC:
    """Gaussian BIC of a node given a parent set, from the Cholesky factor of
    the correlation matrix (score of the original TS-BOSS and BOSS code).

    The score of node x with parents Z is -1/2 log(residual variance) -
    |Z| w with w = penalty_discount/4 log(n)/n, i.e., the BIC divided by 2n.
    A saturated parent set (n - |Z| - 2 <= 0, with the mean as one more
    parameter) scores -inf: its residual variance is zero or undetermined.
    """

    def __init__(self, data, penalty_discount=2.):
        self.n, self.p = data.shape
        self.corr = np.corrcoef(data.T)
        self.set_penalty_discount(penalty_discount)

    def set_penalty_discount(self, penalty_discount):
        self.penalty_discount = penalty_discount
        self.w = penalty_discount / 4. * np.log(self.n) / self.n

    def saturated(self, Z):
        return self.n - len(Z) - 2 <= 0

    def score(self, x, Z=()):
        if self.saturated(Z):
            return -np.inf
        S = sorted(Z) + [x]
        L = np.linalg.cholesky(self.corr[np.ix_(S, S)])
        return -np.log(L[-1, -1]) - len(Z) * self.w


class _QRBIC(_BIC):
    """Numerically stable version of _BIC (same formula).

    Near a unit root, or with chains of persistent processes, the window
    correlation matrix can have condition numbers of about 1e15. The Cholesky
    factor then fails or yields wrong residual variances. _QRBIC takes one QR
    decomposition of the standardized data, X = Q R. Since Q has orthonormal
    columns, the residual of the regression of column x on columns Z equals
    the residual of the small least squares problem R[:, Z] b = R[:, x].
    Scores are cached.
    """

    def __init__(self, data, penalty_discount=2.):
        self.n, self.p = data.shape
        std_data = (data - data.mean(axis=0)) / data.std(axis=0)
        self.R = np.linalg.qr(std_data, mode='r')
        self.set_penalty_discount(penalty_discount)

    def set_penalty_discount(self, penalty_discount):
        super().set_penalty_discount(penalty_discount)
        self._cache = {}

    def score(self, x, Z=()):
        key = (x, tuple(sorted(Z)))
        val = self._cache.get(key)
        if val is None and self.saturated(Z):
            val = -np.inf
            self._cache[key] = val
        if val is None:
            if len(Z) > 0:
                A = self.R[:, list(key[1])]
                y = self.R[:, x]
                r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
                res_var = (r @ r) / self.n
            else:
                res_var = 1.
            val = -0.5 * np.log(res_var) - len(Z) * self.w
            self._cache[key] = val
        return val


class _GSTNode:
    """Node of a grow-shrink tree (BOSS). The tree's required parents are
    always included and never removed in the shrink step.

    The branches are sorted best-first, so that the grow step adds the parent
    with the largest score, as in the GrowShrinkTree of Tetrad. The Python
    BOSS and TS-BOSS code sorts them in increasing order; best-first gives
    equal or higher scores in most cases and is considerably faster.
    """

    def __init__(self, tree, add=None, score=None):
        if score is None:
            score = tree.local_score(list(tree.required))
        self.tree = tree
        self.add = add
        self.grow_score = score
        self.shrink_score = score
        self.branches = None
        self.remove = None

    def __lt__(self, other):
        return self.grow_score > other.grow_score

    def grow(self, available, parents):
        self.branches = []
        for add in available:
            parents.append(add)
            score = self.tree.local_score(parents)
            parents.remove(add)
            if score > self.grow_score:
                self.branches.append(_GSTNode(self.tree, add, score))
        self.branches.sort()

    def shrink(self, parents):
        self.remove = []
        while True:
            best = None
            for remove in [parent for parent in parents
                           if parent not in self.tree.required]:
                parents.remove(remove)
                score = self.tree.local_score(parents)
                parents.append(remove)
                if score > self.shrink_score:
                    self.shrink_score = score
                    best = remove
            if best is None:
                break
            self.remove.append(best)
            parents.remove(best)

    def trace(self, prefix, available, parents):
        if self.branches is None:
            self.grow(available, parents)
        for branch in self.branches:
            available.remove(branch.add)
            if branch.add in prefix:
                parents.append(branch.add)
                return branch.trace(prefix, available, parents)
        if self.remove is None:
            self.shrink(parents)
            return self.shrink_score
        for remove in self.remove:
            parents.remove(remove)
        return self.shrink_score


class _GrowShrinkTree:
    """Grow-shrink tree of one node for a fixed set of required parents."""

    def __init__(self, vertex, local_score, required):
        self.vertex = vertex
        self.local_score = local_score
        self.required = tuple(required)
        self.root = _GSTNode(self)


class _NodeTrees:
    """Grow-shrink trees of one current-time node of the window.

    allowed are the window nodes that may be parents. required are parents
    that are always included (lagged links and contemporaneous links with
    known existence and orientation; the latter always precede the node in
    the order). adjacent_required are contemporaneous nodes whose adjacency
    is known but not the orientation: they are required parents whenever
    they precede the node in the order. One tree is kept for each such set
    of required parents.
    """

    def __init__(self, vertex, scorer, allowed, required=(),
                 adjacent_required=()):
        self.vertex = vertex
        self.scorer = scorer
        self.allowed = sorted(allowed)
        self.required = list(required)
        self.adjacent_required = list(adjacent_required)
        self._trees = {}

    def local_score(self, parents):
        return self.scorer.score(self.vertex, parents)

    def trace(self, prefix, parents=None):
        """Score of the node with its best parents in prefix.

        Parameters
        ----------
        prefix : list
            Window nodes that precede the node in the order.
        parents : list, optional (default: None)
            List to which the parents are appended.

        Returns
        -------
        score : float
            Score of the node given its parents.
        """
        if parents is None:
            parents = []
        required = self.required + [u for u in self.adjacent_required
                                    if u in prefix]
        key = tuple(sorted(required))
        tree = self._trees.get(key)
        if tree is None:
            tree = _GrowShrinkTree(self.vertex, self.local_score, required)
            self._trees[key] = tree
        parents.extend(required)
        available = [u for u in self.allowed if u not in required]
        return tree.root.trace(prefix, available, parents)


class TSBOSS(PCMCIbase):
    r"""TS-BOSS causal discovery for time series datasets.

    TS-BOSS (Castillo Mansilla and Ninad, 2026) adapts the score-based Best
    Order Score Search (BOSS, Andrews et al., 2023) to stationary time
    series. The data is unrolled into a time window of the lags 0, ...,
    tau_max. The lagged variables precede the contemporaneous ones in every
    order; BOSS permutes only the contemporaneous variables and finds the
    best parents of each contemporaneous variable among its predecessors
    with grow-shrink trees. The result is a time series DAG, which by
    default is converted into its CPDAG (Markov equivalence class).

    TS-BOSS assumes causal stationarity, no hidden confounders, and linear
    Gaussian relationships for the BIC score. Lagged variables in the window
    have no parents, i.e., the window is conditioned on its lagged part as
    in PCMCI+. Since TS-BOSS uses no conditional independence test, there is
    no cond_ind_test argument.

    Parameters
    ----------
    dataframe : data object
        This is the Tigramite dataframe object. Among others, it has the
        attributes dataframe.values yielding a numpy array of shape (
        observations T, variables N) and optionally a mask of the same shape.
        Missing values and multiple datasets are handled as in
        DataFrame.construct_array.
    mask_type : {None, 'x', 'y', 'xy'}, optional (default: None)
        Whether samples (time windows) are removed that are masked in the
        lagged variables ('x'), the contemporaneous variables ('y'), or both
        ('xy'). If None, the mask of the dataframe is not used (with a
        warning if the dataframe has a mask).
    verbosity : int, optional (default: 0)
        Verbose levels 0, 1, ...

    Attributes
    ----------
    all_parents : dictionary
        Dictionary of form {0:[(0, -1), (3, -2), ...], 1:[], ...} containing
        the parents in the estimated DAG.
    dag : array of shape [N, N, tau_max+1]
        Estimated time series DAG.
    dag_score : float
        Score of the estimated DAG (sum of the BIC scores of the
        contemporaneous variables).

    References
    ----------
    - I. G. Castillo Mansilla, U. Ninad: Learning Causal Structure of Time
      Series using Best Order Score Search. Proceedings of Machine Learning
      Research 343 (Probabilistic Graphical Models, PGM 2026).
      https://proceedings.mlr.press/v343/castillo-mansilla26a.html
    - B. Andrews, J. Ramsey, R. Sanchez Romero, J. Camchong, E. Kummerfeld:
      Fast scalable and accurate discovery of DAGs using the best order
      score search and grow-shrink trees. Advances in Neural Information
      Processing Systems 36 (2023).
      https://proceedings.neurips.cc/paper_files/paper/2023/hash/c9cde817d04811ba28e44071bd9f76a5-Abstract-Conference.html
    """

    def __init__(self, dataframe, mask_type=None, verbosity=0):
        self.dataframe = dataframe
        self.cond_ind_test = None
        if dataframe.has_vector_data:
            raise ValueError("Only scalar data allowed for TSBOSS "
                             "(no vector_vars).")
        if mask_type not in (None, 'x', 'y', 'xy'):
            raise ValueError("mask_type must be one of None, 'x', 'y', 'xy'.")
        self.mask_type = mask_type
        if mask_type is None and getattr(dataframe, 'mask', None) is not None:
            warnings.warn("The dataframe has a mask, but mask_type is None: "
                          "TSBOSS does not use the mask. Pass mask_type='y', "
                          "'x' or 'xy' to remove the masked samples.",
                          stacklevel=2)
        self.verbosity = verbosity
        self.var_names = self.dataframe.var_names
        self.T = self.dataframe.T
        self.N = self.dataframe.N

    @discovery_run()
    def run_tsboss(self,
                   link_assumptions=None,
                   tau_min=0,
                   tau_max=1,
                   penalty_discount=2.,
                   score='qr',
                   output='cpdag',
                   seed=None):
        r"""Runs TS-BOSS.

        Parameters
        ----------
        link_assumptions : dict, optional (default: None)
            Dictionary of form {j:{(i, -tau): link_type, ...}, ...} specifying
            assumptions about links, see PCMCIbase._set_link_assumptions. Links
            that do not appear are absent. A middle mark '-' implies that the
            link exists, and the orientations '-->', '-?>', '<--', '<?-' of
            contemporaneous links are kept in the CPDAG.
        tau_min : int, optional (default: 0)
            Minimum time lag.
        tau_max : int, optional (default: 1)
            Maximum time lag. Must be larger than or equal to tau_min.
        penalty_discount : float, optional (default: 2.)
            Penalty discount of the BIC score: the penalty per parameter is
            penalty_discount/4 log(n)/n; 2 is the standard BIC. Larger values
            give sparser graphs.
        score : {'qr', 'cholesky'}, optional (default: 'qr')
            'qr' computes the BIC with least squares on the R factor of one QR
            decomposition of the window, which is numerically stable for
            strongly autocorrelated data. 'cholesky' computes the same score
            from Cholesky factors of the correlation matrix as in the original
            TS-BOSS code; this can fail near unit roots.
        output : {'cpdag', 'dag'}, optional (default: 'cpdag')
            Whether the graph is the estimated DAG or its CPDAG. The CPDAG
            contains the orientations implied by the lagged links and by the
            link assumptions.
        seed : int, optional (default: None)
            Seed of the random number generator that shuffles the
            contemporaneous variables in the search.

        Returns
        -------
        graph : array of shape [N, N, tau_max+1]
            Estimated graph with links '-->' and '<--' and, for the CPDAG,
            'o-o' for unoriented contemporaneous links.
        val_matrix : array of shape [N, N, tau_max+1]
            Partial correlation of each link in the DAG given the other
            parents of its child (symmetric for contemporaneous links); 0 for
            absent links.
        score : float
            Score of the estimated DAG.
        """
        if (not isinstance(tau_min, (int, np.integer))
                or not isinstance(tau_max, (int, np.integer))
                or tau_min < 0 or tau_max < tau_min):
            raise ValueError("tau_min and tau_max must be integers with "
                             "0 <= tau_min <= tau_max.")
        if not np.isfinite(penalty_discount) or penalty_discount < 0:
            raise ValueError("penalty_discount must be a non-negative number.")
        if score not in ('qr', 'cholesky'):
            raise ValueError("score must be 'qr' or 'cholesky'.")
        if output not in ('cpdag', 'dag'):
            raise ValueError("output must be 'cpdag' or 'dag'.")

        N = self.N
        self.tau_max = tau_max
        _int_link_assumptions = self._set_link_assumptions(
            link_assumptions, tau_min, tau_max)

        data = self._window_data(tau_max)
        n_samples, p = data.shape
        if n_samples < 2:
            raise ValueError("Not enough samples for TS-BOSS.")
        if np.any(data.std(axis=0) == 0.):
            raise ValueError("TS-BOSS requires non-constant variables.")
        scorer = (_QRBIC if score == 'qr' else _BIC)(data, penalty_discount)
        # All scores are regressions on the standardized window: with a
        # condition number beyond about 1e-2 / eps they are rounding noise
        sing = np.linalg.svd((data - data.mean(axis=0)) / data.std(axis=0),
                             compute_uv=False)
        if ill_conditioned(sing):
            # stacklevel 3: run_tsboss is wrapped by discovery_run
            _warn('TG107', stacklevel=3, condition=sing[0] / sing[-1])

        # Unrolled window node of variable i at lag tau
        def node(i, tau):
            return (tau_max - tau) * N + i

        # Constraints from the link assumptions
        trees = {}
        precede = {j: [] for j in range(N)}
        for j in range(N):
            allowed, required, adjacent_required = [], [], []
            for (i, lag), link in _int_link_assumptions[j].items():
                u = node(i, -lag)
                if lag != 0:
                    allowed.append(u)
                    if link[1] == '-':
                        required.append(u)
                elif link[2] != '-':
                    # i_t may be a parent of j_t
                    allowed.append(u)
                    if link == '-->':
                        required.append(u)
                        precede[j].append(i)
                    elif link == 'o-o':
                        adjacent_required.append(u)
            trees[node(j, 0)] = _NodeTrees(node(j, 0), scorer, allowed,
                                           required, adjacent_required)

        # Initial order: lagged nodes, then the contemporaneous nodes in an
        # order that respects the known contemporaneous orientations
        self._precede = {node(j, 0): [node(i, 0) for i in precede[j]]
                         for j in range(N)}
        self._follow = {node(j, 0): [] for j in range(N)}
        for v, before in self._precede.items():
            for u in before:
                self._follow[u].append(v)
        order = list(range(tau_max * N)) + self._initial_order(precede, node)

        rng = np.random.default_rng(seed)
        self._optimize_order(order, trees, N, rng)

        # Parents of the contemporaneous nodes and DAG
        parents = {}
        total_score = 0.
        for k, v in enumerate(order[-N:]):
            parents[v] = []
            total_score += trees[v].trace(order[:p - N + k], parents[v])

        dag = np.zeros((N, N, tau_max + 1), dtype='<U3')
        val_matrix = np.zeros((N, N, tau_max + 1))
        if score == 'qr':
            R = scorer.R
        else:
            R = np.linalg.qr((data - data.mean(axis=0)) / data.std(axis=0),
                             mode='r')
        self.all_parents = {}
        for j in range(N):
            v = node(j, 0)
            self.all_parents[j] = []
            for u in parents[v]:
                i, tau = u % N, tau_max - u // N
                self.all_parents[j].append((i, -tau))
                others = [w for w in parents[v] if w != u]
                val = self._partial_correlation(R, u, v, others)
                dag[i, j, tau] = '-->'
                val_matrix[i, j, tau] = val
                if tau == 0:
                    dag[j, i, 0] = '<--'
                    val_matrix[j, i, 0] = val
            self.all_parents[j].sort(key=lambda link: (-link[1], link[0]))

        self.dag = dag
        self.dag_score = total_score
        if output == 'cpdag':
            graph = self.get_cpdag_from_dag(
                dag, link_assumptions=_int_link_assumptions)
        else:
            graph = dag.copy()

        if self.verbosity > 0:
            self._print_parents()


        return {'graph': graph,
                'val_matrix': val_matrix,
                'score': total_score}

    def _window_data(self, tau_max):
        """Array of shape (samples, N*(tau_max+1)) whose columns are the
        variables at lags tau_max, ..., 1, 0 (variable index fastest)."""
        X = [(i, -tau) for tau in range(tau_max, 0, -1)
             for i in range(self.N)]
        Y = [(i, 0) for i in range(self.N)]
        array, _, _ = self.dataframe.construct_array(
            X=X, Y=Y, Z=[], tau_max=tau_max, mask_type=self.mask_type,
            remove_overlaps=False, cut_off='max_lag',
            verbosity=self.verbosity)
        return array.T

    def _initial_order(self, precede, node):
        """Contemporaneous window nodes in increasing variable order, subject
        to the known orientations i --> j (i before j)."""
        n_before = {j: len(precede[j]) for j in range(self.N)}
        follow = {i: [j for j in range(self.N) if i in precede[j]]
                  for i in range(self.N)}
        ready = [j for j in range(self.N) if n_before[j] == 0]
        order = []
        while ready:
            i = min(ready)
            ready.remove(i)
            order.append(node(i, 0))
            for j in follow[i]:
                n_before[j] -= 1
                if n_before[j] == 0:
                    ready.append(j)
        return order

    def _better_mutation(self, v, order, trees, N):
        """Moves the contemporaneous node v to its best position among the
        last N (contemporaneous) nodes of order. Returns True if v was moved.

        Positions that contradict known orientations are excluded."""
        current = order[-N:]
        i = current.index(v)
        p = len(order)
        scores = np.zeros(N + 1)

        # Forward pass: score of v at each position and of its predecessors
        prefix = order[:p - N]
        score = 0
        for j, w in enumerate(current):
            scores[j] = trees[v].trace(prefix) + score
            if v != w:
                score += trees[w].trace(prefix)
                prefix.append(w)
        scores[N] = trees[v].trace(prefix) + score

        # Backward pass: add the scores of the successors of v
        prefix.append(v)
        score = 0
        for j in range(N - 1, -1, -1):
            w = current[j]
            if v != w:
                prefix.remove(w)
                score += trees[w].trace(prefix)
            scores[j] += score

        # Admissible positions: after the known parents of v and before its
        # known children
        lo = max([current.index(u) + 1 for u in self._precede[v]], default=0)
        hi = min([current.index(u) for u in self._follow[v]], default=N)
        best = hi
        for j in range(hi - 1, lo - 1, -1):
            if scores[j] > scores[best]:
                best = j

        if scores[i] + 1e-6 > scores[best]:
            return False
        order.remove(v)
        order.insert(p - N + best - int(best > i), v)
        return True

    def _optimize_order(self, order, trees, N, rng):
        """BOSS: moves every contemporaneous node to its best position until
        no move improves the score."""
        variables = order[-N:]
        while True:
            improved = False
            rng.shuffle(variables)
            for v in variables:
                improved |= self._better_mutation(v, order, trees, N)
            if not improved:
                break
        return order

    @staticmethod
    def _partial_correlation(R, x, y, Z):
        """Partial correlation of window columns x and y given columns Z,
        from the R factor of the QR decomposition of the standardized window."""
        rx, ry = R[:, x], R[:, y]
        if len(Z) > 0:
            A = R[:, sorted(Z)]
            rx = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
            ry = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
        denom = np.sqrt((rx @ rx) * (ry @ ry))
        if denom == 0.:
            return 0.
        return float(np.clip((rx @ ry) / denom, -1., 1.))

    def _print_parents(self):
        print("\n## TS-BOSS results\n")
        for j in range(self.N):
            print("    Variable %s has %d parent(s):"
                  % (self.var_names[j], len(self.all_parents[j])))
            for (i, tau) in self.all_parents[j]:
                print("        (%s % d)" % (self.var_names[i], tau))
        print("\n    Score: %.6g" % self.dag_score)
