"""Tigramite causal inference for time series."""

# Authors: Nicolas-Domenic Reiter, Jakob Runge
#
# License: GNU General Public License v3.0

import numpy as np
from scipy.stats import chi2


class FrequencyDomainEffects():
    r"""Frequency domain causal effects of linear processes on the process graph.

    Fits a structural vector autoregressive (SVAR) model by ordinary least
    squares (OLS) to given lag sets and estimates causal effects between whole
    processes in the frequency domain, together with their asymptotic
    uncertainty, following [FD1]_ and [FD2]_.

    Notes
    -----
    The SVAR process

    .. math:: X_j(t) = \eta_j(t) + \sum_{(i, k) \in L_j} \phi_{i,j}(k)\, X_i(t-k)

    with mutually and serially independent noise :math:`\eta_j` of variance
    :math:`\omega_j` has an equivalent representation on its *process graph*
    (where :math:`i \to j` iff :math:`\phi_{i,j}(k) \neq 0` for some
    :math:`k \geq 0` and :math:`i \neq j`) in which each process is driven by
    its parent processes through linear filters [FD1]_. With
    :math:`z = e^{-2\pi i \nu}` and the lag polynomials
    :math:`\varphi_{i,j}(z) = \sum_k \phi_{i,j}(k) z^k`, the frequency
    responses of these filters are the

    * link functions (direct transfer functions)
      :math:`h_{i,j}(z) = \varphi_{i,j}(z) / (1 - \varphi_{j,j}(z))`,
    * internal functions :math:`f_j(z) = 1 / (1 - \varphi_{j,j}(z))`; the
      internal dynamics of :math:`X_j` has spectral density
      :math:`\omega_j |f_j|^2`.

    The path function of a directed path
    :math:`\pi = (v_0 \to v_1 \to \dots \to v_r)` on the process graph is
    :math:`h^{(\pi)} = \prod_l h_{v_{l-1}, v_l}` (equal to one for the
    trivial path :math:`(v_0)`), and the *weighted* path function is
    :math:`g^{(\pi)} = f_{v_0} h^{(\pi)}`. On an acyclic process graph the sum
    of :math:`h^{(\pi)}` over all directed paths from :math:`v` to :math:`w`
    is the frequency domain total causal effect of :math:`v` on :math:`w`.
    Sums over subsets of paths quantify direct and mediated effects, and
    weighted path functions quantify the spectral contribution of a process
    to another one [FD2]_.

    Estimation and inference:

    * The coefficients of each process are estimated by OLS (with intercept)
      of :math:`X_j(t)` on the regressors given by its lag set :math:`L_j`
      (argument ``all_parents`` of :meth:`fit_model`). Effects are plug-in
      estimates.
    * Uncertainty is quantified by the delta method: the covariance of the
      real and imaginary parts of any (sum of) path function(s) is
      :math:`J \hat C J^\top`, where :math:`J` is the exact (analytical)
      Jacobian with respect to all SVAR coefficients and :math:`\hat C` is
      the block-diagonal OLS covariance estimate
      :math:`\hat\omega_j (Z_j^\top Z_j)^{-1}` (centred regressors
      :math:`Z_j`). The OLS estimators of different processes are
      asymptotically independent [FD2]_. The covariances returned are those of
      the estimators, i.e. the asymptotic covariance divided by the sample
      size.
    * Hypothesis tests are Wald tests (Eqs. 19-21 of [FD2]_), confidence
      intervals bound the modulus of an effect by the smallest and largest
      norm over the Wald confidence ellipsoid (Section 3.4 of [FD2]_). Both use
      the Moore-Penrose inverse of the covariance and its rank as degrees of
      freedom. The rank is below :math:`2m` (for :math:`m` complex
      quantities) at frequencies 0 and 0.5, where all functions are real,
      and if a quantity depends on a single coefficient only (assumption AL2
      of [FD2]_ is violated).

    Frequencies :math:`\nu` are given in cycles per time step,
    :math:`0 \leq \nu \leq 0.5` (0.5 is the Nyquist frequency), so that the
    period is :math:`1/\nu` time steps. The spectral density is defined as
    :math:`S(\nu) = \sum_k \Gamma(k) z^k` with
    :math:`\Gamma(k) = E[X(t) X(t-k)^\top]`, without a factor
    :math:`1/(2\pi)`.

    The class assumes a linear SVAR with correctly specified lag sets, i.e.
    every true lagged and contemporaneous parent must be included in
    :math:`L_j` (additional regressors are allowed but increase the
    variance). Contemporaneous links must form a DAG. Variables are not
    standardized; standardize the data beforehand if standardized effects
    are desired.

    Examples
    --------
    >>> import numpy as np
    >>> import tigramite.data_processing as pp
    >>> from tigramite.toymodels import structural_causal_processes as toys
    >>> from tigramite.frequency_domain_effects import FrequencyDomainEffects
    >>> def lin_f(x): return x
    >>> links = {0: [((0, -1), 0.5, lin_f)],
    ...          1: [((1, -1), 0.5, lin_f), ((0, -1), 0.6, lin_f)],
    ...          2: [((2, -1), 0.3, lin_f), ((1, -2), 0.5, lin_f),
    ...              ((0, -1), 0.4, lin_f)]}
    >>> data, _ = toys.structural_causal_process(links, T=1000, seed=7)
    >>> fde = FrequencyDomainEffects(pp.DataFrame(data))
    >>> _ = fde.fit_model(all_parents={0: [(0, -1), (0, -2)],
    ...                                1: [(1, -1), (1, -2), (0, -1), (0, -2)],
    ...                                2: [(2, -1), (2, -2), (1, -1), (1, -2),
    ...                                    (0, -1), (0, -2)]})
    >>> nu = np.linspace(0., 0.5, 51)
    >>> paths = fde.get_causal_paths(source=0, target=2)  # [[0, 2], [0, 1, 2]]
    >>> total = fde.get_path_functions(paths, nu, sum_paths=True)
    >>> stat, pval, dof = fde.get_wald_test(paths, nu, sum_paths=True)
    >>> lower, upper = fde.get_confidence_interval(paths, nu, sum_paths=True)

    References
    ----------
    .. [FD1] N.-D. Reiter, A. Gerhardus, J. Wahl, J. Runge: Causal inference on
             process graphs, Part I: The structural equation process
             representation. arXiv:2305.11561 (2024).
    .. [FD2] N.-D. Reiter, J. Wahl, G. C. Hegerl, J. Runge: Asymptotic
             uncertainty in the estimation of frequency domain causal effects
             for linear processes. arXiv:2406.18191 (2024).

    Parameters
    ----------
    dataframe : data object
        Tigramite dataframe object. It must have the attributes
        dataframe.values yielding a numpy array of shape (observations T,
        variables N) and optionally a mask of the same shape and a missing
        values flag. Multiple datasets (``analysis_mode='multiple'``) are
        pooled. Vector-valued variables are not supported.
    mask_type : {None, 'y','x','z','xy','xz','yz','xyz'}
        Masking mode passed to ``construct_array``, where the target process
        is ``Y`` (and the dummy ``X``) and its regressors are ``Z``. If None,
        the mask is not used.
    verbosity : int, optional (default: 0)
        Level of verbosity.

    Attributes
    ----------
    all_parents : dict
        Lag sets used in the fit, {j: [(i, -k), ...]}.
    process_parents : dict
        Parents of each process on the process graph, {j: [i, ...]}.
    coefficients : dict
        OLS coefficients, {j: {(i, -k): value}}.
    coefficient_covariance : dict
        Estimated covariance matrix of the OLS coefficients of process j, in
        the order of ``all_parents[j]``.
    noise_variances : array of shape (N,)
        Residual variances :math:`\hat\omega_j`.
    n_samples : dict
        Number of samples used to fit each process.
    phi : array of shape (tau_max + 1, N, N)
        Coefficient matrices, ``phi[k, j, i]`` is the coefficient of
        :math:`X_i(t-k)` in the equation of :math:`X_j(t)`.
    """

    def __init__(self, dataframe, mask_type=None, verbosity=0):
        for var, components in dataframe.vector_vars.items():
            if list(components) != [(var, 0)]:
                raise ValueError("FrequencyDomainEffects does not support "
                                 "vector-valued variables (vector_vars).")
        self.dataframe = dataframe
        self.N = dataframe.N
        self.mask_type = mask_type
        self.verbosity = verbosity
        self.all_parents = None
        self.process_parents = None
        self.coefficients = None
        self.coefficient_covariance = None
        self.noise_variances = None
        self.n_samples = None
        self.phi = None
        self.tau_max = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def _check_parents(self, all_parents):
        """Validate and normalize lag sets."""
        if set(all_parents.keys()) != set(range(self.N)):
            raise ValueError("all_parents must contain a (possibly empty) list "
                             "of parents for each of the N = %d processes."
                             % self.N)
        parents = {}
        for j in range(self.N):
            pa_j = []
            for par in all_parents[j]:
                i, lag = int(par[0]), int(par[1])
                if not (0 <= i < self.N):
                    raise ValueError("Parent %s of process %d is not a "
                                     "valid variable index." % (str(par), j))
                if lag > 0:
                    raise ValueError("Parent %s of process %d has a positive "
                                     "lag; lags must be <= 0." % (str(par), j))
                if i == j and lag == 0:
                    raise ValueError("Process %d cannot be its own "
                                     "contemporaneous parent." % j)
                if (i, lag) in pa_j:
                    raise ValueError("Parent %s of process %d is listed "
                                     "twice." % (str(par), j))
                pa_j.append((i, lag))
            parents[j] = pa_j
        # Contemporaneous links must be acyclic
        contemp = {j: [i for (i, lag) in parents[j] if lag == 0]
                   for j in range(self.N)}
        if self._has_cycle(contemp, range(self.N)):
            raise ValueError("Contemporaneous links in all_parents contain a "
                             "directed cycle.")
        return parents

    @staticmethod
    def _has_cycle(parents_of, nodes):
        """Return True if the directed graph {child: [parents]} restricted to
        nodes has a directed cycle (self-loops are ignored)."""
        nodes = set(nodes)
        children = {v: [] for v in nodes}
        for v in nodes:
            for u in parents_of[v]:
                if u in nodes and u != v:
                    children[u].append(v)
        state = {v: 0 for v in nodes}  # 0 new, 1 on stack, 2 done
        for root in nodes:
            if state[root]:
                continue
            stack = [(root, iter(children[root]))]
            state[root] = 1
            while stack:
                v, it = stack[-1]
                child = next(it, None)
                if child is None:
                    state[v] = 2
                    stack.pop()
                elif state[child] == 1:
                    return True
                elif state[child] == 0:
                    state[child] = 1
                    stack.append((child, iter(children[child])))
        return False

    def fit_model(self, all_parents, tau_max=None, cut_off='max_lag_or_tau_max'):
        """Fit the SVAR model by OLS.

        Parameters
        ----------
        all_parents : dict
            Lag sets :math:`L_j` of the form {0: [(0, -1), (3, 0), ...], 1:[],
            ...}, containing for every process all lagged and contemporaneous
            regressors (including its own lags, which determine the internal
            function). Must contain all true parents in the time series graph,
            e.g., the parents estimated with PCMCI or all lags up to a maximum
            lag of the parent processes on an assumed process graph. A key is
            required for each process.
        tau_max : int, optional (default: None)
            Maximum time lag, used for the sample cut-off. If None, the
            maximum lag in all_parents is used.
        cut_off : {'max_lag_or_tau_max', '2xtau_max', 'max_lag'}
            How many samples to cut off at the beginning, see
            ``DataFrame.construct_array``.

        Returns
        -------
        self : FrequencyDomainEffects
            The fitted instance.
        """
        parents = self._check_parents(all_parents)
        max_lag = max([abs(lag) for j in parents for (_, lag) in parents[j]],
                      default=0)
        if tau_max is None:
            tau_max = max_lag
        elif tau_max < max_lag:
            raise ValueError("tau_max = %d, but must be at least the maximum "
                             "lag %d in all_parents." % (tau_max, max_lag))

        coefficients = {}
        coeff_cov = {}
        noise_variances = np.zeros(self.N)
        n_samples = {}
        for j in range(self.N):
            Z = parents[j]
            array, xyz, (_, _, Zclean) = self.dataframe.construct_array(
                X=[(j, 0)], Y=[(j, 0)], Z=Z, tau_max=tau_max,
                mask_type=self.mask_type, return_cleaned_xyz=True,
                remove_overlaps=True, cut_off=cut_off,
                verbosity=self.verbosity)[:3]
            if list(Zclean) != list(Z):
                raise ValueError("Unexpected reordering of regressors of "
                                 "process %d." % j)
            array = np.asarray(array, dtype=np.float64)
            y = array[1]
            n = len(y)
            d = len(Z)
            if n <= d + 1:
                raise ValueError("Process %d: %d samples are not enough to fit "
                                 "%d coefficients and an intercept." % (j, n, d))
            yc = y - y.mean()
            if d > 0:
                Zc = (array[2:] - array[2:].mean(axis=1, keepdims=True)).T
                gram = Zc.T @ Zc
                if np.linalg.matrix_rank(gram) < d:
                    raise ValueError("Process %d: regressors are linearly "
                                     "dependent (singular design)." % j)
                beta = np.linalg.solve(gram, Zc.T @ yc)
                resid = yc - Zc @ beta
                gram_inv = np.linalg.inv(gram)
            else:
                beta = np.zeros(0)
                resid = yc
                gram_inv = np.zeros((0, 0))
            omega = resid @ resid / (n - d - 1)
            coefficients[j] = beta
            coeff_cov[j] = omega * gram_inv
            noise_variances[j] = omega
            n_samples[j] = n

        self.all_parents = parents
        self.tau_max = tau_max
        self.process_parents = {
            j: sorted(set(i for (i, _) in parents[j] if i != j))
            for j in range(self.N)}
        self._beta = coefficients
        self.coefficients = {j: {par: float(c) for par, c
                                 in zip(parents[j], coefficients[j])}
                             for j in range(self.N)}
        self.coefficient_covariance = coeff_cov
        self.noise_variances = noise_variances
        self.n_samples = n_samples
        phi = np.zeros((tau_max + 1, self.N, self.N))
        for j in range(self.N):
            for (i, lag), c in zip(parents[j], coefficients[j]):
                phi[-lag, j, i] = c
        self.phi = phi
        return self

    def _check_fitted(self):
        if self.all_parents is None:
            raise ValueError("Call fit_model() first.")

    # ------------------------------------------------------------------
    # Frequency functions and their gradients
    # ------------------------------------------------------------------

    @staticmethod
    def _get_z(frequencies):
        """Points z = exp(-2 pi i nu) on the unit circle."""
        nu = np.atleast_1d(np.asarray(frequencies, dtype=float))
        if nu.ndim != 1:
            raise ValueError("frequencies must be a scalar or a 1D array.")
        if np.any(nu < 0.) or np.any(nu > 0.5) or np.any(~np.isfinite(nu)):
            raise ValueError("frequencies must be in cycles per time step, "
                             "0 <= nu <= 0.5.")
        return np.exp(-2j * np.pi * nu)

    def _node_terms(self, j, z):
        """Lag polynomials of process j at z and the regressor powers.

        Returns zpow of shape (F, d_j) with z**k for each regressor (i, -k),
        a dict of lag polynomials {i: phi_ij(z)} and the internal function.
        """
        regs = self.all_parents[j]
        beta = self._beta[j]
        lags = np.array([-lag for (_, lag) in regs], dtype=float)
        zpow = z[:, None] ** lags[None, :] if len(regs) else \
            np.ones((len(z), 0), dtype=complex)
        poly = {}
        for i in set(i for (i, _) in regs):
            sel = np.array([ii == i for (ii, _) in regs])
            poly[i] = zpow[:, sel] @ beta[sel]
        denom = 1. - poly.get(j, np.zeros(len(z), dtype=complex))
        if np.any(denom == 0.):
            raise ValueError("Internal function of process %d has a pole "
                             "on the unit circle at a requested frequency." % j)
        return zpow, poly, 1. / denom

    def _factor(self, kind, i, j, z, cache):
        """Value and gradient (w.r.t. the coefficients of process j) of the
        factor h_{i,j} (kind 'h') or f_j (kind 'f')."""
        if j not in cache:
            cache[j] = self._node_terms(j, z)
        zpow, poly, f_j = cache[j]
        regs = self.all_parents[j]
        own = np.array([ii == j for (ii, _) in regs], dtype=float)
        if kind == 'f':
            value = f_j
            grad = zpow * own[None, :] * (f_j ** 2)[:, None]
        else:
            other = np.array([ii == i for (ii, _) in regs], dtype=float)
            value = poly.get(i, np.zeros(len(z), dtype=complex)) * f_j
            grad = zpow * (other[None, :] * f_j[:, None]
                           + own[None, :] * (value * f_j)[:, None])
        return value, grad

    def _check_path(self, path):
        path = [int(v) for v in path]
        if len(path) == 0:
            raise ValueError("A path must contain at least one node.")
        for v in path:
            if not (0 <= v < self.N):
                raise ValueError("Path %s contains an invalid process "
                                 "index." % str(path))
        for a, b in zip(path[:-1], path[1:]):
            if a not in self.process_parents[b]:
                raise ValueError("Path %s uses %d -> %d, which is not a link "
                                 "of the process graph." % (str(path), a, b))
        return path

    def _path_value_and_grad(self, path, z, weighted, cache):
        """Value (F,) and gradient {j: (F, d_j)} of a (weighted) path
        function, by the product rule."""
        path = self._check_path(path)
        factors = []
        if weighted:
            factors.append(('f', path[0], path[0]))
        for a, b in zip(path[:-1], path[1:]):
            factors.append(('h', a, b))
        F = len(z)
        if not factors:
            return np.ones(F, dtype=complex), {}
        vals, grads, nodes = [], [], []
        for kind, i, j in factors:
            val, grad = self._factor(kind, i, j, z, cache)
            vals.append(val)
            grads.append(grad)
            nodes.append(j)
        m = len(factors)
        prefix = [np.ones(F, dtype=complex)]
        for l in range(m):
            prefix.append(prefix[-1] * vals[l])
        suffix = [np.ones(F, dtype=complex)]
        for l in reversed(range(m)):
            suffix.insert(0, suffix[0] * vals[l])
        grad_total = {}
        for l in range(m):
            others = prefix[l] * suffix[l + 1]
            g = grads[l] * others[:, None]
            j = nodes[l]
            if j in grad_total:
                grad_total[j] = grad_total[j] + g
            else:
                grad_total[j] = g
        return prefix[-1], grad_total

    def _values_and_grads(self, paths, frequencies, weighted, sum_paths):
        self._check_fitted()
        z = self._get_z(frequencies)
        if len(paths) == 0:
            raise ValueError("paths must contain at least one path.")
        cache = {}
        values, grads = [], []
        for path in paths:
            val, grad = self._path_value_and_grad(path, z, weighted, cache)
            values.append(val)
            grads.append(grad)
        if sum_paths:
            total_val = np.sum(values, axis=0)
            total_grad = {}
            for grad in grads:
                for j, g in grad.items():
                    total_grad[j] = total_grad[j] + g if j in total_grad else g
            values, grads = [total_val], [total_grad]
        return np.array(values).T, grads

    def _covariance_from_grads(self, grads, F):
        m = len(grads)
        cov = np.zeros((F, 2 * m, 2 * m))
        for j in range(self.N):
            d_j = len(self.all_parents[j])
            if d_j == 0:
                continue
            J = np.zeros((F, 2 * m, d_j))
            used = False
            for q, grad in enumerate(grads):
                if j in grad:
                    J[:, 2 * q, :] = grad[j].real
                    J[:, 2 * q + 1, :] = grad[j].imag
                    used = True
            if used:
                cov += J @ self.coefficient_covariance[j] @ \
                    np.transpose(J, (0, 2, 1))
        return cov

    # ------------------------------------------------------------------
    # Public point estimates
    # ------------------------------------------------------------------

    def get_link_function(self, i, j, frequencies):
        r"""Return the estimated link function :math:`h_{i,j}`.

        Parameters
        ----------
        i : int
            Index of the cause process.
        j : int
            Index of the effect process, ``j != i``.
        frequencies : float or array-like
            Frequencies in cycles per time step, :math:`0 \leq \nu \leq 0.5`.

        Returns
        -------
        link_function : array of shape (n_frequencies,)
            Complex values of :math:`h_{i,j}(e^{-2\pi i\nu})`. Zero if
            :math:`i` is not a parent of :math:`j` on the process graph.
        """
        self._check_fitted()
        if i == j:
            raise ValueError("Use get_internal_function for i == j.")
        z = self._get_z(frequencies)
        val, _ = self._factor('h', i, j, z, {})
        return val

    def get_internal_function(self, j, frequencies):
        r"""Return the estimated internal function :math:`f_j`.

        Parameters
        ----------
        j : int
            Index of the process.
        frequencies : float or array-like
            Frequencies in cycles per time step, :math:`0 \leq \nu \leq 0.5`.

        Returns
        -------
        internal_function : array of shape (n_frequencies,)
            Complex values of :math:`f_j(e^{-2\pi i\nu})`.
        """
        self._check_fitted()
        z = self._get_z(frequencies)
        val, _ = self._factor('f', j, j, z, {})
        return val

    def get_path_functions(self, paths, frequencies, weighted=False,
                           sum_paths=False):
        r"""Return estimated (weighted) path functions.

        Parameters
        ----------
        paths : list of lists of int
            Directed paths on the process graph given as node sequences, e.g.
            ``[[0, 2], [0, 1, 2]]``. A single node ``[v]`` is the trivial
            path with path function one. Every consecutive pair must be a
            link of the process graph.
        frequencies : float or array-like
            Frequencies in cycles per time step, :math:`0 \leq \nu \leq 0.5`.
        weighted : bool, optional (default: False)
            If True, return weighted path functions
            :math:`g^{(\pi)} = f_{v_0} h^{(\pi)}`, i.e., multiplied by the
            internal function of the first node.
        sum_paths : bool, optional (default: False)
            If True, return the sum over all paths (e.g., the total effect if
            ``paths`` are all directed paths from cause to effect).

        Returns
        -------
        path_functions : array of shape (n_frequencies, n_paths) or (n_frequencies,)
            Complex path functions; the sum if ``sum_paths=True``.
        """
        values, _ = self._values_and_grads(paths, frequencies, weighted,
                                           sum_paths)
        return values[:, 0] if sum_paths else values

    def get_path_functions_covariance(self, paths, frequencies, weighted=False,
                                      sum_paths=False):
        r"""Return the estimated covariance of path function estimators.

        Delta-method covariance of the real and imaginary parts, i.e. the
        asymptotic covariance of Propositions 1-4 of [FD2]_ divided by the
        sample size and evaluated at the estimates.

        Parameters
        ----------
        paths : list of lists of int
            Directed paths on the process graph given as node sequences, see
            :meth:`get_path_functions`.
        frequencies : float or array-like
            Frequencies in cycles per time step, :math:`0 \leq \nu \leq 0.5`.
        weighted : bool, optional (default: False)
            Whether to use weighted path functions.
        sum_paths : bool, optional (default: False)
            If True, the covariance of the sum over all paths.

        Returns
        -------
        covariance : array of shape (n_frequencies, 2 m, 2 m)
            Covariance of :math:`(\mathrm{Re}\,q_1, \mathrm{Im}\,q_1, \dots,
            \mathrm{Re}\,q_m, \mathrm{Im}\,q_m)`, where :math:`m` is the
            number of paths, or 1 if ``sum_paths=True``.
        """
        values, grads = self._values_and_grads(paths, frequencies, weighted,
                                               sum_paths)
        return self._covariance_from_grads(grads, values.shape[0])

    def _stacked(self, paths, frequencies, weighted, sum_paths):
        values, grads = self._values_and_grads(paths, frequencies, weighted,
                                               sum_paths)
        F, m = values.shape
        x = np.empty((F, 2 * m))
        x[:, 0::2] = values.real
        x[:, 1::2] = values.imag
        cov = self._covariance_from_grads(grads, F)
        return x, cov

    @staticmethod
    def _eig_psd(cov):
        """Eigen-decomposition of a symmetric PSD matrix with numerical rank."""
        cov = 0.5 * (cov + cov.T)
        lam, U = np.linalg.eigh(cov)
        lam_max = lam.max() if lam.size else 0.
        if lam_max <= 0.:
            return np.zeros(0), np.zeros((cov.shape[0], 0))
        keep = lam > lam_max * 1e-10
        return lam[keep], U[:, keep]

    def get_wald_test(self, paths, frequencies, weighted=False, sum_paths=False):
        r"""Wald test of the null hypothesis that the path functions vanish.

        With ``sum_paths=False`` the joint null hypothesis is that all path
        functions in ``paths`` are zero (Eq. 20 of [FD2]_; for a single path
        Eq. 19). With ``sum_paths=True`` the null hypothesis is that their sum
        is zero (Eq. 21, e.g., no total effect).

        The degrees of freedom are the numerical rank of the estimated
        covariance, and the chi-square distribution requires that the
        asymptotic covariance has this rank under the null hypothesis. This
        does not hold if a gradient vanishes under the null hypothesis. For
        a link with a single lagged coefficient b and a single own lag of the
        target the statistic equals :math:`t_b^2 / (1 - \rho^2)`, with the
        t-statistic of b and the correlation :math:`\rho` between the
        estimates of b and of the own-lag coefficient, and is compared with
        :math:`\chi^2(2)`. This distribution does not apply here, and the
        test can reject a true null hypothesis too rarely or too often: in
        numerical experiments it rejected too rarely for uncorrelated
        regressors and too often for strongly correlated ones. For a path
        with several links of which one is absent it rejected too rarely.
        With two or more lagged coefficients per link the level was kept.

        Parameters
        ----------
        paths : list of lists of int
            Directed paths on the process graph given as node sequences, see
            :meth:`get_path_functions`.
        frequencies : float or array-like
            Frequencies in cycles per time step, :math:`0 \leq \nu \leq 0.5`.
        weighted : bool, optional (default: False)
            Whether to test weighted path functions.
        sum_paths : bool, optional (default: False)
            Whether to test the sum over all paths.

        Returns
        -------
        statistic : array of shape (n_frequencies,)
            Wald statistic :math:`x^\top \hat\Sigma^{+} x`.
        pvalue : array of shape (n_frequencies,)
            Asymptotic p-value from the :math:`\chi^2(\mathrm{dof})`
            distribution. NaN where the covariance vanishes.
        dof : array of shape (n_frequencies,)
            Degrees of freedom, the rank of the covariance (generically
            :math:`2m`).
        """
        x, cov = self._stacked(paths, frequencies, weighted, sum_paths)
        F = x.shape[0]
        statistic = np.full(F, np.nan)
        pvalue = np.full(F, np.nan)
        dof = np.zeros(F, dtype=int)
        for k in range(F):
            lam, U = self._eig_psd(cov[k])
            dof[k] = len(lam)
            if dof[k] == 0:
                continue
            a = U.T @ x[k]
            statistic[k] = np.sum(a ** 2 / lam)
            pvalue[k] = chi2.sf(statistic[k], df=dof[k])
        return statistic, pvalue, dof

    @staticmethod
    def _norm_range_on_ellipsoid(a, lam, gamma):
        r"""Smallest and largest Euclidean norm of a + y over the ellipsoid
        {y : sum_i y_i^2 / lam_i <= gamma} (all lam_i > 0).

        Both problems are trust-region subproblems; the Lagrange multiplier
        solves a monotone secular equation, found by bisection.
        """
        a = np.asarray(a, dtype=float)
        lam = np.asarray(lam, dtype=float)

        def bisect(fun, lo, hi):
            # fun decreasing on (lo, hi); fun(lo) > 0 > fun(hi)
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if fun(mid) > 0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo <= 1e-14 * hi:
                    break
            return 0.5 * (lo + hi)

        # Minimum: y = -a lam / (lam + tau), tau >= 0
        if np.sum(a ** 2 / lam) <= gamma:
            dmin = 0.
        else:
            def cons_min(tau):
                return np.sum(a ** 2 * lam / (lam + tau) ** 2) - gamma
            hi = 1.
            while cons_min(hi) > 0:
                hi *= 2.
            tau = bisect(cons_min, 0., hi)
            dmin = np.sqrt(np.sum((a * tau / (lam + tau)) ** 2))

        # Maximum: y = a lam / (tau - lam), tau >= lam_max
        lam_max = lam.max()
        top = lam >= lam_max * (1. - 1e-12)
        rest = ~top

        def cons_max(tau):
            return np.sum(a ** 2 * lam / (tau - lam) ** 2) - gamma

        a_top = np.sum(a[top] ** 2)
        hard = a_top <= 1e-30 * max(1., np.sum(a ** 2)) and (
            np.sum(a[rest] ** 2 * lam[rest] / (lam_max - lam[rest]) ** 2)
            <= gamma)
        if hard:
            # Hard case: multiplier equals lam_max, remaining budget goes into
            # the top eigenspace, orthogonal to a.
            y_rest = a[rest] * lam[rest] / (lam_max - lam[rest])
            used = np.sum(y_rest ** 2 / lam[rest])
            dmax2 = (np.sum((a[rest] + y_rest) ** 2)
                     + lam_max * max(gamma - used, 0.))
            dmax = np.sqrt(dmax2)
        else:
            lo = lam_max
            hi = lam_max + max(lam_max, 1e-300)
            while cons_max(hi) > 0:
                hi = lam_max + 2. * (hi - lam_max)
            # cons_max -> +inf as tau -> lam_max from above
            tau = bisect(cons_max, lo, hi)
            dmax = np.sqrt(np.sum((a * tau / (tau - lam)) ** 2))
        return dmin, dmax

    def get_confidence_interval(self, paths, frequencies, conf_lev=0.95,
                                weighted=False, sum_paths=False, squared=False):
        r"""Confidence interval for the modulus of path functions.

        Following Section 3.4 of [FD2]_, the interval is given by the smallest
        and largest norm over the Wald confidence ellipsoid of the stacked
        real and imaginary parts. It covers the modulus with asymptotic
        probability at least ``conf_lev``. For a single path or
        ``sum_paths=True`` it bounds the modulus :math:`|q|`; for several
        paths with ``sum_paths=False`` it bounds the Euclidean norm
        :math:`(\sum_\pi |q_\pi|^2)^{1/2}` of the stacked vector.

        Parameters
        ----------
        paths : list of lists of int
            Directed paths on the process graph given as node sequences, see
            :meth:`get_path_functions`.
        frequencies : float or array-like
            Frequencies in cycles per time step, :math:`0 \leq \nu \leq 0.5`.
        conf_lev : float, optional (default: 0.95)
            Confidence level.
        weighted : bool, optional (default: False)
            Whether to use weighted path functions.
        sum_paths : bool, optional (default: False)
            Whether to use the sum over all paths.
        squared : bool, optional (default: False)
            If True, return the interval for the squared modulus (e.g., for
            spectral contributions :math:`|g|^2`).

        Returns
        -------
        confidence_interval : array of shape (2, n_frequencies)
            Lower and upper bounds.
        """
        if not 0. < conf_lev < 1.:
            raise ValueError("conf_lev must be in (0, 1).")
        x, cov = self._stacked(paths, frequencies, weighted, sum_paths)
        F = x.shape[0]
        interval = np.empty((2, F))
        for k in range(F):
            lam, U = self._eig_psd(cov[k])
            if len(lam) == 0:
                interval[:, k] = np.linalg.norm(x[k])
                continue
            a = U.T @ x[k]
            perp2 = max(np.sum(x[k] ** 2) - np.sum(a ** 2), 0.)
            gamma = chi2.ppf(conf_lev, df=len(lam))
            dmin, dmax = self._norm_range_on_ellipsoid(a, lam, gamma)
            interval[0, k] = np.sqrt(perp2 + dmin ** 2)
            interval[1, k] = np.sqrt(perp2 + dmax ** 2)
        if squared:
            interval = interval ** 2
        return interval

    # ------------------------------------------------------------------
    # Graph helpers and spectral quantities
    # ------------------------------------------------------------------

    def _reachable(self, start, forward):
        children = {v: [] for v in range(self.N)}
        for j in range(self.N):
            for i in self.process_parents[j]:
                children[i].append(j)
        nbrs = children if forward else self.process_parents
        seen = {start}
        stack = [start]
        while stack:
            v = stack.pop()
            for w in nbrs[v]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        return seen

    def get_causal_paths(self, source, target):
        """Return all directed paths from source to target on the process graph.

        The sum of their path functions is the total causal effect of source
        on target. Raises a ValueError if a directed cycle of the process
        graph lies on a route from source to target, since the total effect
        is then not a finite sum of path functions.

        Parameters
        ----------
        source : int
            Index of the cause process.
        target : int
            Index of the effect process. If ``target == source`` the trivial
            path ``[[source]]`` is returned.

        Returns
        -------
        paths : list of lists of int
            Directed paths as node sequences.
        """
        self._check_fitted()
        relevant = self._reachable(source, True) & self._reachable(target, False)
        if self._has_cycle(self.process_parents, relevant):
            raise ValueError("The process graph has a directed cycle on a "
                             "route from %d to %d; the total effect is not a "
                             "finite sum of path functions." % (source, target))
        if source == target:
            return [[source]]
        paths = []
        stack = [(source, [source])]
        while stack:
            v, path = stack.pop()
            for w in range(self.N):
                if v in self.process_parents[w] and w in relevant:
                    if w == target:
                        paths.append(path + [w])
                    elif w not in path:
                        stack.append((w, path + [w]))
        return sorted(paths, key=lambda p: (len(p), p))

    def get_contribution_paths(self, origin, paths):
        r"""Return the paths :math:`\Pi_u = P(u, v) + \Pi` of the spectral
        contribution of ``origin`` :math:`u` via :math:`v` along :math:`\Pi`.

        Parameters
        ----------
        origin : int
            Index of the process :math:`u` whose internal dynamics is
            propagated.
        paths : list of lists of int
            Paths :math:`\Pi` from a common start node :math:`v` to a common
            end node :math:`w`.

        Returns
        -------
        contribution_paths : list of lists of int
            Concatenations of every directed path from ``origin`` to
            :math:`v` with every path in ``paths``. Empty if ``origin`` is not
            an ancestor of :math:`v`. Use them with ``weighted=True`` and
            ``sum_paths=True`` in the inference methods to quantify the
            uncertainty of :math:`g^{\Pi_u}`.
        """
        starts = set(int(p[0]) for p in paths)
        ends = set(int(p[-1]) for p in paths)
        if len(starts) != 1 or len(ends) != 1:
            raise ValueError("All paths must have the same start and end node.")
        v = starts.pop()
        result = []
        for p1 in self.get_causal_paths(origin, v):
            for p2 in paths:
                result.append(list(p1) + [int(n) for n in p2[1:]])
        return result

    def get_spectral_density(self, frequencies):
        r"""Return the spectral density matrix implied by the fitted SVAR.

        :math:`S(\nu) = B(z)^{-1} \Omega B(z)^{-H}` with
        :math:`B(z) = I - \sum_k \Phi_k z^k` (including contemporaneous
        coefficients) and :math:`\Omega = \mathrm{diag}(\hat\omega)`.

        Parameters
        ----------
        frequencies : float or array-like
            Frequencies in cycles per time step, :math:`0 \leq \nu \leq 0.5`.

        Returns
        -------
        spectral_density : array of shape (n_frequencies, N, N)
            Hermitian spectral density matrices,
            :math:`S(\nu) = \sum_k \Gamma(k) z^k`.
        """
        self._check_fitted()
        z = self._get_z(frequencies)
        F = len(z)
        S = np.empty((F, self.N, self.N), dtype=complex)
        Omega = np.diag(self.noise_variances)
        for k in range(F):
            B = np.eye(self.N, dtype=complex)
            for lag in range(self.phi.shape[0]):
                B -= self.phi[lag] * z[k] ** lag
            Binv = np.linalg.inv(B)
            S[k] = Binv @ Omega @ Binv.conj().T
        return S

    def get_spectral_contribution(self, paths, frequencies, origin=None):
        r"""Return the spectral contribution along a set of paths.

        For paths :math:`\Pi` from :math:`v` to :math:`w`, returns
        :math:`\mathcal S^\Pi = |h^\Pi|^2 \mathcal S_v`, the part of the
        spectral density of :math:`w` that is transmitted from :math:`v`
        along :math:`\Pi` (Section 3.3 of [FD2]_). If ``origin`` :math:`u` is
        given, returns :math:`\omega_u |g^{\Pi_u}|^2` with
        :math:`\Pi_u = P(u, v) + \Pi`, the part that originates from the
        internal dynamics of :math:`u`; on an acyclic process graph these
        terms sum over the ancestors :math:`u` of :math:`v` to
        :math:`\mathcal S^\Pi` (Eq. 15 of [FD2]_).

        Parameters
        ----------
        paths : list of lists of int
            Paths from a common start node :math:`v` to a common end node
            :math:`w`.
        frequencies : float or array-like
            Frequencies in cycles per time step, :math:`0 \leq \nu \leq 0.5`.
        origin : int, optional (default: None)
            Process :math:`u` whose contribution is returned.

        Returns
        -------
        spectral_contribution : array of shape (n_frequencies,)
            Real, non-negative spectral contribution.
        """
        self._check_fitted()
        starts = set(int(p[0]) for p in paths)
        ends = set(int(p[-1]) for p in paths)
        if len(starts) != 1 or len(ends) != 1:
            raise ValueError("All paths must have the same start and end node.")
        v = next(iter(starts))
        if origin is None:
            h = self.get_path_functions(paths, frequencies, sum_paths=True)
            S = self.get_spectral_density(frequencies)
            return np.abs(h) ** 2 * S[:, v, v].real
        contribution_paths = self.get_contribution_paths(origin, paths)
        F = len(self._get_z(frequencies))
        if not contribution_paths:
            return np.zeros(F)
        g = self.get_path_functions(contribution_paths, frequencies,
                                    weighted=True, sum_paths=True)
        return self.noise_variances[origin] * np.abs(g) ** 2
