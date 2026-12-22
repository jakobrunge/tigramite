"""Tigramite causal discovery for time series."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

from __future__ import print_function
import warnings
import numpy as np
from tigramite._link_utils import reverse_link, get_minmax_lag
from tigramite.graphs import Graphs
from tigramite.time_series_graph_projection import (
    _ts_dag_from_links, project_to_tsg_admg_array)

from scipy import linalg as scipy_linalg

from collections import OrderedDict


class OracleCI:
    r"""Oracle of conditional independence test X _|_ Y | Z given a graph.

    Class around link_coeff causal ground truth. X _|_ Y | Z is based on
    assessing whether X and Y are d-separated given Z in the graph.

    Class can be used just like a Tigramite conditional independence class
    (e.g., ParCorr). The main use is for unit testing of PCMCI methods.

    Parameters
    ----------
    graph : array of shape [N, N, tau_max+1]
        Causal graph.
    links : dict
        Dictionary of form {0:[(0, -1), ...], 1:[...], ...}.
        Alternatively can also digest {0: [((0, -1), coeff, func)], ...}.
    observed_vars : None or list, optional (default: None)
        Subset of keys in links defining which variables are
        observed. If None, then all variables are observed.
    tau_max : int or None, optional (default: None)
        Maximum time lag of the attribute ``graph`` (must not be smaller
        than the maximum lag of the links) and, times two, the default of
        max_condition_lag. If None, the maximum lag of the links is used.
    max_condition_lag : int or None, optional (default: None)
        Length of the time window [t - max_condition_lag, t] of the finite
        graph that is built at initialisation and on which d-separation is
        evaluated exactly. If None, 2 * tau_max. It does not restrict the
        queries: for a query with a larger lag the exact finite graph of
        the window that contains the query is built on first use and kept.
        Queries inside the window are answered on the graph built at
        initialisation, so a larger value only pays off if most queries
        are deeper.
    noise_variances : None or array-like, optional (default: None)
        Variances of the independent noise terms of the linear-Gaussian SVAR
        process implied by coefficient-format ``links`` with linear
        functions. If such links are supplied (with unit noise variances if
        None), OracleCI additionally returns a *population* test-statistic
        value; see ``measure_type``. Raises an error if given with other
        links.
    measure_type : {'cmi', 'parcorr'}, optional (default: 'cmi')
        Which population statistic ``run_test`` / ``get_measure`` /
        ``get_dependence_measure`` return when the population version is
        active: 'cmi' for the Gaussian conditional mutual information
        I(X;Y|Z), 'parcorr' for the signed partial correlation rho(X;Y|Z)
        (for multivariate X and/or Y the partial correlation of maximum
        absolute value, keeping its sign, matching ParCorrMult's 'max_corr').
        The p-value always stays the 0/1 d-separation result.
    expand_vector_vars : bool, optional (default: False)
        Whether X, Y, Z are expanded into the components of vector-valued
        variables of a dataframe passed to set_dataframe.
    verbosity : int, optional (default: 0)
        Level of verbosity.
    """

    # documentation
    @property
    def measure(self):
        """
        Concrete property to return the measure of the independence test
        """
        return self._measure

    def __init__(self,
                 links=None,
                 observed_vars=None,
                 graph=None,
                 tau_max=None,
                 verbosity=0,
                 max_condition_lag=None,
                 noise_variances=None,
                 measure_type='cmi',
                 expand_vector_vars=False):

        self.tau_max = tau_max

        if links is None:
            if graph is None:
                raise ValueError("Either links or graph must be specified!")
            else:
                # Get canonical DAG from graph, potentially interpreted as MAG
                # self.tau_max = graph.shape[2]
                (links,
                 observed_vars) = self.get_links_from_graph(graph)


        self.verbosity = verbosity
        self._measure = 'oracle_ci'
        self.confidence = None
        # Attributes of CondIndTest read by the causal discovery classes:
        # p-values are 0 (dependent) or 1 (independent) and are thresholded
        # like analytic p-values
        self.significance = 'analytic'
        self.two_sided = False
        self.recycle_residuals = False
        self.links = links
        self.N = len(links)
        # self.tau_max = self._get_minmax_lag(self.links)

        # Initialize already computed dsepsets of X, Y, Z
        self.dsepsets = {}

        # Initialize observed vars
        self.observed_vars = observed_vars
        if self.observed_vars is None:
            self.observed_vars = range(self.N)
        else:
            self.observed_vars = [int(var) for var in self.observed_vars]
            if not set(self.observed_vars).issubset(set(range(self.N))):
                raise ValueError("observed_vars must be subset of range(N).")
            if self.observed_vars != sorted(self.observed_vars):
                raise ValueError("observed_vars must be ordered.")
            if len(self.observed_vars) != len(set(self.observed_vars)):
                raise ValueError("observed_vars must not contain duplicates.")

        # selection variables and MAG support removed (unused).

        self.graph = self.get_graph_from_links(tau_max=tau_max)

        # Exact finite projection for d-separation (Gerhardus et al.,
        # arXiv:2310.05526). Instead of bounding the stationary-graph search by
        # a heuristic max_lag, project the infinite graph ONCE to a finite
        # marginal ts-ADMG on a window that contains all conditioning vertices,
        # on which d-separation is exact. The bidirected edges (out-of-window
        # confounders) come from an exact common-ancestor search by boolean VAR
        # reachability (time_series_graph_projection.VARReachability), so no
        # search-lag heuristic is needed.
        self.max_condition_lag = max_condition_lag
        _, _maxlag_links = self._get_minmax_lag(self.links)
        _tau_max = _maxlag_links if tau_max is None else tau_max
        if self.max_condition_lag is None:
            # Default window: 2 * tau_max. E.g. PCMCI+ conditions on parents of
            # lag-tau_max variables, reaching 2 * tau_max. Other algorithms may
            # pass a different value.
            self.max_condition_lag = 2 * _tau_max
        # The finite graphs are kept by window length. The one of the window
        # max_condition_lag is built here and answers all queries inside this
        # window; a deeper query is answered on the graph of the window that
        # just contains it, see _get_finite_dsep_graphs.
        self._finite_dsep_graphs_by_window = {}
        self._finite_dsep_graphs = self._get_finite_dsep_graphs(
            self.max_condition_lag)
        self._finite_obs_index = {v: k for k, v
                                  in enumerate(self.observed_vars)}

        self.ci_results = {}

        # Population (linear SVAR) test statistic machinery. Activated if
        # links are supplied in coefficient format with linear functions.
        if measure_type not in ('parcorr', 'cmi'):
            raise ValueError("measure_type must be 'parcorr' or 'cmi'.")
        self.measure_type = measure_type
        self._population_vals = {}
        self.population_version = self._setup_population(noise_variances)

        # Optional dataframe, only used to expand vector-valued variables. The
        # links supplied to OracleCI define the *micro* SCM; if the dataframe
        # uses vector_vars and expand_vector_vars is set, the (macro) X, Y, Z
        # requested by causal discovery algorithms are expanded into their
        # micro components via the dataframe's construct_array before
        # d-separation is evaluated.
        self.expand_vector_vars = expand_vector_vars
        self.dataframe = None

    def _ts_dag_for_projection(self):
        """Build a TsADMG (directed SCM skeleton) from self.links for the
        projection. Non-observed variables are kept and marginalised by the
        projection via observed_vars."""
        return _ts_dag_from_links(
            {j: self.links.get(j, []) for j in range(self.N)})

    def _get_finite_dsep_graphs(self, p):
        """Returns the finite marginal ts-ADMG of the observed variables on
        the window [t-p, t] as a Graphs object, on which d-separation of
        vertices inside the window is exact. It is built on first use and
        kept.

        Parameters
        ----------
        p : int
            Window length.

        Returns
        -------
        graphs : Graphs
            Graphs object of type 'tsg_admg' with tau_max = p.
        """
        p = int(p)
        if p not in self._finite_dsep_graphs_by_window:
            tsg = project_to_tsg_admg_array(
                self._ts_dag_for_projection(), p=p,
                observed_vars=list(self.observed_vars))
            self._finite_dsep_graphs_by_window[p] = Graphs(
                graph=tsg, graph_type='tsg_admg', tau_max=p, verbosity=0)
        return self._finite_dsep_graphs_by_window[p]

    def set_dataframe(self, dataframe):
        """Store dataframe for optional vector-variable expansion.

        OracleCI itself operates on the micro SCM defined by ``links``. When a
        dataframe with vector-valued variables (``vector_vars``) is set AND the
        instance was created with ``expand_vector_vars=True``, the macro-level
        X, Y, Z passed by causal discovery algorithms are expanded into their
        micro components using the dataframe's ``construct_array`` (with
        ``return_cleaned_xyz=True``), so that d-separation refers to the
        underlying micro SCM. Otherwise this just stores the dataframe and the
        previous behavior is retained.

        Parameters
        ----------
        dataframe : data object
            Tigramite dataframe object. Only ``construct_array``,
            ``vector_vars``, and ``has_vector_data`` are used here.
        """
        self.dataframe = dataframe

    def _expand_vector_vars(self, X, Y, Z, tau_max=0):
        """Expand macro X, Y, Z into micro SCM nodes via the dataframe.

        If a dataframe with vector-valued variables has been set and
        ``expand_vector_vars`` is True, the macro nodes X, Y, Z (indexed in the
        dataframe's macro variable space, which equals OracleCI's
        ``observed_vars`` space) are expanded into their micro components using
        ``dataframe.construct_array`` with ``return_cleaned_xyz=True``. The
        cleaned micro nodes (positions in ``observed_vars``) are then translated
        into the micro SCM space via ``observed_vars``.

        Otherwise X, Y, Z are simply translated from ``observed_vars`` space to
        SCM space, reproducing the previous behavior. In particular, J-PCMCI+
        uses ``vector_vars`` only as a data-construction device (one-hot dummy
        expansion) while keeping its OracleCI links at the macro level, and does
        not set ``expand_vector_vars``; its behavior is therefore unchanged.

        Parameters
        ----------
        X, Y, Z : list of tuples
            Macro nodes [(var, -lag), ...], with var in the observed_vars /
            macro variable space.
        tau_max : int, optional (default: 0)
            Passed through to construct_array; does not affect which micro
            nodes are produced, only sample cut-off (irrelevant to the oracle).

        Returns
        -------
        X, Y, Z : tuple of lists
            Micro nodes translated into the micro SCM space.
        """
        # Expansion is opt-in via the expand_vector_vars constructor flag, which
        # declares that OracleCI's links describe the *micro* SCM. It applies
        # only when a dataframe with vector variables has also been set. This is
        # an explicit declaration rather than an inference from variable counts,
        # so that callers using vector_vars for other purposes (e.g. J-PCMCI+'s
        # macro-level dummy expansion) are never silently affected.
        use_vector = (self.expand_vector_vars
                      and self.dataframe is not None
                      and getattr(self.dataframe, 'has_vector_data', False))

        if use_vector:
            # construct_array expands via vector_vars, deduplicates, removes
            # overlaps and returns cleaned micro X, Y, Z in observed-position
            # space.
            _, _, (X, Y, Z), _ = self.dataframe.construct_array(
                X=X, Y=Y, Z=Z, tau_max=tau_max,
                return_cleaned_xyz=True,
                do_checks=True,
                remove_overlaps=True,
                cut_off='2xtau_max',
                verbosity=self.verbosity)

        # Translate from observed_vars / micro-data index to micro SCM index.
        X = [(self.observed_vars[x[0]], x[1]) for x in X]
        Y = [(self.observed_vars[y[0]], y[1]) for y in Y]
        Z = [(self.observed_vars[z[0]], z[1]) for z in Z]

        return X, Y, Z

    def _check_XYZ(self, X, Y, Z):
        """Checks variables X, Y, Z.

        Parameters
        ----------
        X, Y, Z : list of tuples
            For a dependence measure I(X;Y|Z), Y is of the form [(varY, 0)],
            where var specifies the variable index. X typically is of the form
            [(varX, -tau)] with tau denoting the time lag and Z can be
            multivariate [(var1, -lag), (var2, -lag), ...] .

        Returns
        -------
        X, Y, Z : tuple
            Cleaned X, Y, Z.
        """
        # Get the length in time and the number of nodes
        N = self.N

        # Remove duplicates in X, Y, Z
        X = list(OrderedDict.fromkeys(X))
        Y = list(OrderedDict.fromkeys(Y))
        Z = list(OrderedDict.fromkeys(Z))

        # If a node in Z occurs already in X or Y, remove it from Z
        Z = [node for node in Z if (node not in X) and (node not in Y)]

        # Check that all lags are non-positive and indices are in [0,N-1]
        XYZ = X + Y + Z
        dim = len(XYZ)
        # Ensure that XYZ makes sense
        if np.array(XYZ).shape != (dim, 2):
            raise ValueError("X, Y, Z must be lists of tuples in format"
                             " [(var, -lag),...], e.g., [(2, -2), (1, 0), ...]")
        if np.any(np.array(XYZ)[:, 1] > 0):
            raise ValueError("nodes are %s, " % str(XYZ) +
                             "but all lags must be non-positive")
        if (np.any(np.array(XYZ)[:, 0] >= N)
                or np.any(np.array(XYZ)[:, 0] < 0)):
            raise ValueError("var indices %s," % str(np.array(XYZ)[:, 0]) +
                             " but must be in [0, %d]" % (N - 1))
        if np.all(np.array(Y)[:, 1] != 0):
            raise ValueError("Y-nodes are %s, " % str(Y) +
                             "but one of the Y-nodes must have zero lag")

        return (X, Y, Z)

    def _is_dsep(self, X, Y, Z):
        """Returns whether X and Y are d-separated given Z in the graph.

        X, Y, Z are of the form (var, lag) for lag <= 0. D-separation is
        evaluated EXACTLY on the finite marginal ts-ADMG of Gerhardus et al.
        (arXiv:2310.05526), whose common-ancestor queries are answered by
        boolean VAR reachability. The graph of the window max_condition_lag is
        built once at initialisation. If a vertex of the query has a larger
        lag, the graph of the window that just contains the query is used
        (built on first use). Out-of-window confounders are encoded as
        bidirected edges, so no time-lag truncation heuristic is used.

        Parameters
        ----------
        X, Y, Z : list of tuples
            List of variables chosen for current independence test.

        Returns
        -------
        dseparated : bool
            True if X and Y are d-separated given Z in the graph.
        """


        if self.verbosity > 0:
            print("Testing X=%s d-sep Y=%s given Z=%s in TSG" %(X, Y, Z))

        if Z is None:
            Z = []

        # Exact finite-graph d-separation on the finite marginal ts-ADMG
        # (Gerhardus et al., arXiv:2310.05526; common ancestors by boolean VAR
        # reachability). The projected finite ts-ADMG encodes out-of-window
        # confounders as bidirected edges, and
        # graphs.Graphs._check_path m-separates on it exactly -- no max_lag
        # heuristic. The projection of the window max_condition_lag is built
        # at init. A query/condition vertex deeper than that is not a vertex
        # of this finite graph; such a query is answered, equally exactly, on
        # the finite graph of the window that just contains it. (A larger
        # window makes every query slower, so queries inside the initial
        # window keep using the initial graph.)
        idx = self._finite_obs_index

        def _map(lst):
            out = []
            for (v, lag) in lst:
                if v not in idx:
                    raise ValueError("variable %r is not observed" % (v,))
                out.append((idx[v], lag))
            return out

        Xm, Ym, Zm = _map(X), _map(Y), _map(Z)
        deepest = max(abs(int(lag)) for (_, lag) in Xm + Ym + Zm)
        if deepest > self._finite_dsep_graphs.tau_max:
            graphs = self._get_finite_dsep_graphs(deepest)
        else:
            graphs = self._finite_dsep_graphs
        open_path = graphs._check_path(
            start=Xm, end=Ym, conditions=Zm, path_type='any')
        return (not open_path)

    def run_test(self, X, Y, Z=None, tau_max=0, cut_off='2xtau_max', alpha_or_thres=None,
                 verbosity=0):
        """Perform oracle conditional independence test.

        Calls the d-separation function.

        Parameters
        ----------
        X, Y, Z : list of tuples
            X,Y,Z are of the form [(var, -tau)], where var specifies the
            variable index in the observed_vars and tau the time lag.
        tau_max : int, optional (default: 0)
            Not used here.
        cut_off : {'2xtau_max', 'max_lag', 'max_lag_or_tau_max'}
            Not used here.
        alpha_or_thres : float
            Its value is not used. If given, run_test also returns the test
            decision dependent=True/False.
        verbosity : int, optional (default: 0)
            Level of verbosity.

        Returns
        -------
        val, pval, [dependent] : Tuple of floats and bool
            The test statistic value and the p-value (0 or 1). If
            alpha_or_thres is given, also the test decision.
        """

        if Z is None:
            Z = []

        # Expand vector variables (if a vectorizing dataframe is set and
        # expand_vector_vars is enabled) and translate from observed_vars index
        # to the micro SCM variable space.
        X, Y, Z = self._expand_vector_vars(X, Y, Z, tau_max=tau_max)

        # Get the array to test on
        X, Y, Z = self._check_XYZ(X, Y, Z)

        if not str((X, Y, Z)) in self.dsepsets:
            self.dsepsets[str((X, Y, Z))] = self._is_dsep(X, Y, Z)

        if self.dsepsets[str((X, Y, Z))]:
            pval = 1.
            dependent = False
        else:
            pval = 0.
            dependent = True

        if self.population_version:
            if not str((X, Y, Z)) in self._population_vals:
                self._population_vals[str((X, Y, Z))] = \
                    self._population_value(X, Y, Z)
            val = self._population_vals[str((X, Y, Z))]
        else:
            val = 0. if not dependent else 1.

        # Saved here, but not currently used
        self.ci_results[(tuple(X), tuple(Y),tuple(Z))] = (val, pval, dependent)
        
        if verbosity > 1:
            self._print_cond_ind_results(val=val, pval=pval, cached=False,
                                         conf=None)
        # Return the value and the pvalue
        if alpha_or_thres is None:
            return val, pval
        else:
            return val, pval, dependent

    def get_measure(self, X, Y, Z=None, tau_max=0):
        """Returns dependence measure.

        Returns 0 if X and Y are d-separated given Z in the graph and 1 else.
        For the population version, returns the population statistic of
        measure_type instead.

        Parameters
        ----------
        X, Y, Z : list of tuples
            X,Y,Z are of the form [(var, -tau)], where var specifies the
            variable index in the observed_vars and tau the time lag.

        tau_max : int, optional (default: 0)
            Maximum time lag. This may be used to make sure that estimates for
            different lags in X, Z, all have the same sample size.

        Returns
        -------
        val : float
            The test statistic value.

        """

        if Z is None:
            Z = []

        # Expand vector variables (if a vectorizing dataframe is set and
        # expand_vector_vars is enabled) and translate from observed_vars index
        # to the micro SCM variable space.
        X, Y, Z = self._expand_vector_vars(X, Y, Z, tau_max=tau_max)

        # Check XYZ
        X, Y, Z = self._check_XYZ(X, Y, Z)

        if self.population_version:
            if not str((X, Y, Z)) in self._population_vals:
                self._population_vals[str((X, Y, Z))] = \
                    self._population_value(X, Y, Z)
            return self._population_vals[str((X, Y, Z))]

        if not str((X, Y, Z)) in self.dsepsets:
            self.dsepsets[str((X, Y, Z))] = self._is_dsep(X, Y, Z)

        if self.dsepsets[str((X, Y, Z))]:
            return 0.
        else:
            return 1.

    def get_dependence_measure(self, X, Y, Z=None, tau_max=0):
        """Returns the dependence measure for X, Y given Z.

        Alias of :meth:`get_measure` for OracleCI: for the population version
        (links supplied in coefficient/function format with linear functions)
        this returns the chosen ``measure_type`` -- the Gaussian conditional
        mutual information (default ``'cmi'``) or the signed
        (maximum-magnitude) partial correlation (``'parcorr'``). Without the
        population version it returns the 0/1 d-separation indicator.

        Note: unlike the array-based ``CondIndTest.get_dependence_measure``,
        OracleCI evaluates on the graph/SCM directly, so this takes the node
        lists X, Y, Z exactly like :meth:`get_measure` and :meth:`run_test`.

        Parameters
        ----------
        X, Y, Z : list of tuples
            X, Y, Z are of the form [(var, -tau)], where var specifies the
            variable index in the observed_vars and tau the time lag.
        tau_max : int, optional (default: 0)
            Maximum time lag.

        """
        return self.get_measure(X, Y, Z=Z, tau_max=tau_max)

    @staticmethod
    def _is_identity_func(func):
        """Checks whether a link function is linear (None or the identity).

        In Tigramite's coefficient link format the function is applied
        inside the coefficient multiplication, coeff * func(x), hence
        linearity of the SVAR process requires func to be the identity.
        """
        if func is None:
            return True
        if not callable(func):
            return False
        try:
            for x in (-2.7, -1., 0., 0.5, 1., 3.3):
                if np.abs(float(func(x)) - x) > 1e-12:
                    return False
        except Exception:
            return False
        return True

    def _setup_population(self, noise_variances):
        """Sets up the linear SVAR population covariance machinery.

        Returns True if links are in coefficient format with linear
        functions, in which case the structural coefficient matrices are
        extracted, reduced to VAR form via (I - A0)^{-1}, checked for
        stationarity, and the stationary autocovariances Gamma(k) are
        precomputed via the companion-form discrete Lyapunov equation.
        Returns False (structure-only 0/1 oracle) otherwise; in that case
        an explicitly passed noise_variances raises an error.
        """

        # Detect coefficient format: every link entry must be a 3-tuple
        # ((i, -tau), coeff, func)
        has_coeffs = all(len(link_props) == 3
                         for j in range(self.N) for link_props in self.links[j])
        linear = has_coeffs and all(
            self._is_identity_func(link_props[2])
            for j in range(self.N) for link_props in self.links[j])

        if not linear:
            if noise_variances is not None:
                raise ValueError(
                    "noise_variances was passed, but population test "
                    "statistics require ALL links in coefficient format "
                    "{j: [((i, -tau), coeff, func), ...]} with linear "
                    "(identity) functions.")
            return False

        # Validate and store noise variances (must be diagonal: model latent
        # confounding via explicit hidden variables instead, which keeps the
        # population statistic consistent with the d-separation oracle)
        explicitly_requested = noise_variances is not None
        if noise_variances is None:
            sigma2 = np.ones(self.N)
        else:
            noise_variances = np.asarray(noise_variances, dtype='float64')
            if noise_variances.ndim == 1:
                sigma2 = noise_variances
            elif noise_variances.ndim == 2:
                if noise_variances.shape != (self.N, self.N):
                    raise ValueError("noise_variances matrix must have "
                                     "shape (N, N).")
                offdiag = noise_variances - np.diag(np.diag(noise_variances))
                if np.abs(offdiag).max() > 1e-12:
                    raise ValueError(
                        "noise_variances must be diagonal (mutually "
                        "independent noise terms). Model latent confounding "
                        "via explicit hidden variables in links excluded "
                        "from observed_vars.")
                sigma2 = np.diag(noise_variances).copy()
            else:
                raise ValueError("noise_variances must be a length-N vector "
                                 "or a diagonal (N, N) matrix.")
            if sigma2.shape != (self.N,):
                raise ValueError("noise_variances must have length N.")
            if np.any(sigma2 <= 0.):
                raise ValueError("noise_variances must be strictly positive.")

        # Extract structural coefficient matrices A[tau][j, i] for links
        # i -> j at lag tau
        p = 0
        for j in range(self.N):
            for ((i, lag), coeff, func) in self.links[j]:
                if lag > 0:
                    raise ValueError("Links must have lag <= 0, i.e., be of "
                                     "the form ((i, -tau), coeff, func).")
                p = max(p, abs(lag))
        A = [np.zeros((self.N, self.N)) for _ in range(p + 1)]
        for j in range(self.N):
            for ((i, lag), coeff, func) in self.links[j]:
                A[abs(lag)][j, i] += coeff

        # Contemporaneous coefficients must form an acyclic graph
        adj0 = np.abs(A[0]) > 0.
        remaining = set(range(self.N))
        changed = True
        while changed and remaining:
            changed = False
            for j in list(remaining):
                if not any(adj0[j, i] for i in remaining):
                    remaining.discard(j)
                    changed = True
        if remaining:
            raise ValueError("Contemporaneous links must form an acyclic "
                             "graph for the linear SVAR population version.")

        # Reduce structural form to reduced (VAR) form:
        # B_tau = (I - A0)^{-1} A_tau,  Sigma_u = (I-A0)^{-1} Sigma_eps (I-A0)^{-T}
        I_minus_A0 = np.eye(self.N) - A[0]
        M = scipy_linalg.solve(I_minus_A0, np.eye(self.N))
        B = [M @ A[tau] for tau in range(1, p + 1)]
        Sigma_u = M @ np.diag(sigma2) @ M.T

        self._svar_order = p
        self._svar_B = B
        self._svar_Sigma_u = Sigma_u

        # Stationarity check on the reduced-form companion matrix
        if p > 0:
            companion = np.zeros((self.N * p, self.N * p))
            for tau in range(1, p + 1):
                companion[:self.N, (tau - 1) * self.N: tau * self.N] = \
                    B[tau - 1]
            if p > 1:
                companion[self.N:, :-self.N] = np.eye(self.N * (p - 1))
            spectral_radius = np.abs(np.linalg.eigvals(companion)).max()
            if spectral_radius >= 1. - 1e-12:
                message = (
                    "Linear SVAR process is not stationary (reduced-form "
                    "companion matrix spectral radius = %.6f >= 1); "
                    "population test statistic undefined." % spectral_radius)
                if explicitly_requested:
                    raise ValueError(message)
                # Backward compatible: links in coefficient format are also
                # used for structure-only oracle testing; fall back to the
                # 0/1 oracle with a warning
                warnings.warn(message + " Falling back to 0/1 oracle values.")
                return False

            # Stationary autocovariances Gamma(k) = E[X_t X_{t-k}^T] for
            # k = 0, ..., p-1 from the companion-form discrete Lyapunov
            # equation; higher lags via the Yule-Walker recursion in
            # _population_gamma
            Q = np.zeros((self.N * p, self.N * p))
            Q[:self.N, :self.N] = Sigma_u
            S_big = scipy_linalg.solve_discrete_lyapunov(companion, Q)
            self._gammas = [S_big[:self.N, k * self.N:(k + 1) * self.N]
                            for k in range(p)]
            self._gammas[0] = 0.5 * (self._gammas[0] + self._gammas[0].T)
        else:
            self._gammas = [Sigma_u]

        return True

    def _population_gamma(self, k):
        """Returns the stationary autocovariance Gamma(k) = E[X_t X_{t-k}^T].

        Lags beyond those obtained from the Lyapunov solution are computed
        on demand via the Yule-Walker recursion
        Gamma(k) = sum_tau B_tau Gamma(k - tau) for k >= 1.
        """
        if self._svar_order == 0:
            if k == 0:
                return self._gammas[0]
            return np.zeros((self.N, self.N))
        while len(self._gammas) <= k:
            m = len(self._gammas)
            gamma_m = np.zeros((self.N, self.N))
            for tau in range(1, self._svar_order + 1):
                gamma_m += self._svar_B[tau - 1] @ self._gammas[m - tau]
            self._gammas.append(gamma_m)
        return self._gammas[k]

    def _population_node_cov(self, nodes):
        """Returns the population covariance matrix of nodes [(var, lag),...].
        """
        n = len(nodes)
        S = np.empty((n, n))
        for a in range(n):
            ia, la = nodes[a]
            for b in range(a, n):
                ib, lb = nodes[b]
                k = la - lb
                if k >= 0:
                    S[a, b] = S[b, a] = self._population_gamma(k)[ia, ib]
                else:
                    S[a, b] = S[b, a] = self._population_gamma(-k)[ib, ia]
        return S

    @staticmethod
    def _inv_sqrt_psd(C, rel_tol=1e-12):
        """Symmetric pseudo-inverse square root of a PSD matrix."""
        eigvals, eigvecs = scipy_linalg.eigh(0.5 * (C + C.T))
        cutoff = rel_tol * max(eigvals.max(), 0.) if eigvals.size else 0.
        inv_sqrt = np.where(eigvals > cutoff, 1. / np.sqrt(
            np.where(eigvals > cutoff, eigvals, 1.)), 0.)
        return (eigvecs * inv_sqrt) @ eigvecs.T

    def _population_cond_blocks(self, X, Y, Z):
        """Conditional covariance blocks of (X, Y) given Z.

        Deduplicates X and Y, drops Z entries overlapping X or Y, builds the
        joint population covariance and returns
        ``(nx, ny, Cxx, Cyy, Cxy, scale)`` where ``C = Cov([X, Y] | Z)`` is
        split into the within-X, within-Y and cross blocks and ``scale`` is a
        magnitude used for degeneracy thresholds.
        """
        X = list(OrderedDict.fromkeys(X))
        Y = list(OrderedDict.fromkeys(Y))
        Z = [z for z in OrderedDict.fromkeys(Z) if z not in X and z not in Y]

        nodes = X + Y + Z
        S = self._population_node_cov(nodes)
        nx, ny = len(X), len(Y)
        nxy = nx + ny

        if len(Z) > 0:
            Szz_inv = scipy_linalg.pinvh(S[nxy:, nxy:])
            C = S[:nxy, :nxy] - S[:nxy, nxy:] @ Szz_inv @ S[nxy:, :nxy]
        else:
            C = S[:nxy, :nxy].copy()
        C = 0.5 * (C + C.T)

        scale = max(np.abs(np.diag(S[:nxy, :nxy])).max(), 1.) if nxy else 1.
        return nx, ny, C[:nx, :nx], C[nx:, nx:], C[:nx, nx:], scale

    def _population_canonical_corrs(self, X, Y, Z):
        """Population canonical partial correlations of X and Y given Z.

        Returns the array of canonical partial correlations (length
        min(|X|, |Y|), all in [0, 1]); used for the Gaussian CMI. For the
        univariate case (|X|=|Y|=1) the single returned value carries the sign
        of the partial correlation.
        """
        nx, ny, Cxx, Cyy, Cxy, scale = self._population_cond_blocks(X, Y, Z)
        if nx == 0 or ny == 0:
            return np.array([])

        if nx == 1 and ny == 1:
            denom_sq = Cxx[0, 0] * Cyy[0, 0]
            if denom_sq <= (1e-12 * scale) ** 2:
                # (Numerically) deterministic given Z
                return np.array([0.])
            return np.array([np.clip(Cxy[0, 0] / np.sqrt(denom_sq),
                                     -1., 1.)])

        K = self._inv_sqrt_psd(Cxx) @ Cxy @ self._inv_sqrt_psd(Cyy)
        sing_vals = scipy_linalg.svdvals(K)
        return np.clip(sing_vals, 0., 1.)

    def _population_parcorr(self, X, Y, Z):
        """Population partial correlation rho(X;Y|Z), SIGNED.

        Mirrors ParCorrMult's default ('max_corr') statistic: among all
        (X_a, Y_b) component pairs, return the partial correlation of maximum
        absolute value, keeping its sign. This is well defined and signed also
        in the multivariate case, and reduces to the signed univariate partial
        correlation rho(X;Y|Z) when both X and Y are univariate.
        """
        nx, ny, Cxx, Cyy, Cxy, scale = self._population_cond_blocks(X, Y, Z)
        if nx == 0 or ny == 0:
            return 0.
        dx = np.sqrt(np.clip(np.diag(Cxx), 0., None))
        dy = np.sqrt(np.clip(np.diag(Cyy), 0., None))
        best = 0.
        for a in range(nx):
            if dx[a] <= 1e-12 * scale:
                continue
            for b in range(ny):
                if dy[b] <= 1e-12 * scale:
                    continue
                r = float(np.clip(Cxy[a, b] / (dx[a] * dy[b]), -1., 1.))
                if abs(r) > abs(best):
                    best = r
        return best

    def _population_cmi(self, X, Y, Z):
        """Population Gaussian conditional mutual information I(X;Y|Z).

        Computed from the canonical partial correlations rho_k via
        I(X;Y|Z) = -1/2 sum_k ln(1 - rho_k^2), exact for the linear-Gaussian
        SVAR process (in nats). Reduces to -1/2 ln(1 - rho^2) in the
        univariate case.
        """
        corrs = np.abs(self._population_canonical_corrs(X, Y, Z))
        if corrs.size == 0:
            return 0.
        rho2 = np.clip(corrs ** 2, 0., 1. - 1e-15)
        return float(-0.5 * np.sum(np.log1p(-rho2)))

    def _population_value(self, X, Y, Z):
        """Population test statistic (parcorr or CMI per self.measure_type)."""
        kernel = (self._population_cmi if self.measure_type == 'cmi'
                  else self._population_parcorr)
        return kernel(X, Y, Z)

    def get_population_cmi(self, X, Y, Z=None):
        """Returns the population Gaussian conditional mutual information.

        Requires the population (linear-Gaussian SVAR) version. Independent
        of the constructor's measure_type, this always returns the Gaussian
        CMI I(X;Y|Z) in nats. X, Y, Z are lists of (var, -tau) tuples in
        observed_vars index space.

        Parameters
        ----------
        X, Y, Z : list of tuples
            X, Y, Z of the form [(var, -tau)], with var the index in
            observed_vars and tau the time lag.

        Returns
        -------
        cmi : float
            Population Gaussian conditional mutual information (in nats).
        """
        if not self.population_version:
            raise ValueError(
                "get_population_cmi requires the population version: pass "
                "links in coefficient format with linear functions (and "
                "optionally noise_variances).")
        if Z is None:
            Z = []
        X = [(self.observed_vars[x[0]], x[1]) for x in X]
        Y = [(self.observed_vars[y[0]], y[1]) for y in Y]
        Z = [(self.observed_vars[z[0]], z[1]) for z in Z]
        X, Y, Z = self._check_XYZ(X, Y, Z)
        return self._population_cmi(X, Y, Z)

    def get_adjustment_information(self, X, Y, Z, S=None):
        r"""Returns the adjustment (set) information of an adjustment set Z.

        Implements the (conditional) adjustment information of Runge (2021)
        for the causal effect of X on Y given the condition set S, evaluated
        under the linear-Gaussian SVAR process (Gaussian CMIs):

            J = I(Z; Y | X S) - I(X; Z | S).

        For univariate X and the least-squares estimator, the asymptotic
        standard deviation of the effect estimate is proportional to
        exp(-J) (Lemma 2 of the paper), so maximizing J over valid adjustment
        sets minimizes the asymptotic estimation variance. For multivariate
        X the paper's information-theoretic results hold, but this relation
        to the variance does not.

        References
        ----------
        J. Runge, Necessary and sufficient graphical conditions for optimal
        adjustment sets in causal graphical models with hidden variables,
        Advances in Neural Information Processing Systems 34 (NeurIPS 2021).

        Parameters
        ----------
        X, Y, Z : list of tuples
            Cause X, effect Y, and adjustment set Z, each of the form
            [(var, -tau), ...] in observed_vars index space. Z may be empty.
        S : list of tuples or None (default: None)
            Condition set S (the selected/conditioned variables of the
            problem setting). If None, the empty set is used.

        Returns
        -------
        info : float
            The adjustment information J.
        """
        if not self.population_version:
            raise ValueError(
                "get_adjustment_information requires the population version: "
                "pass links in coefficient format with linear functions "
                "(and optionally noise_variances).")

        if S is None:
            S = []

        # Translate from observed_vars index to full variable set index
        def to_full(nodes):
            return [(self.observed_vars[v], lag) for (v, lag) in nodes]
        Xf = to_full(X)
        Yf = to_full(Y)
        Zf = to_full(Z)
        Sf = to_full(S)

        if len(Xf) == 0 or len(Yf) == 0:
            raise ValueError("X and Y must be non-empty.")
        if len(set(Xf).intersection(Yf)) > 0:
            raise ValueError("X and Y must not overlap.")

        def cmi(A, B, C):
            return self._population_cmi(list(A), list(B), list(C))

        # I(Z; Y | X S) - I(X; Z | S)
        return cmi(Zf, Yf, list(Xf) + list(Sf)) - cmi(Xf, Zf, list(Sf))

    def _print_cond_ind_results(self, val, pval=None, cached=None, conf=None):
        """Print results from conditional independence test.

        Parameters
        ----------
        val : float
            Test statistic value.
        pval : float, optional (default: None)
            p-value
        cached : bool, optional (default: None)
            Whether the result was taken from the cache.
        conf : tuple of floats, optional (default: None)
            Confidence bounds.
        """
        printstr = "        val = %.3f" % (val)      
        if pval is not None:
            printstr += " | pval = %.5f" % (pval)
        if conf is not None:
            printstr += " | conf bounds = (%.3f, %.3f)" % (
                conf[0], conf[1])
        if cached is not None:
            printstr += " %s" % ({0:"", 1:"[cached]"}[cached])

        print(printstr)

    def get_model_selection_criterion(self, j, parents, tau_max=0,
                                      criterion='bic', cut_off='2xtau_max'):
        """Not available: OracleCI has no data to score a model on.

        Parameters
        ----------
        j : int
            Not used.
        parents : list
            Not used.
        tau_max : int, optional (default: 0)
            Not used.
        criterion : str, optional (default: 'bic')
            Not used.
        cut_off : str, optional (default: '2xtau_max')
            Not used.
        """
        raise NotImplementedError(
            "Model selection (e.g. pc_alpha optimisation) is not available "
            "for OracleCI, which has no data; pass a single pc_alpha.")

    def _reverse_patt(self, patt):
        """Inverts a link pattern"""
        return reverse_link(patt)


    def get_links_from_graph(self, graph):
        """
        Constructs links_coeffs dictionary and observed_vars from an ADMG
        graph array.

        For ADMGs "---" (selection) is not supported; links of type "+->"
        exist, corresponding to having both "-->" and "<->".

        Can be used to evaluate d-separation in ADMGs/DAGs.

        """

        if "U3" not in str(graph.dtype):
            raise ValueError("graph must be of type '<U3'!")

        edge_types = ["-->", "<--", "<->", "+->", "<-+"]

        N, N, tau_maxplusone = graph.shape

        observed_vars = list(range(N))

        links = {j: [] for j in observed_vars }

        # Add further latent variables to accommodate <-> links
        latent_index = N
        for i, j, tau in zip(*np.where(graph)):

            edge_type = graph[i, j, tau]

            if edge_type not in edge_types:
                raise ValueError(
                    "Links can only be in %s " %str(edge_types)
                )

            if tau == 0:
                if edge_type != self._reverse_patt(graph[j, i, 0]):
                    raise ValueError(
                        "graph needs to have consistent lag-zero patterns (eg"
                        " graph[i,j,0]='-->' requires graph[j,i,0]='<--')"
                    )

                # Consider contemporaneous links only once
                if j > i:
                    continue

            # Restrict lagged links
            else: 
                if edge_type not in ["-->", "<->", "+->"]:
                    raise ValueError(
                        "Lagged links can only be in ['-->', '<->', '+->']"
                    )

            if edge_type == "-->":
                links[j].append((i, -tau))
            elif edge_type == "<--":
                links[i].append((j, -tau))
            elif edge_type == "<->":
                links[latent_index] = []
                links[i].append((latent_index, 0))
                links[j].append((latent_index, -tau))
                latent_index += 1
            elif edge_type == "+->":
                links[j].append((i, -tau))
                links[latent_index] = []
                links[i].append((latent_index, 0))
                links[j].append((latent_index, -tau))
                latent_index += 1
            elif edge_type == "<-+":
                links[i].append((j, -tau))
                links[latent_index] = []
                links[i].append((latent_index, 0))
                links[j].append((latent_index, -tau))
                latent_index += 1

        return links, observed_vars

    def _get_minmax_lag(self, links):
        """Helper function to retrieve tau_min and tau_max from links
        """
        return get_minmax_lag(links)

    def get_graph_from_links(self, tau_max=None):
        """
        Constructs ADMG (or DAG) from links and observed_vars via the exact
        latent projection of Gerhardus et al. (arXiv:2310.05526), with
        common-ancestor queries answered by boolean VAR reachability,
        replacing the previous path-search construction.
        """
        # If tau_max is None, compute from links_coeffs
        _, max_lag_links = self._get_minmax_lag(self.links)
        if tau_max is None:
            tau_max = max_lag_links
        else:
            if max_lag_links > tau_max:
                raise ValueError("tau_max must be >= maximum lag in links_coeffs; choose tau_max=None")

        N = len(self.observed_vars)

        ts = self._ts_dag_for_projection()
        tsg = project_to_tsg_admg_array(
            ts, p=int(tau_max), observed_vars=list(self.observed_vars))

        # Collapse the 4-D ts-ADMG array [N,N,tau+1,tau+1] to the 3-D
        # [N,N,tau+1] convention used by OracleCI's self.graph: an edge between
        # (i, -tau) and (j, 0).
        graph = np.zeros((N, N, tau_max + 1), dtype='<U3')
        graph[:] = ""
        for i in range(N):
            for j in range(N):
                for tau in range(tau_max + 1):
                    e = tsg[i, j, tau, 0]
                    if e:
                        graph[i, j, tau] = e
        return graph

    def get_confidence(self, X, Y, Z=None, tau_max=0):
        """For compatibility with PCMCI.

        Parameters
        ----------
        X, Y, Z : list of tuples
            Not used.
        tau_max : int, optional (default: 0)
            Not used.


        Returns
        -------
        None
        """
        return None
