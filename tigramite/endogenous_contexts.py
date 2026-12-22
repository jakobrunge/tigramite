"""PAC-PCMCI+ and SAC-PCMCI+: causal discovery for time series with endogenous
context variables."""

# Authors: Oana-Iuliana Popescu, Wiebke Günther, Martin Rabel, Jakob Runge
#
# License: GNU General Public License v3.0
#
# PAC-PCMCI+ and SAC-PCMCI+ for time series with endogenous context
# variables (Popescu, Günther, Rabel, Runge, ICML 2026), following
# Algorithms 1 and 2 of the paper; ported from the reference implementation
# of the authors.

from itertools import product

import numpy as np

from tigramite.pcmciplus import PCMCIplus
from tigramite._too_few_samples import reports_untestable
from tigramite.results import discovery_run


class _ContextAdaptiveTest:
    """Conditional independence test that pools or splits the data by context.

    Wraps a test for continuous data (``cond_ind_test``) and a test for mixed
    data (``context_cond_ind_test``). For a test of X _|_ Y | Z:

    - If X or Y is a context variable or another discrete variable, the
      mixed-data test is run on all samples (pooled).
    - If no context node is in Z, or the context-specific mode is off (PC1
      phase), the test is run on all samples (pooled).
    - Otherwise the context nodes are removed from Z and the test is run only
      on the samples where the context has the value c: under persistence on
      the whole window C_{t-tau_max}, ..., C_t of each context variable in Z,
      under sparsity on the context nodes in Z.
    - Under persistence, if the context nodes in Z are all lagged (C_t is not
      in Z), the test is also run on all samples with Z unchanged, and the
      result with the larger p-value is returned (Algorithm 1, line 10).

    Attributes not defined here (measure, significance, confidence, ...) are
    those of ``cond_ind_test``.
    """

    def __init__(self, cond_ind_test, context_cond_ind_test, context_vars):
        self.cond_ind_test = cond_ind_test
        self.context_cond_ind_test = context_cond_ind_test
        self.context_vars = list(context_vars)
        self.context_values = None
        self.assumption = 'persistence'
        self.use_context = False
        self.dataframe = None
        self._discrete_vars = set(self.context_vars)

    def __getattr__(self, name):
        # Only called for attributes not found on the wrapper
        if name in ('cond_ind_test', 'context_cond_ind_test'):
            raise AttributeError(name)
        return getattr(self.cond_ind_test, name)

    def set_dataframe(self, dataframe):
        self.dataframe = dataframe
        self.cond_ind_test.set_dataframe(dataframe)
        self.context_cond_ind_test.set_dataframe(dataframe)
        # Variables with discrete samples (data_type 1), and the contexts
        self._discrete_vars = set(self.context_vars)
        if dataframe.data_type is not None:
            for data_type in dataframe.data_type.values():
                self._discrete_vars.update(
                    np.where(np.any(data_type == 1, axis=0))[0].tolist())

    def _is_discrete(self, var):
        return var in self._discrete_vars

    def run_test(self, X, Y, Z=None, tau_max=0, cut_off='2xtau_max',
                 alpha_or_thres=None):
        Z = [] if Z is None else list(Z)
        kwargs = {'tau_max': tau_max, 'cut_off': cut_off,
                  'alpha_or_thres': alpha_or_thres}
        if any(self._is_discrete(node[0]) for node in list(X) + list(Y)):
            return self.context_cond_ind_test.run_test(X, Y, Z, **kwargs)

        context_nodes = [node for node in Z if node[0] in self.context_vars]
        if not self.use_context or not context_nodes:
            return self.cond_ind_test.run_test(X, Y, Z, **kwargs)

        system_Z = [node for node in Z if node[0] not in self.context_vars]
        if self.assumption != 'persistence':
            fixed = list(dict.fromkeys(context_nodes))
            return self._context_specific_test(X, Y, system_Z, fixed,
                                               **kwargs)

        present = sorted({node[0] for node in context_nodes})
        fixed = [(var, -tau) for var in present for tau in range(tau_max + 1)]
        result = self._context_specific_test(X, Y, system_Z, fixed, **kwargs)
        # Algorithm 1, line 10: lagged context nodes in the parent supersets
        # (C_t not in the contemporaneous conditions) may not be true
        # parents, and C_t can be a common child of X and Y. The test on all
        # samples guards against this selection bias; a link is removed if
        # either test finds independence.
        if not any(node[1] == 0 for node in context_nodes):
            pooled = self.cond_ind_test.run_test(X, Y, Z, **kwargs)
            if pooled[1] > result[1]:
                result = pooled
        return result

    def _context_specific_test(self, X, Y, Z, fixed, tau_max, cut_off,
                               alpha_or_thres):
        array, xyz, _, type_array = self.dataframe.construct_array(
            X=X, Y=Y, Z=Z, extraZ=fixed, tau_max=tau_max,
            mask_type=self.cond_ind_test.mask_type,
            return_cleaned_xyz=True, do_checks=True, remove_overlaps=True,
            cut_off=cut_off, verbosity=0)

        values = np.array([self.context_values[var] for var, _ in fixed],
                          dtype=float)
        keep = np.all(array[xyz == 3] == values[:, None], axis=0)
        n_samples = int(keep.sum())
        dim = int(np.sum(xyz != 3))
        if n_samples <= dim + 2:
            raise ValueError(
                f"Context {self.context_values}: only {n_samples} samples "
                f"where the context nodes {fixed} have the context value, "
                f"too few for a test with {dim} variables.")

        def rows(code):
            if not np.any(xyz == code):
                return None, None
            sub = array[xyz == code][:, keep].T
            sub_type = (None if type_array is None
                        else type_array[xyz == code][:, keep].T)
            return sub, sub_type

        (x, x_type), (y, y_type), (z, z_type) = rows(0), rows(1), rows(2)
        if type_array is None:
            x_type = y_type = z_type = None
        return self.cond_ind_test.run_test_raw(
            x, y, z, x_type=x_type, y_type=y_type, z_type=z_type,
            alpha_or_thres=alpha_or_thres)


class EndogenousContextPCMCIplus(PCMCIplus):
    r"""PAC-PCMCI+ and SAC-PCMCI+ for time series with endogenous contexts.

    A context variable :math:`C` is a discrete time series that switches
    causal mechanisms of the system (e.g., soil moisture regimes that change
    the land-atmosphere coupling). Unlike in Regime-PCMCI or J-PCMCI+, the
    context can be endogenous: it can be caused by the system variables, with
    lags or contemporaneously, and it can cause them. Simply running PCMCI+
    on the samples of one context then gives wrong graphs, because selecting
    samples by a context that depends on the system creates selection bias.

    Both methods estimate one graph per context value :math:`c` (the
    context-specific, "descriptive" graph of :math:`C = c`). They run
    PCMCI+ with a test that pools or splits the data adaptively:

    - The PC1 phase (superset of the lagged parents of the union graph) uses
      all samples.
    - In the MCI phases a test :math:`X \perp Y | Z` uses all samples if no
      context node is in :math:`Z`. If context nodes are in :math:`Z`, they
      are removed from :math:`Z` and the test uses only the samples where the
      context equals :math:`c`:

      - PAC-PCMCI+ (``run_pac_pcmciplus``, Algorithm 1 of the paper)
        assumes that the context is persistent: windows of
        :math:`\tau_{\max} + 1` time steps with a constant context value
        :math:`c` occur with a positive probability :math:`\delta`
        ((w, delta)-persistence; ``get_context_persistence`` counts them).
        The test uses the samples where the context equals :math:`c` on the
        whole window :math:`C_{t-\tau_{\max}}, \ldots, C_t`. If the context
        nodes in :math:`Z` are all lagged (:math:`C_t` is not among the
        contemporaneous conditions), the test is also run on all samples and
        the link is removed if either test finds independence: a lagged
        context node in the parent supersets need not be a parent, and
        :math:`C_t` can be a common child of :math:`X` and :math:`Y`.
      - SAC-PCMCI+ (``run_sac_pcmciplus``, Algorithm 2) assumes that the
        dependencies between context and system are sparse: every system
        variable has at most one context parent (at one lag). The test uses
        the samples where the context nodes in :math:`Z` equal :math:`c`,
        which keeps more samples than PAC-PCMCI+.

    - Tests where :math:`X` or :math:`Y` is a context variable (or another
      discrete variable) use the test for mixed data on all samples.

    The orientation phases are those of PCMCI+.

    For data without time order use ``run_non_timeseries_version_of`` with
    'run_pac_pcmciplus' or 'run_sac_pcmciplus' (tau_max = 0, both give the
    same result): this is the adaptive PC algorithm of Günther et al.
    (2024) for i.i.d. data with an endogenous context (Algorithm 1 there).
    A test uses the samples with :math:`C = c` if :math:`C` is in the
    conditioning set, and all samples otherwise.

    Assumptions (see the paper): causal sufficiency, single-graph
    sufficiency of the context, C-faithfulness (instead of context-specific
    faithfulness), minimal edge flips in the union graph, and strong
    context-acyclicity (no cycles through the context in the union graph; for
    persistence also none involving the summary context variable), plus
    persistence (PAC) or sparsity (SAC). Graphs are returned only for
    constant context values over the window (SAC-PCMCI+ could also estimate
    graphs for context sequences that change within the window; this is
    not implemented). Under the sparsity assumption the graphs for all
    combinations of context values can be constructed from the graphs of the
    constant contexts. Links that exist only for mixed context sequences, or
    through context parents outside the window, are not part of the
    output.

    References: O.-I. Popescu, W. Günther, M. Rabel, J. Runge, Causal
    discovery for time series with endogenous context variables.
    Proceedings of the 43rd International Conference on Machine Learning
    (ICML 2026), PMLR 306, 2026. For i.i.d. data: W. Günther,
    O.-I. Popescu, M. Rabel, U. Ninad, A. Gerhardus, J. Runge, Causal
    discovery with endogenous context variables. Advances in Neural
    Information Processing Systems 37 (NeurIPS 2024), 36243-36284, 2024.

    Parameters
    ----------
    dataframe : data object
        Tigramite DataFrame. Its ``data_type`` marks discrete variables with
        1; it must mark the context variables as discrete.
    cond_ind_test : conditional independence test object
        Test for continuous data, e.g. ParCorr or RobustParCorr.
    context_vars : int or list of int
        Indices of the context variables.
    context_cond_ind_test : conditional independence test object, optional
        Test for mixed data, used when X or Y is discrete. Default:
        RegressionCI().
    verbosity : int, optional (default: 0)
        Verbose levels 0, 1, ...
    """

    def __init__(self, dataframe, cond_ind_test, context_vars,
                 context_cond_ind_test=None, verbosity=0):
        if np.ndim(context_vars) == 0:
            context_vars = [context_vars]
        context_vars = [int(var) for var in context_vars]
        if getattr(dataframe, 'has_vector_data', False):
            raise NotImplementedError(
                "Vector-valued variables (vector_vars) are not supported.")
        if context_cond_ind_test is None:
            # imported here: RegressionCI needs scikit-learn
            from tigramite.independence_tests.regressionCI import RegressionCI
            context_cond_ind_test = RegressionCI()
        if dataframe.data_type is None:
            raise ValueError(
                f"dataframe.data_type must mark the context variables "
                f"{context_vars} as discrete (1).")
        for var in context_vars:
            for key, data_type in dataframe.data_type.items():
                if not np.all(data_type[:, var] == 1):
                    raise ValueError(
                        f"Context variable {var} is not discrete in "
                        f"dataframe.data_type (dataset {key}).")
        self.context_vars = context_vars
        PCMCIplus.__init__(self, dataframe=dataframe,
                           cond_ind_test=_ContextAdaptiveTest(
                               cond_ind_test, context_cond_ind_test,
                               context_vars),
                           verbosity=verbosity)
        # PCMCIbase stores a copy of the test
        self._context_test = self.cond_ind_test

    def run_pc1_phase(self, *args, **kwargs):
        # The PC1 phase pools all samples
        use_context = self._context_test.use_context
        self._context_test.use_context = False
        try:
            return PCMCIplus.run_pc1_phase(self, *args, **kwargs)
        finally:
            self._context_test.use_context = use_context

    def get_context_persistence(self, window=None):
        """Persistence of the context values, to check PAC-PCMCI+.

        For every context value c the fraction delta of windows of
        ``window`` time steps in which all context variables are constant at
        c, and the lengths of the runs of c ((w, delta)-persistence in the
        paper). PAC-PCMCI+ uses windows of ``tau_max + 1`` time steps; its
        context-specific tests use roughly delta times the number of
        samples.

        Parameters
        ----------
        window : int
            Window length w, e.g. ``tau_max + 1``.

        Returns
        -------
        persistence : dict
            For every context value (as in ``get_context_values``) a dict
            with 'delta' (fraction of windows) and 'run_lengths' (array of
            the lengths of the runs of this value).
        """
        if window is None or int(window) < 1:
            raise ValueError("window must be a positive integer, e.g. "
                             "tau_max + 1.")
        window = int(window)
        n_windows = 0
        counts = {}
        runs = {}
        for key, data in self.dataframe.values.items():
            values = data[:, self.context_vars]
            valid = np.all(np.isfinite(values), axis=1)
            if self.dataframe.missing_flag is not None:
                valid &= np.all(values != self.dataframe.missing_flag, axis=1)
            # Runs of constant (valid) context values
            start = 0
            for t in range(1, len(values) + 1):
                if (t == len(values) or not valid[t] or not valid[start]
                        or np.any(values[t] != values[start])):
                    if valid[start]:
                        value = tuple(values[start].tolist())
                        length = t - start
                        runs.setdefault(value, []).append(length)
                        counts[value] = (counts.get(value, 0)
                                         + max(length - window + 1, 0))
                    start = t
            n_windows += max(len(values) - window + 1, 0)

        persistence = {}
        for value in self.get_context_values():
            key = value[0] if len(value) == 1 else value
            persistence[key] = {
                'delta': counts.get(value, 0) / max(n_windows, 1),
                'run_lengths': np.array(runs.get(value, []), dtype=int)}
        return persistence

    def get_context_values(self):
        """Values of the context variables in the data.

        Returns
        -------
        values : list of tuples
            All combinations of the observed values of the context
            variables, one entry per context variable.
        """
        observed = []
        for var in self.context_vars:
            values = set()
            for data in self.dataframe.values.values():
                column = data[:, var]
                if self.dataframe.missing_flag is not None:
                    column = column[column != self.dataframe.missing_flag]
                values.update(np.unique(column[np.isfinite(column)]).tolist())
            observed.append(sorted(values))
        return list(product(*observed))

    def _run(self, assumption, context_values, kwargs):
        pc_alpha = kwargs.get('pc_alpha', 0.01)
        if pc_alpha is None or np.ndim(pc_alpha) > 0:
            raise ValueError("pc_alpha must be a single value.")
        if context_values is None:
            context_values = self.get_context_values()
        context_values = [tuple(np.atleast_1d(value).tolist())
                          for value in context_values]
        for value in context_values:
            if len(value) != len(self.context_vars):
                raise ValueError(
                    f"Context value {value}: need one value per context "
                    f"variable {self.context_vars}.")

        results = {}
        test = self._context_test
        try:
            test.assumption = assumption
            test.use_context = True
            for value in context_values:
                test.context_values = dict(zip(self.context_vars, value))
                key = value[0] if len(value) == 1 else value
                results[key] = PCMCIplus.run_pcmciplus(self, **kwargs)
        finally:
            test.use_context = False
            test.context_values = None

        self.results = {
            'graphs': {key: res['graph'] for key, res in results.items()},
            'val_matrices': {key: res['val_matrix']
                             for key, res in results.items()},
            'p_matrices': {key: res['p_matrix']
                           for key, res in results.items()},
            'context_results': results,
            'context_vars': list(self.context_vars),
            'assumption': assumption,
        }
        return self.results

    @discovery_run(kind=None)
    @reports_untestable()
    def run_pac_pcmciplus(self, context_values=None, **kwargs):
        """PAC-PCMCI+: context-specific graphs under persistent contexts.

        Parameters
        ----------
        context_values : list, optional (default: None)
            Context values to estimate graphs for. For one context variable
            a list of values; for several context variables a list of tuples
            with one value per context variable. If None, all observed
            values (combinations) are used.
        **kwargs
            Arguments of ``run_pcmciplus`` (tau_max, pc_alpha,
            link_assumptions, ...). pc_alpha must be a single value.

        Returns
        -------
        results : dict
            'graphs', 'val_matrices', 'p_matrices': dictionaries with one
            entry per context value (the value, or a tuple for several
            context variables); 'context_results': the full PCMCI+ results
            per context value; 'context_vars'; 'assumption'.
        """
        return self._run('persistence', context_values, kwargs)

    @discovery_run(kind=None)
    @reports_untestable()
    def run_sac_pcmciplus(self, context_values=None, **kwargs):
        """SAC-PCMCI+: context-specific graphs under sparse context links.

        Parameters
        ----------
        context_values : list, optional (default: None)
            As in ``run_pac_pcmciplus``.
        **kwargs
            Arguments of ``run_pcmciplus``, as in ``run_pac_pcmciplus``.

        Returns
        -------
        results : dict
            As in ``run_pac_pcmciplus``.
        """
        return self._run('sparsity', context_values, kwargs)
