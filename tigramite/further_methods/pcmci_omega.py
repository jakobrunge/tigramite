"""Tigramite causal discovery for time series."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0
#
# Implementation of PCMCI-Omega (Gao et al., NeurIPS 2023) following
# Algorithm 1 of the paper.

from math import gcd

import numpy as np

from ..pcmci import PCMCI
from tigramite._too_few_samples import reports_untestable
from tigramite.results import discovery_run


def _lcm(values):
    """Least common multiple of positive integers."""
    result = 1
    for value in values:
        result = result * int(value) // gcd(result, int(value))
    return result


class PCMCIOmega(PCMCI):
    r"""PCMCI-Omega for semi-stationary time series (Gao et al., 2023).

    In a semi-stationary structural causal model the causal mechanism of a
    variable :math:`X^j` changes periodically in time: at time :math:`t` it
    is the mechanism of phase :math:`t \bmod \omega_j`, where
    :math:`\omega_j` is the periodicity of :math:`X^j`. Each phase can have
    its own parent set. PCMCI-Omega estimates the periodicity and the parent
    set of every phase (Algorithm 1 of the paper):

    1. A superset of the lagged parents of every variable is obtained with
       PCMCI on all time steps.
    2. For every variable :math:`X^j` and every guess
       :math:`\omega = 1, \ldots, \omega_{\max}`, the time steps are split
       into the :math:`\omega` phases :math:`t \bmod \omega = k`. In every
       phase, each superset link :math:`X^i_{t-\tau} \to X^j_t` is tested
       conditional on the supersets of :math:`X^j_t` and
       :math:`X^i_{t-\tau}` (an MCI test), using only the time steps
       :math:`t` of that phase.
    3. The estimate :math:`\hat\omega_j` is the guess for which the largest
       number of parents over the phases is smallest. Ties are resolved in
       favour of the smaller periodicity.

    Phases are counted on the shared time axis of the dataframe, on which
    its reference points are defined: time step 0 is in phase 0 of every
    variable. For several datasets the axis is set by ``time_offsets`` (see
    DataFrame); ``datatime`` only labels the time steps.

    The paper assumes causal sufficiency, the causal Markov condition,
    faithfulness, no contemporaneous links and temporal priority (A1-A5),
    that different
    mechanisms of a variable have parent sets that are not time shifts of
    each other ("hard mechanism change", A6), and an irreducible and
    aperiodic Markov chain of the time series (A7). Under these assumptions
    the method is proven to recover the periodicities and parent sets for
    discrete-valued time series in the infinite sample limit. Each phase
    test uses only about a fraction :math:`1/\omega` of the samples. With
    few samples per phase the tests lose power, so that phases look sparser
    and large guesses of the periodicity are favoured; keep ``omega_max``
    well below the number of samples per phase (Appendix E of the paper
    discusses this bias). A single false positive in a phase also changes
    the criterion, so the estimate depends on ``alpha_level``; the paper
    counts multiples of the true periodicity as correct.

    With bootstrap aggregation (``run_bootstrap_of``) and sliding windows
    (``run_sliding_window_of``) the phases follow the original time steps,
    and only the union ``graph`` is aggregated: different draws or windows
    can estimate different periodicities.

    References
    ----------
    S. Gao, R. Addanki, T. Yu, R. A. Rossi, M. Kocaoglu, Causal discovery in
    semi-stationary time series, Advances in Neural Information Processing
    Systems 36 (NeurIPS 2023). https://arxiv.org/abs/2407.07291

    Parameters
    ----------
    dataframe : data object
        Tigramite dataframe object (see PCMCI).
    cond_ind_test : conditional independence test object
        Conditional independence test (see PCMCI). With
        ``recycle_residuals=True`` the residual cache is cleared before each
        phase, since the samples differ between phases.
    verbosity : int, optional (default: 0)
        Verbose levels 0, 1, ...
    """

    def __init__(self, dataframe, cond_ind_test, verbosity=0):
        PCMCI.__init__(self, dataframe=dataframe,
                       cond_ind_test=cond_ind_test, verbosity=verbosity)

    @discovery_run()
    @reports_untestable()
    def run_pcmciomega(self,
                       tau_max=1,
                       omega_max=2,
                       link_assumptions=None,
                       pc_alpha=0.2,
                       max_conds_dim=None,
                       max_combinations=1,
                       max_conds_py=None,
                       max_conds_px=None,
                       alpha_level=0.01,
                       fdr_method='none'):
        r"""Runs PCMCI-Omega.

        Parameters
        ----------
        tau_max : int, optional (default: 1)
            Maximum time lag. Must be at least 1. Only lagged links are
            considered (no contemporaneous links, assumption A4).
        omega_max : int, optional (default: 2)
            Upper bound of the periodicities.
        link_assumptions : dict or None, optional (default: None)
            Lagged link assumptions as in PCMCI.run_pcmci; contemporaneous
            entries may only be absent links (''). They restrict the parent
            supersets. In the phases every superset link is tested, also
            links assumed with '-->': a link of the process need not be
            present in every phase.
        pc_alpha : float, list or None, optional (default: 0.2)
            Significance level of the condition selection (PC1) of the PCMCI
            run that yields the parent supersets.
        max_conds_dim : int, optional (default: None)
            Maximum number of conditions in the PC1 phase.
        max_combinations : int, optional (default: 1)
            Maximum number of combinations of conditions in the PC1 phase.
        max_conds_py : int, optional (default: None)
            Maximum number of superset parents of Y in the MCI and phase
            tests. If None, all are used.
        max_conds_px : int, optional (default: None)
            Maximum number of superset parents of X in the MCI and phase
            tests. If None, all are used.
        alpha_level : float, optional (default: 0.01)
            Significance level of the PCMCI run that yields the supersets and
            of the phase tests.
        fdr_method : str, optional (default: 'none')
            Correction method for the p-values of the PCMCI run and of each
            phase run, see PCMCI.

        Returns
        -------
        results : dictionary containing:

            * ``omega``: array of shape (N,) with the estimated periodicity
              of every variable.
            * ``phase_graph``, ``phase_p_matrix``, ``phase_val_matrix``:
              arrays of shape (omega_max, N, N, tau_max + 1). The entry
              ``[k, i, j, tau]`` is the result for the link
              :math:`X^i_{t-\tau} \to X^j_t` at the time steps :math:`t`
              with :math:`t \bmod \hat\omega_j = k`, for
              :math:`k < \hat\omega_j`. Entries with
              :math:`k \geq \hat\omega_j` are empty ('' and p-value 1). Use
              ``get_graphs_over_period`` for the graphs of all time steps of
              the joint period.
            * ``graph``, ``p_matrix``, ``val_matrix``: union over the phases
              (shape (N, N, tau_max + 1)). A link is in ``graph`` if it is in
              the graph of at least one phase; ``p_matrix`` holds the
              smallest p-value over the phases (not corrected for the number
              of phases) and ``val_matrix`` the test statistic of that phase.
            * ``omega_scores``: array of shape (N, omega_max), the largest
              number of parents over the phases for every guess of the
              periodicity (the criterion of the estimate).
            * ``superset_results``: results of the PCMCI run on all time
              steps; ``superset`` the parent supersets as a dictionary
              ``{j: [(i, -tau), ...]}``, sorted by p-value.
        """
        tau_max = int(tau_max)
        omega_max = int(omega_max)
        if tau_max < 1:
            raise ValueError("tau_max must be at least 1: PCMCI-Omega only "
                             "considers lagged links.")
        if omega_max < 1:
            raise ValueError("omega_max must be at least 1.")
        if link_assumptions is not None:
            for j, links in link_assumptions.items():
                for (i, lag), mark in links.items():
                    if lag == 0 and mark != '':
                        raise ValueError(
                            "PCMCI-Omega only considers lagged links; "
                            "link_assumptions must not contain "
                            "contemporaneous links (here %s for %s)."
                            % (str((i, lag)), str(j)))
            # absent contemporaneous links ('') hold anyway (tau_min=1)
            link_assumptions = {
                j: {node: mark for node, mark in links.items() if node[1] != 0}
                for j, links in link_assumptions.items()}

        N = self.N

        # Step 1: parent supersets from PCMCI on all time steps
        superset_results = self.run_pcmci(
            link_assumptions=link_assumptions, tau_min=1, tau_max=tau_max,
            pc_alpha=pc_alpha, max_conds_dim=max_conds_dim,
            max_combinations=max_combinations, max_conds_py=max_conds_py,
            max_conds_px=max_conds_px, alpha_level=alpha_level,
            fdr_method=fdr_method)
        superset = {}
        for j in range(N):
            links = [(i, -tau) for i in range(N)
                     for tau in range(1, tau_max + 1)
                     if superset_results['graph'][i, j, tau] == '-->']
            superset[j] = sorted(
                links,
                key=lambda node: superset_results['p_matrix'][
                    node[0], j, -node[1]])

        # Only the superset links are tested in the phases
        phase_link_assumptions = {
            j: {node: '-?>' for node in superset[j]} for j in range(N)}

        # Step 2: tests in the phases of every guess omega
        reference_points = np.array(self.dataframe.reference_points)
        phase_results = {}
        omega_scores = np.zeros((N, omega_max), dtype='int')
        for omega in range(1, omega_max + 1):
            for k in range(omega):
                phase_points = reference_points[reference_points % omega == k]
                if len(phase_points) == 0:
                    raise ValueError(
                        "Phase %d of omega=%d has no time steps; reduce "
                        "omega_max." % (k, omega))
                if self.verbosity > 0:
                    print("\n## PCMCI-Omega: omega = %d, phase %d" % (omega, k))
                phase_results[(omega, k)] = self._run_phase(
                    phase_points, phase_link_assumptions, superset, tau_max,
                    max_conds_py, max_conds_px, alpha_level, fdr_method)
                tested = np.zeros((N, N, tau_max + 1), dtype='bool')
                for j in range(N):
                    for i, lag in superset[j]:
                        tested[i, j, -lag] = True
                if np.any(np.isnan(phase_results[(omega, k)]['p_matrix'][tested])):
                    raise ValueError(
                        "Phase %d of omega=%d has too few time steps (%d) for "
                        "the tests; reduce omega_max or tau_max."
                        % (k, omega, len(phase_points)))
                n_parents = (phase_results[(omega, k)]['graph'] == '-->'
                             ).sum(axis=(0, 2))
                omega_scores[:, omega - 1] = np.maximum(
                    omega_scores[:, omega - 1], n_parents)

        # Step 3: periodicity with the sparsest phases (first minimum, i.e.,
        # the smallest periodicity among ties)
        omega_hat = np.argmin(omega_scores, axis=1) + 1

        shape = (omega_max, N, N, tau_max + 1)
        phase_graph = np.full(shape, '', dtype='<U3')
        phase_p_matrix = np.ones(shape)
        phase_val_matrix = np.zeros(shape)
        for j in range(N):
            for k in range(omega_hat[j]):
                res = phase_results[(omega_hat[j], k)]
                phase_graph[k, :, j, :] = res['graph'][:, j, :]
                phase_p_matrix[k, :, j, :] = res['p_matrix'][:, j, :]
                phase_val_matrix[k, :, j, :] = res['val_matrix'][:, j, :]

        # Union over the phases
        best_phase = np.argmin(phase_p_matrix, axis=0)
        p_matrix = np.take_along_axis(
            phase_p_matrix, best_phase[np.newaxis], axis=0)[0]
        val_matrix = np.take_along_axis(
            phase_val_matrix, best_phase[np.newaxis], axis=0)[0]
        graph = np.where((phase_graph == '-->').any(axis=0), '-->', '')
        graph = graph.astype('<U3')

        if self.verbosity > 0:
            print("\n## PCMCI-Omega: estimated periodicities")
            for j in range(N):
                print("    %s: omega = %d" % (self.var_names[j], omega_hat[j]))

        self.results = {'omega': omega_hat,
                        'phase_graph': phase_graph,
                        'phase_p_matrix': phase_p_matrix,
                        'phase_val_matrix': phase_val_matrix,
                        'graph': graph,
                        'p_matrix': p_matrix,
                        'val_matrix': val_matrix,
                        'omega_scores': omega_scores,
                        'superset_results': superset_results,
                        'superset': superset}
        return self.results

    def _run_phase(self, phase_points, phase_link_assumptions, superset,
                   tau_max, max_conds_py, max_conds_px, alpha_level,
                   fdr_method):
        """MCI tests of the superset links on the time steps of one phase.

        The dataframe's reference points are restricted to the phase and
        restored afterwards (also if the tests raise). The samples of
        bootstrap aggregation are drawn within the phase. With
        remove_missing_upto_maxlag the removed samples are determined on all
        time steps, as without phases.
        """
        original_reference_points = self.dataframe.reference_points
        if hasattr(self.cond_ind_test, 'residuals'):
            self.cond_ind_test.residuals = {}
        try:
            self.dataframe._missing_reference_points = original_reference_points
            self.dataframe.reference_points = phase_points
            return self.run_mci(link_assumptions=phase_link_assumptions,
                                tau_min=1, tau_max=tau_max, parents=superset,
                                max_conds_py=max_conds_py,
                                max_conds_px=max_conds_px,
                                alpha_level=alpha_level,
                                fdr_method=fdr_method)
        finally:
            self.dataframe.reference_points = original_reference_points
            self.dataframe._missing_reference_points = None
            if hasattr(self.cond_ind_test, 'residuals'):
                self.cond_ind_test.residuals = {}

    @staticmethod
    def get_graphs_over_period(results):
        """Graphs of all time steps of the joint period.

        The joint period is the least common multiple L of the estimated
        periodicities. The graph of time step t is the graph of phase
        t mod omega_j for every target variable j, so it is the same for all
        time steps with the same t mod L.

        Parameters
        ----------
        results : dict
            Output of run_pcmciomega.

        Returns
        -------
        graphs, p_matrices, val_matrices : arrays of shape
            (L, N, N, tau_max + 1). Entry ``[p]`` holds the results for the
            time steps t with t mod L = p.
        """
        omega = np.asarray(results['omega'], dtype='int')
        period = _lcm(omega)
        N = len(omega)
        tau_max_plus_one = results['graph'].shape[2]
        shape = (period, N, N, tau_max_plus_one)
        graphs = np.full(shape, '', dtype='<U3')
        p_matrices = np.ones(shape)
        val_matrices = np.zeros(shape)
        for p in range(period):
            for j in range(N):
                k = p % omega[j]
                graphs[p, :, j, :] = results['phase_graph'][k, :, j, :]
                p_matrices[p, :, j, :] = results['phase_p_matrix'][k, :, j, :]
                val_matrices[p, :, j, :] = \
                    results['phase_val_matrix'][k, :, j, :]
        return graphs, p_matrices, val_matrices
