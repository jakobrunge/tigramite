"""PC algorithm for time series."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

from __future__ import print_function
import numpy as np

from tigramite.pcmci_base import PCMCIbase
from tigramite.pcalg_engine import PCalgEngine
from tigramite._too_few_samples import reports_untestable
from tigramite.results import discovery_run
from tigramite.warning_codes import _warn


class PCalg(PCMCIbase, PCalgEngine):
    r"""PC algorithm for time series datasets.

    Runs the (order-independent) PC algorithm on the time series graph, with
    optional background knowledge via ``link_assumptions``, and returns the
    estimated CPDAG. It is the algorithm underlying the skeleton phase of
    PCMCIplus without the MCI step; see :meth:`run_pcalg`. For data without
    time order use ``run_non_timeseries_version_of('run_pcalg', ...)`` (the
    old :meth:`run_pcalg_non_timeseries_data` is deprecated).

    Parameters
    ----------
    dataframe : data object
        This is the Tigramite dataframe object. Among others, it has the
        attributes dataframe.values yielding a numpy array of shape (
        observations T, variables N) and optionally a mask of the same shape.
    cond_ind_test : conditional independence test object
        This can be ParCorr or other classes from
        ``tigramite.independence_tests`` or an external test passed as a
        callable. This test can be based on the class
        tigramite.independence_tests.CondIndTest.
    verbosity : int, optional (default: 0)
        Verbose levels 0, 1, ...

    Attributes
    ----------
    all_parents : dictionary
        Dictionary of form {0:[(0, -1), (3, -2), ...], 1:[], ...} containing
        the conditioning-parents estimated with the PC algorithm.
    val_min : dictionary
        Dictionary of form val_min[j][(i, -tau)] = float
        containing the minimum absolute test statistic value for each link
        estimated in the PC algorithm.
    pval_max : dictionary
        Dictionary of form pval_max[j][(i, -tau)] = float containing the
        maximum p-value for each link estimated in the PC algorithm.
    iterations : dictionary
        Dictionary containing further information on algorithm steps.
    N : int
        Number of variables.
    T : dict
        Time series sample length of dataset(s).
    """

    def __init__(self, dataframe,
                 cond_ind_test,
                 verbosity=0):

        # Init base class
        PCMCIbase.__init__(self, dataframe=dataframe,
                           cond_ind_test=cond_ind_test,
                           verbosity=verbosity)

    @discovery_run()
    @reports_untestable()
    def run_pcalg(self, 
                    selected_links=None, 
                    link_assumptions=None,
                    pc_alpha=0.01, 
                    tau_min=0,
                    tau_max=1, 
                    max_conds_dim=None, 
                    max_combinations=None,
                    lagged_parents=None, 
                    max_conds_py=None, 
                    max_conds_px=None,
                    max_conds_px_lagged=None,
                    mode='standard', 
                    contemp_collider_rule='majority',
                    conflict_resolution='automatic'):

        """Runs PC algorithm for time-lagged and contemporaneous causal
        discovery for time series.

        For ``mode='contemp_conds'`` this implements Steps 2-4 of the
        PCMCIplus method described in [5]. For ``mode='standard'`` this
        implements the standard PC algorithm adapted to time series.

        [5] J. Runge, Discovering contemporaneous and lagged causal relations
        in autocorrelated nonlinear time series datasets, UAI 2020.
        Corrected version: https://arxiv.org/abs/2003.03685v3

        Parameters
        ----------
        selected_links : dict or None
            Deprecated, replaced by link_assumptions
        link_assumptions : dict
            Dictionary of form {j:{(i, -tau): link_type, ...}, ...} specifying
            assumptions about links. This initializes the graph with entries
            graph[i,j,tau] = link_type. For example, graph[i,j,0] = '-->'
            implies that a directed link from i to j at lag 0 must exist.
            Valid link types are 'o-o', '-->', '<--'. In addition, the middle
            mark can be '?' instead of '-'. Then '-?>' implies that this link
            may not exist, but if it exists, its orientation is '-->'. Lagged
            links point forward in time: '<--' and '<?-' are invalid for
            them. Link assumptions need to be consistent, i.e., graph[i,j,0] = '-->'
            requires graph[j,i,0] = '<--' and acyclicity must hold. If a link
            does not appear in the dictionary, it is assumed absent. That is,
            if link_assumptions is not None, then all links have to be specified
            or the links are assumed absent.
        lagged_parents : dictionary
            Dictionary of form {0:[(0, -1), (3, -2), ...], 1:[], ...} containing
            additional conditions for each CI test. As part of PCMCIplus
            these are the superset of lagged parents estimated with the PC1
            algorithm.
        mode : {'standard', 'contemp_conds'}
            For ``mode='contemp_conds'`` this implements Steps 2-4 of the
            PCMCIplus method. For ``mode='standard'`` this implements the
            standard PC algorithm adapted to time series.
        tau_min : int, optional (default: 0)
            Minimum time lag to test.
        tau_max : int, optional (default: 1)
            Maximum time lag. Must be larger than or equal to tau_min.
        pc_alpha : float, optional (default: 0.01)
            Significance level.
        contemp_collider_rule : {'majority', 'conservative', 'none'}
            Rule for collider phase to use. See the paper for details. Only
            'majority' and 'conservative' lead to an order-independent
            algorithm. 'none' decides with the separating sets of the
            skeleton phase and runs no tests. A pair that link_assumptions
            declare as absent was never tested and has no separating set:
            with 'none', an unshielded triple over such a pair is left
            unoriented (it is listed in ambiguous_triples).
        conflict_resolution : bool or str, optional (default: 'automatic')
            How to handle contradictory orientations of contemporaneous
            links, which can arise from finite-sample errors or violated
            assumptions. For True, conflicting links are marked 'x-x' (as in
            Runge, 2020). For 'automatic', conflicts are resolved by
            reliability: orientations are committed in decreasing order of
            confidence, and a less reliable orientation never overrides a more
            reliable one (the ordering principle of BCCD, Claassen & Heskes,
            2012). The confidence of a collider arrowhead is the largest p-value
            among the accepted separating sets that exclude the middle node,
            i.e., its strongest separation (the collider ordering of PC-Max,
            Ramsey, 2016). An orientation by rules R1-R4 inherits the smallest
            confidence among its premise arrowheads; lagged arrowheads are
            certain by time order. No additional tests are run. With the
            'majority' or 'conservative' collider rule, both True and
            'automatic' are independent of the order of the variables. With a
            conditional independence oracle no conflicts arise, so both return
            the same graph. Two contradictory orientations of exactly equal
            confidence are marked 'x-x'; in practice these are rule conclusions
            whose premises are all lagged. With significance='fixed_thres' all
            p-values are 0 or 1, so collider confidences tie and collider
            conflicts are marked 'x-x' as for True. 'automatic' requires
            contemp_collider_rule in {'majority', 'conservative'}; with
            contemp_collider_rule='none' a warning is issued and True is used
            instead. For False, the first applicable rule wins, which is not
            order independent.
        max_conds_dim : int, optional (default: None)
            Maximum number of conditions to test. If None is passed, this
            number is unrestricted. It limits the conditioning sets of the
            skeleton phase and the subsets of the adjacencies that the
            collider rules 'majority' and 'conservative' test.
        max_combinations : int or None, optional (default: None)
            Maximum number of combinations of conditions of current cardinality
            to test. None means infinite, which is needed for consistency.
        max_conds_py : int, optional (default: None)
            Maximum number of lagged conditions of Y to use in MCI tests. If
            None is passed, this number is unrestricted.
        max_conds_px : int, optional (default: None)
            Maximum number of lagged conditions of X to use in MCI tests. If
            None is passed, this number is unrestricted.
        max_conds_px_lagged : int, optional (default: None)
            Maximum number of lagged conditions of X when X is lagged in MCI 
            tests. If None is passed, this number is equal to max_conds_px.

        Returns
        -------
        graph : array of shape [N, N, tau_max+1]
            Resulting causal graph, see description above for interpretation.
        val_matrix : array of shape [N, N, tau_max+1]
            Estimated matrix of test statistic values regarding adjacencies.
        p_matrix : array of shape [N, N, tau_max+1]
            Estimated matrix of p-values regarding adjacencies.
        sepsets : dictionary
            Separating sets. See paper for details.
        ambiguous_triples : list
            List of ambiguous triples. For the 'majority' and 'conservative'
            rules see the paper for details; for 'none' the unshielded
            triples over a pair that link_assumptions declare as absent.
        """
        if selected_links is not None:
            raise ValueError("selected_links is DEPRECATED, use link_assumptions instead.")

        conflict_resolution = self._resolve_conflict_resolution(
            contemp_collider_rule, conflict_resolution)

        # Sanity checks
        if pc_alpha is None:
            raise ValueError("pc_alpha=None not supported in PC algorithm, "
                             "choose 0 < pc_alpha < 1 (e.g., 0.01)")

        if mode not in ['contemp_conds', 'standard']:
            raise ValueError("mode must be either 'contemp_conds' or "
                             "'standard'")

        # Check the limits on tau
        self._check_tau_limits(tau_min, tau_max)
        # Set the selected links
        # _int_sel_links = self._set_sel_links(selected_links, tau_min, tau_max)
        _int_link_assumptions = self._set_link_assumptions(link_assumptions, tau_min, tau_max)

        if max_conds_dim is None:
            if mode == 'standard':
                max_conds_dim = self._set_max_condition_dim(max_conds_dim,
                                                            tau_min, tau_max)
            elif mode == 'contemp_conds':
                max_conds_dim = self.N

        if max_combinations is None:
            max_combinations = np.inf

        initial_graph = self._dict_to_graph(_int_link_assumptions, tau_max=tau_max)

        skeleton_results = self._pcalg_skeleton(
            initial_graph=initial_graph,
            lagged_parents=lagged_parents,
            mode=mode,
            pc_alpha=pc_alpha,
            tau_min=tau_min,
            tau_max=tau_max,
            max_conds_dim=max_conds_dim,
            max_combinations=max_combinations,
            max_conds_py=max_conds_py,
            max_conds_px=max_conds_px,
            max_conds_px_lagged=max_conds_px_lagged,
        )

        skeleton_graph = skeleton_results['graph']
        sepsets = skeleton_results['sepsets']

        # Now change assumed links marks
        skeleton_graph[skeleton_graph=='o?o'] = 'o-o'
        skeleton_graph[skeleton_graph=='-?>'] = '-->'
        skeleton_graph[skeleton_graph=='<?-'] = '<--'

        colliders_step_results = self._pcalg_colliders(
            graph=skeleton_graph,
            sepsets=sepsets,
            lagged_parents=lagged_parents,
            mode=mode,
            pc_alpha=pc_alpha,
            tau_max=tau_max,
            max_conds_py=max_conds_py,
            max_conds_px=max_conds_px,
            max_conds_px_lagged=max_conds_px_lagged,
            conflict_resolution=conflict_resolution,
            contemp_collider_rule=contemp_collider_rule,
            link_assumptions=_int_link_assumptions,
            max_conds_dim=max_conds_dim,
            )

        collider_graph = colliders_step_results['graph']
        ambiguous_triples = colliders_step_results['ambiguous_triples']

        final_graph = self._pcalg_rules_timeseries(
            graph=collider_graph,
            ambiguous_triples=ambiguous_triples,
            conflict_resolution=conflict_resolution,
            link_reliability=colliders_step_results.get('link_reliability'),
        )

        # Symmetrize p_matrix and val_matrix
        symmetrized_results = self.symmetrize_p_and_val_matrix(
                            p_matrix=skeleton_results['p_matrix'], 
                            val_matrix=skeleton_results['val_matrix'], 
                            link_assumptions=_int_link_assumptions,
                            conf_matrix=None)

        # Convert numerical graph matrix to string
        graph_str = final_graph # self.convert_to_string_graph(final_graph)

        pc_results = {
            'graph': graph_str,
            'p_matrix': symmetrized_results['p_matrix'],
            'val_matrix': symmetrized_results['val_matrix'],
            'sepsets': colliders_step_results['sepsets'],
            'ambiguous_triples': colliders_step_results['ambiguous_triples'],
        }

        if self.verbosity > 1:
            print("\n-----------------------------")
            print("PC algorithm finished.")
            print("-----------------------------")

        self.pc_results = pc_results
        return pc_results

    def run_pcalg_non_timeseries_data(self, pc_alpha=0.01,
                  max_conds_dim=None, max_combinations=None, 
                  contemp_collider_rule='majority',
                  conflict_resolution='automatic'):

        """Deprecated: use ``run_non_timeseries_version_of('run_pcalg', ...)``.

        Runs the PC algorithm for data without time order: the same as
        ``run_non_timeseries_version_of('run_pcalg', dict(pc_alpha=...,
        ...))`` (see :meth:`PCMCIbase.run_non_timeseries_version_of`), which
        also covers PCMCI+, LPCMCI, SVAR-FCI, SVAR-RFCI, TS-BOSS and
        J-PCMCI+. Emits a ``DeprecationWarning``.

        Parameters
        ----------
        pc_alpha : float, optional (default: 0.01)
            Significance level.
        contemp_collider_rule : {'majority', 'conservative', 'none'}
            Rule for collider phase to use. See the paper for details. Only
            'majority' and 'conservative' lead to an order-independent
            algorithm. 'none' decides with the separating sets of the
            skeleton phase and runs no tests. A pair that link_assumptions
            declare as absent was never tested and has no separating set:
            with 'none', an unshielded triple over such a pair is left
            unoriented (it is listed in ambiguous_triples).
        conflict_resolution : bool or str, optional (default: 'automatic')
            How to handle contradictory orientations of contemporaneous
            links, which can arise from finite-sample errors or violated
            assumptions. For True, conflicting links are marked 'x-x' (as in
            Runge, 2020). For 'automatic', conflicts are resolved by
            reliability: orientations are committed in decreasing order of
            confidence, and a less reliable orientation never overrides a more
            reliable one (the ordering principle of BCCD, Claassen & Heskes,
            2012). The confidence of a collider arrowhead is the largest p-value
            among the accepted separating sets that exclude the middle node,
            i.e., its strongest separation (the collider ordering of PC-Max,
            Ramsey, 2016). An orientation by rules R1-R4 inherits the smallest
            confidence among its premise arrowheads; lagged arrowheads are
            certain by time order. No additional tests are run. With the
            'majority' or 'conservative' collider rule, both True and
            'automatic' are independent of the order of the variables. With a
            conditional independence oracle no conflicts arise, so both return
            the same graph. Two contradictory orientations of exactly equal
            confidence are marked 'x-x'; in practice these are rule conclusions
            whose premises are all lagged. With significance='fixed_thres' all
            p-values are 0 or 1, so collider confidences tie and collider
            conflicts are marked 'x-x' as for True. 'automatic' requires
            contemp_collider_rule in {'majority', 'conservative'}; with
            contemp_collider_rule='none' a warning is issued and True is used
            instead. For False, the first applicable rule wins, which is not
            order independent.
        max_conds_dim : int, optional (default: None)
            Maximum number of conditions to test. If None is passed, this
            number is unrestricted. It limits the conditioning sets of the
            skeleton phase and the subsets of the adjacencies that the
            collider rules 'majority' and 'conservative' test.
        max_combinations : int or None, optional (default: None)
            Maximum number of combinations of conditions of current cardinality
            to test. None means infinite, which is needed for consistency.

        Returns
        -------
        graph : array of shape [N, N, 1]
            Resulting causal graph, see description above for interpretation.
        val_matrix : array of shape [N, N, 1]
            Estimated matrix of test statistic values regarding adjacencies.
        p_matrix : array of shape [N, N, 1]
            Estimated matrix of p-values regarding adjacencies.
        sepsets : dictionary
            Separating sets. See paper for details.
        ambiguous_triples : list
            List of ambiguous triples. For the 'majority' and 'conservative'
            rules see the paper for details; for 'none' the unshielded
            triples over a pair that link_assumptions declare as absent.
        """

        _warn('TG901', stacklevel=2, old="run_pcalg_non_timeseries_data",
              new="run_non_timeseries_version_of('run_pcalg', "
                  "dict(pc_alpha=...)), which also runs the other methods on "
                  "data without time order,")
        results = self.run_non_timeseries_version_of('run_pcalg', dict(
            pc_alpha=pc_alpha, max_conds_dim=max_conds_dim,
            max_combinations=max_combinations,
            contemp_collider_rule=contemp_collider_rule,
            conflict_resolution=conflict_resolution))
        self.pc_results = results
        return results
