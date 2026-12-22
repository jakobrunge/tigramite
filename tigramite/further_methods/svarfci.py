"""Tigramite causal discovery for time series."""

# Author: Andreas Gerhardus, Jakob Runge
#
# License: GNU General Public License v3.0

import numpy as np
from copy import deepcopy
from itertools import product, combinations

from ..pcmci_base import PCMCIbase
from .._pag_common import _PAGHelpers
from ._svar_common import _SVARHelpers
from tigramite._too_few_samples import reports_untestable
from tigramite.results import discovery_run


class SVARFCI(_SVARHelpers, _PAGHelpers, PCMCIbase):
    r"""SVAR-FCI causal discovery for time series datasets with latent
    confounders.

    Implements SVAR-FCI (Malinsky and Spirtes, 2018), the FCI algorithm
    adapted to stationary time series, as compared with LPCMCI in Gerhardus
    and Runge (2020). Compared to the original algorithm, this
    implementation

    1) assumes the absence of selection variables,
    2) is order-independent: the majority rule decides whether a node is in
       a separating set, and each orientation rule is applied to the entire
       graph with conflicting orientations marked 'x' before the graph is
       modified,
    3) concludes that X^i_{t-tau} and X^j_t (tau > 0) are adjacent if they
       are not m-separated by any subset of
       D-Sep(X^j_t, X^i_{t-tau}, M(G)), without additionally requiring this
       for D-Sep(X^i_{t-tau}, X^j_t, M(G)).

    The output is a partial ancestral graph (PAG) over the time window
    [t - tau_max, t] in the graph format of LPCMCI ('-->', '<->', 'o->',
    'o-o', 'x-x', ...).

    Ported from the code of Gerhardus and Runge (2020),
    https://github.com/jakobrunge/neurips2020. One defect of that code is
    corrected here: with a finite max_q_global, the search sets are sorted
    by the minimum test statistic of the pair in question, as it is at the
    start of an iteration of a removal phase. The original code read the
    entry of another pair, and values that had changed during the
    iteration, so that the graph depended on the order of the variables.
    With the default max_q_global = np.inf the results are those of the
    original code.

    References
    ----------
    - D. Malinsky and P. Spirtes. Causal structure learning from
      multivariate time series in settings with unmeasured
      confounding. Proceedings of the 2018 ACM SIGKDD Workshop on
      Causal Discovery, PMLR 92:23-47, 2018.
    - A. Gerhardus and J. Runge. High-recall causal discovery for
      autocorrelated time series with latent confounders. Advances in
      Neural Information Processing Systems 33, 2020.

    Parameters
    ----------
    dataframe : data object
        Tigramite dataframe object containing the time series dataset.
    cond_ind_test : conditional independence test object
        Conditional independence test to be used.
    verbosity : int, optional (default: 0)
        Verbose levels 0, 1, ...
    """

    def __init__(self, dataframe, cond_ind_test, verbosity=0):

        # Init base class
        PCMCIbase.__init__(self, dataframe=dataframe,
                           cond_ind_test=cond_ind_test,
                           verbosity=verbosity)

    @discovery_run()
    @reports_untestable()
    def run_svarfci(self,
                    link_assumptions = None,
                    tau_min = 0,
                    tau_max = 1,
                    pc_alpha = 0.01,
                    max_cond_px = 0,
                    max_p_global = np.inf,
                    max_p_dsep = np.inf,
                    max_q_global = np.inf,
                    max_pds_set = np.inf,
                    fix_all_edges_before_final_orientation = True):
        r"""Run the SVAR-FCI algorithm on the dataset and with the conditional independence test passed to the class constructor and with the options passed to this function.

        Parameters
        ----------
        link_assumptions : dict or None, optional (default: None)
            Background knowledge, as for LPCMCI: a two-level nested
            dictionary such that link_assumptions[j][(i, lag_i)], with
            lag_i in {-tau_max, ..., -tau_min}, is the type of the link from
            X^i_{t+lag_i} to X^j_t. '' means that the link is absent. A link
            with middle mark '-' (e.g. '-->', '<->', 'o-o') is known to
            exist and is not tested; with middle mark '?' (e.g. '-?>', 'o?o')
            it may be removed. Edge marks other than 'o' are kept. Links not
            specified are absent.
        tau_min : int, optional (default: 0)
            Minimum time lag. Links with smaller lags are removed.
        tau_max : int, optional (default: 1)
            Maximum time lag.
        pc_alpha : float, optional (default: 0.01)
            Significance level of the conditional independence tests.
        max_cond_px : int, optional (default: 0)
            For a pair (X^i_{t-tau}, X^j_t) with tau > 0, conditioning sets
            are taken from the adjacencies of X^i_{t-tau} only up to this
            cardinality.
        max_p_global : int or np.inf, optional (default: np.inf)
            Maximum cardinality of all conditioning sets.
        max_p_dsep : int or np.inf, optional (default: np.inf)
            Maximum cardinality of the conditioning sets in the second
            (D-Sep) removal phase.
        max_q_global : int or np.inf, optional (default: np.inf)
            Maximum number of conditioning sets tested per pair and
            cardinality.
        max_pds_set : int or np.inf, optional (default: np.inf)
            Links whose pds_t sets have more elements are not tested in the
            second removal phase.
        fix_all_edges_before_final_orientation : bool, optional (default: True)
            If one of the four previous limits is finite, the removal phases
            may stop before all remaining edges are known to be in the PAG.
            If True, the orientation rules are nevertheless applied to all
            edges; if False, only to those known to be in the PAG.
        Returns
        -------
        results : dictionary
            'graph': array of shape (N, N, tau_max+1) with the estimated
            links, e.g. graph[i, j, tau] = 'o->' for X^i_{t-tau} o-> X^j_t;
            'p_matrix': for each pair the maximum p-value over the
            conditional independence tests that were made to remove its
            link (the tests of the majority rule are not included);
            'val_matrix': the minimum absolute value of the test statistic
            over the same tests, without sign.
            The search for a separating set stops once one is found, so the
            entries of removed links can depend on the order of the
            variables. Links absent by assumption have p-value 1 and value
            0, known links that were never tested p-value 0 and value inf.
        """

        # Step 0: Initializations
        self._initialize(link_assumptions, tau_min, tau_max, pc_alpha, max_cond_px, max_p_global, max_p_dsep, max_q_global, max_pds_set, fix_all_edges_before_final_orientation)

        # Step 1: PC removal phase
        self._run_pc_removal_phase()

        # Step 2: D-Sep removal phase (including preliminary collider orientation phase)
        self._run_dsep_removal_phase()

        # Step 3: FCI orientation phase
        if self.fix_all_edges_before_final_orientation:
            self._fix_all_edges()

        self._run_fci_orientation_phase()   

        # Post processing
        if self.verbosity >= 1:
            print("Ambiguous triples", self.ambiguous_triples)
            print("Max pds set: {}\n".format(self.max_pds_set_found))

        self._fix_all_edges()
        self.graph = self._dict2graph()
        self.pval_max_matrix = self._dict_to_matrix(self.pval_max, self.tau_max, self.N, default = 0)
        self.val_min_matrix = self._dict_to_matrix(self.val_min, self.tau_max, self.N, default = 0)
        self.cardinality_matrix = self._dict_to_matrix(self.max_cardinality, self.tau_max, self.N, default = 0)

        # Build and return the results dictionary
        return {"graph": self.graph,
                "p_matrix": self.pval_max_matrix,
                "val_matrix": self.val_min_matrix}


    def _initialize(self,
                    link_assumptions,
                    tau_min,
                    tau_max,
                    pc_alpha,
                    max_cond_px,
                    max_p_global,
                    max_p_dsep,
                    max_q_global,
                    max_pds_set,
                    fix_all_edges_before_final_orientation):
        """Function for
            i)      saving the arguments passed to self.run_svarfci() as instance attributes
            ii)     initializing various memory variables for storing the current graph, sepsets etc.
            """

        # Save the arguments passed to self.run_svarfci()
        self.link_assumptions = deepcopy(link_assumptions)
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.pc_alpha = pc_alpha
        self.max_cond_px = max_cond_px
        self.max_p_global = max_p_global
        self.max_p_dsep = max_p_dsep
        self.max_q_global = max_q_global
        self.max_pds_set = max_pds_set
        self.fix_all_edges_before_final_orientation = fix_all_edges_before_final_orientation
        
        if isinstance(pc_alpha, (list, tuple, np.ndarray)):
            raise ValueError("pc_alpha must be a single float.")
        if pc_alpha < 0. or pc_alpha > 1:
            raise ValueError("Choose 0 <= pc_alpha <= 1")

        # Check the validity of tau_min, tau_max and 'link_assumptions'
        self._check_tau_min_tau_max()
        if self.link_assumptions is not None:
            self._check_link_assumptions()

        # Initialize the nested dictionary for storing the current graph.
        # Syntax: self.graph_dict[j][(i, -tau)] gives the string representing the link from X^i_{t-tau} to X^j_t
        self.graph_dict = {}
        for j in range(self.N):
            self.graph_dict[j] = {(i, 0): "o?o" for i in range(self.N) if j != i}
            self.graph_dict[j].update({(i, -tau): "o?>" for i in range(self.N) for tau in range(1, self.tau_max + 1)})

        # Initialize the nested dictionary for storing separating sets
        # Syntax: self.sepsets[j][(i, -tau)] stores separating sets of X^i_{t-tau} to X^j_t. For tau = 0, i < j.
        self.sepsets = {j: {(i, -tau): set() for i in range(self.N) for tau in range(self.tau_max + 1) if (tau > 0 or i < j)} for j in range(self.N)}

        # Initialize dictionaries for storing known ancestorships, non-ancestorships, and ambiguous ancestorships
        # Syntax: self.def_ancs[j] contains the set of all known ancestors of X^j_t. Equivalently for the others
        self.def_ancs = {j: set() for j in range(self.N)}
        self.def_non_ancs = {j: set() for j in range(self.N)}
        self.ambiguous_ancestorships = {j: set() for j in range(self.N)}

        # Initialize nested dictionaries for saving the minimum test statistic among all conditional independence tests of a given pair of variables, the maximum p-values, as well as the maximal cardinality of the known separating sets.
        # Syntax: As for self.sepsets
        self._val_min_sort = None
        self.val_min = {j: {(i, -tau): float("inf") for i in range(self.N) for tau in
                                range(self.tau_max + 1) if (tau > 0 or i < j)} for j in range(self.N)}
        self.pval_max = {j: {(i, -tau): 0 for i in range(self.N) for tau in
                                range(self.tau_max + 1) if (tau > 0 or i < j)} for j in range(self.N)}
        self.max_cardinality = {j: {(i, -tau): 0 for i in range(self.N) for tau in
                                range(self.tau_max + 1) if (tau > 0 or i < j)} for j in range(self.N)}
                                                  
        # Initialize a nested dictionary for caching pds-sets
        # Syntax: As for self.sepsets
        self._pds_t = {(j, -tau_j): {} for j in range(self.N) for tau_j in range(self.tau_max + 1)}

        # Initialize a set for memorizing ambiguous triples
        self.ambiguous_triples = set()

        # Initialize a variable for remembering the maximal cardinality among all calculated pds-sets
        self.max_pds_set_found = -1

        ################################################################################################
        # Only relevant for use with oracle CI
        self._oracle = False
        ################################################################################################

        # Apply the restrictions imposed by tau_min and by 'link_assumptions'
        self._fixed_adjacencies = set()
        self._assumed_marks = {}
        self._apply_tau_min_restriction()
        if self.link_assumptions is not None:
            self._apply_link_assumptions()

        # Return
        return True


    def _run_pc_removal_phase(self):
        """Run the first removal phase of the FCI algorithm adapted to stationary time series. This is essentially the skeleton phase of the PC algorithm"""

        # Verbose output
        if self.verbosity >= 1:
            print("\n=======================================================")
            print("=======================================================")
            print("Starting preliminary removal phase")

        # Iterate until convergence
        # p_pc is the cardinality of the conditioning set
        p_pc = 0
        while True:

            ##########################################################################################################
            ### Run the next removal iteration #######################################################################

            # Verbose output
            if self.verbosity >= 1:
                if p_pc == 0:
                    print("\nStarting test phase\n")
                print("p = {}".format(p_pc))

            # If self.max_q_global is finite, the search sets of this iteration are sorted by the minimum test statistics
            # at its start, see _freeze_val_min(). (In the code of Gerhardus and Runge (2020) the values change during the
            # iteration, so that the order depends on the order of the variables.)
            if not np.isinf(self.max_q_global):
                self._freeze_val_min()

            # Variable to check for convergence
            has_converged = True

            # Variable for keeping track of edges marked for removal
            to_remove = {j: {} for j in range(self.N)}

            # Iterate through all links
            for (i, j, lag_i) in product(range(self.N), range(self.N), range(-self.tau_max, 1)):

                # Decode the triple (i, j, lag_i) into pairs of variables (X, Y)
                X = (i, lag_i)
                Y = (j, 0)

                ######################################################################################################
                ### Exclusion of links ###############################################################################

                # Exclude the current link if ...
                # ... X = Y
                if lag_i == 0 and i == j:
                    continue
                # ... X > Y (so, in fact, we don't distinguish between both directions of the same edge)
                if self._is_smaller(Y, X):
                    continue

                # Get the current link from X to Y
                link = self._get_link(X, Y)

                # Also exclude the current link if ...
                # ... X and Y are not adjacent anymore
                if link == "":
                    continue
                # ... X and Y are known to be adjacent ('link_assumptions')
                if link[1] == "-":
                    continue
                
                ######################################################################################################
                ### Preparation of PC search sets ####################################################################

                # Search for separating sets in the non-future adjacencies of Y, without X and Y themselves
                S_search_YX = self._get_non_future_adj([Y]).difference({X, Y})

                # Search for separating sets in the non-future adjacencies of X, without X and Y themselves, always if X and Y are contemporaneous or if specified by self.max_cond_px
                test_X = True if (lag_i == 0 or (self.max_cond_px > 0 and self.max_cond_px >= p_pc)) else False
                if test_X:

                    S_search_XY = self._get_non_future_adj([X]).difference({X, Y})

                ######################################################################################################
                ### Check whether the link needs testing #############################################################

                # If there are less than p_pc elements in the search sets, the link does not need further testing
                if len(S_search_YX) < p_pc and (not test_X or len(S_search_XY) < p_pc):
                    continue

                # Force-quit while loop when p_pc exceeds the specified limits
                if p_pc > self.max_p_global:
                    continue

                # This link does need testing. Therefore, the algorithm has not converged yet
                has_converged = False
            
                ######################################################################################################
                ### Tests for conditional independence ###############################################################

                # If self.max_q_global is finite, the below for loop may be broken earlier. To still guarantee order independence, the set from which the potential separating sets are created is ordered in an order independent way. Here, the elements of S_search_YX are ordered according to their minimal test statistic with Y
                if not np.isinf(self.max_q_global):
                    S_search_YX = self._sort_search_set(S_search_YX, Y)

                # q_count counts the number of conditional independence tests made for subsets of S_search_YX
                q_count = 0

                # Run through all cardinality p_pc subsets of S_search_YX
                for Z in combinations(S_search_YX, p_pc):

                    # Stop testing if the number of tests exceeds the bound specified by self.max_q_global
                    q_count = q_count + 1
                    if q_count > self.max_q_global:
                        break

                    # Test conditional independence of X and Y given Z. Correspondingly update self.val_min, self.pval_max, and self.max_cardinality
                    val, pval, dependent = self.cond_ind_test.run_test(X = [X], Y = [Y], Z = list(Z), tau_max = self.tau_max, alpha_or_thres = self.pc_alpha)

                    if self.verbosity >= 2:
                        print("    %s _|_ %s  |  S_pc = %s: val = %.2f / pval = % .4f" %
                            (X, Y, ' '.join([str(z) for z in list(Z)]), val, pval))

                    self._update_val_min(X, Y, val)
                    self._update_pval_max(X, Y, pval)
                    self._update_cardinality(X, Y, len(Z))

                    # Check whether the test result was significant
                    if not dependent:

                        # Mark the edge from X to Y for removal, save Z as separating set
                        to_remove[Y[0]][X] = True
                        self._save_sepset(X, Y, (frozenset(Z), ""))
    
                        # Verbose output
                        if self.verbosity >= 1:
                            print("({},{:2}) {:11} {} given {}".format(X[0], X[1], "independent", Y, Z))

                        # Break the for loop
                        break
            
                # Run through all cardinality p_pc subsets of S_search_XY
                if test_X:

                    if not np.isinf(self.max_q_global):
                        S_search_XY = self._sort_search_set(S_search_XY, X)

                    q_count = 0
                    for Z in combinations(S_search_XY, p_pc):

                        q_count = q_count + 1
                        if q_count > self.max_q_global:
                            break

                        val, pval, dependent = self.cond_ind_test.run_test(X = [X], Y = [Y], Z = list(Z), tau_max = self.tau_max, alpha_or_thres = self.pc_alpha)

                        if self.verbosity >= 2:
                            print("    %s _|_ %s  |  S_pc = %s: val = %.2f / pval = % .4f" %
                                (X, Y, ' '.join([str(z) for z in list(Z)]), val, pval))

                        self._update_val_min(X, Y, val)
                        self._update_pval_max(X, Y, pval)
                        self._update_cardinality(X, Y, len(Z))

                        if not dependent:

                            to_remove[Y[0]][X] = True
                            self._save_sepset(X, Y, (frozenset(Z), ""))
        
                            if self.verbosity >= 1:
                                print("({},{:2}) {:11} {} given {}".format(X[0], X[1], "independent", Y, Z))

                            break

            # end for (i, j, lag_i) in product(range(self.N), range(self.N), range(-self.tau_max, 1))
            self._unfreeze_val_min()

            ##########################################################################################################
            ### Remove edges marked for removal in to_remove #########################################################

            # Remove edges
            for j in range(self.N):
                for (i, lag_i) in to_remove[j].keys():

                    self._write_link((i, lag_i), (j, 0), "", verbosity = self.verbosity)

            # Verbose output
            if self.verbosity >= 1:
                    print("\nTest phase complete")

            ##########################################################################################################
            ### Check for convergence ################################################################################
        
            if has_converged:
                # If no link needed testing, this algorithm has converged. Therefore, break the while loop
                break
            else:
                # At least one link needed testing, this algorithm has not yet converged. Therefore, increase p_pc
                p_pc = p_pc + 1

        # end while True

        # Verbose output
        if self.verbosity >= 1:
            print("\nPreliminary removal phase complete")
            print("\nGraph:\n--------------------------------")
            self._print_graph_dict()
            print("--------------------------------")

        # Return
        return True


    def _run_dsep_removal_phase(self):
        """Run the second removal phase of the FCI algorithm, including the preliminary collider orientation that is necessary for determining pds-sets"""

        # Verbose output
        if self.verbosity >= 1:
            print("\n=======================================================")
            print("=======================================================")
            print("Starting final removal phase")

        # Make the preliminary orientations that are necessary for determining pds_t sets
        self._run_orientation_phase(rule_list = [["R-00-d"]], voting = "Majority-Preliminary")

        # Remember all edges that have not been fully tested due to self.max_pds_set, self.max_q_global or self.max_p_global
        self._cannot_fix = set()

        # Iterate until convergence
        # p_pc is the cardinality of the conditioning set
        p_pc = 0
        while True:

            ##########################################################################################################
            ### Run the next removal iteration #######################################################################

            # Verbose output
            if self.verbosity >= 1:
                if p_pc == 0:
                    print("\nStarting test phase\n")
                print("p = {}".format(p_pc))

            # If self.max_q_global is finite, the search sets of this iteration are sorted by the minimum test statistics
            # at its start, see _freeze_val_min(). (In the code of Gerhardus and Runge (2020) the values change during the
            # iteration, so that the order depends on the order of the variables.)
            if not np.isinf(self.max_q_global):
                self._freeze_val_min()

            # Variable to check for convergence
            has_converged = True

            # Variable for keeping track of edges marked for removal
            to_remove = {j: {} for j in range(self.N)}

            # Iterate through all links
            for (i, j, lag_i) in product(range(self.N), range(self.N), range(-self.tau_max, 1)):

                # Decode the triple (i, j, lag_i) into pairs of variables (X, Y)
                X = (i, lag_i)
                Y = (j, 0)

                ######################################################################################################
                ### Exclusion of links ###############################################################################

                # Exclude the current link if ...
                # ... X = Y
                if lag_i == 0 and i == j:
                    continue
                # ... X > Y
                if self._is_smaller(Y, X):
                    continue

                # Get the current link
                link = self._get_link(X, Y)

                # Also exclude the current link if ...
                # ... X and Y are not adjacent anymore
                if link == "":
                    continue
                # ... X and Y are adjacent in the true MAG
                if link[1] == "-":
                    continue

                ######################################################################################################
                ### Preparation of PC search sets ####################################################################

                # Verbose output
                if self.verbosity >= 2:
                    print("_get_pds_t ")

                # Search for separating sets in pds_t(Y, X)
                S_search_YX = self._get_pds_t(Y, X)

                # Search for separating sets in pds_t(X, Y) always if X and Y are contemporaneous or if specified by self.max_cond_px
                test_X = True if (lag_i == 0 or (self.max_cond_px > 0 and self.max_cond_px >= p_pc)) else False
                if test_X:
                    S_search_XY = self._get_pds_t(X, Y)

                # If the pds_t sets exceed the specified bounds, do not test this link. Remember that the link has not been fully tested
                if len(S_search_YX) > self.max_pds_set or (test_X and len(S_search_XY) > self.max_pds_set):
                    self._cannot_fix.add((X, Y))
                    continue

                ######################################################################################################
                ### Check whether the link needs testing #############################################################

                # If there are less than p_pc elements in the search set(s), the link does not need further testing. X and Y are adjacent in the true MAG, unless the link has not been fully tested
                if len(S_search_YX) < p_pc and (not test_X or len(S_search_XY) < p_pc):
                    if (X, Y) not in self._cannot_fix:
                        self._write_link(X, Y, link[0] + "-" + link[2], verbosity = self.verbosity)
                    continue

                # Force-quit while loop when p_pc exceeds the specified limits
                if p_pc > self.max_p_global or p_pc > self.max_p_dsep:
                    continue

                # Since this link does need testing, the algorithm has not converged yet
                has_converged = False

                ######################################################################################################
                ### Tests for conditional independence ###############################################################

                # Verbose output
                if self.verbosity >= 1:
                    print("for S_pc in combinations(S_search_YX, p_pc)")
            
                # If self.max_q_global is finite, the below for loop may be broken earlier. To still guarantee order independence, the set from which the potential separating sets are created is ordered in an order independent way. Here, the elements of S_search_YX are ordered according to their minimal test statistic with Y
                if not np.isinf(self.max_q_global):
                    S_search_YX = self._sort_search_set(S_search_YX, Y)

                # q_count counts the number of conditional independence tests made for subsets of S_search_YX
                q_count = 0

                # Run through all cardinality p_pc subsets of S_search_YX
                for Z in combinations(S_search_YX, p_pc):

                    # Stop testing if the number of tests exceeds the bound specified by self.max_q_global. Remember that the link has not been fully tested
                    q_count = q_count + 1
                    if q_count > self.max_q_global:
                        self._cannot_fix.add((X, Y))
                        break

                    # Test conditional independence of X and Y given Z. Correspondingly update self.val_min, self.pval_max, and self.max_cardinality
                    val, pval, dependent = self.cond_ind_test.run_test(X = [X], Y = [Y], Z = list(Z), tau_max = self.tau_max, alpha_or_thres = self.pc_alpha)

                    if self.verbosity >= 2:
                        print("    %s _|_ %s  |  S_pc = %s: val = %.2f / pval = % .4f" %
                            (X, Y, ' '.join([str(z) for z in list(Z)]), val, pval))

                    self._update_val_min(X, Y, val)
                    self._update_pval_max(X, Y, pval)
                    self._update_cardinality(X, Y, len(Z))

                    # Check whether the test result was significant
                    if not dependent:

                        # Mark the edge from X to Y for removal and save sepset
                        to_remove[Y[0]][X] = True
                        self._save_sepset(X, Y, (frozenset(Z), ""))
    
                        # Verbose output
                        if self.verbosity >= 1:
                            print("({},{:2}) {:11} {} given {}".format(X[0], X[1], "independent", Y, Z))

                        # Break the for loop
                        break

                if test_X:

                    if self.verbosity >= 1:
                        print("for S_pc in combinations(S_search_XY, p_pc)")

                    if not np.isinf(self.max_q_global):
                        S_search_XY = self._sort_search_set(S_search_XY, X)

                    q_count = 0
                    for Z in combinations(S_search_XY, p_pc):

                        q_count = q_count + 1
                        if q_count > self.max_q_global:
                            self._cannot_fix.add((X, Y))
                            break

                        val, pval, dependent = self.cond_ind_test.run_test(X = [X], Y = [Y], Z = list(Z), tau_max = self.tau_max, alpha_or_thres = self.pc_alpha)

                        if self.verbosity >= 2:
                            print("    %s _|_ %s  |  S_pc = %s: val = %.2f / pval = % .4f" %
                                (X, Y, ' '.join([str(z) for z in list(Z)]), val, pval))

                        # Update val_min and pval_max
                        self._update_val_min(X, Y, val)
                        self._update_pval_max(X, Y, pval)
                        self._update_cardinality(X, Y, len(Z))

                        if not dependent:

                            to_remove[Y[0]][X] = True
                            self._save_sepset(X, Y, (frozenset(Z), ""))
        
                            if self.verbosity >= 1:
                                print("({},{:2}) {:11} {} given {}".format(X[0], X[1], "independent", Y, Z))

                            break

            # end for (i, j, lag_i) in product(range(self.N), range(self.N), range(-self.tau_max, 1))
            self._unfreeze_val_min()

            ##########################################################################################################
            ### Remove edges marked for removal in to_remove #########################################################

            # Remove edges
            for j in range(self.N):
                for (i, lag_i) in to_remove[j].keys():

                    self._write_link((i, lag_i), (j, 0), "", verbosity = self.verbosity)

            # Verbose output
            if self.verbosity >= 1:
                    print("\nTest phase complete")

            ##########################################################################################################
            ### Check for convergence ################################################################################
        
            if has_converged:
                # If no link needed testing, this algorithm has converged. Therefore, break the while loop
                break
            else:
                # At least one link needed testing, this algorithm has not yet converged. Therefore, increase p_pc
                p_pc = p_pc + 1

        # end while True

        # Undo all preliminary collider orientations, except for the edge
        # marks fixed by 'link_assumptions'
        self._unorient_all_edges()
        self._reapply_link_assumption_marks()
        self.def_non_ancs = {j: set() for j in range(self.N)}

        # Verbose output
        if self.verbosity >= 1:
            print("\nFinal removal phase complete")
            print("\nGraph:\n--------------------------------")
            self._print_graph_dict()
            print("--------------------------------")

        # Return
        return True


    def _run_fci_orientation_phase(self):
        """Run the final orientation phase of the FCI algorithm"""

        # Verbose output
        if self.verbosity >= 1:
            print("\n=======================================================")
            print("=======================================================")
            print("Starting FCI orientation phase")

        # Orient colliders
        self._run_orientation_phase(rule_list = [["R-00-d"]], voting = "Majority-Final")

        # Exhaustively apply the other relevant orientation rules. Rules 5, 6 and 7 are not relevant because by assumption there are no selection variables
        self._run_orientation_phase(rule_list = [["R-01"], ["R-02"], ["R-03"], ["R-04"], ["R-08"], ["R-09"], ["R-10"]], voting = "Majority-Final")

        # Verbose output
        if self.verbosity >= 1:
            print("\nFCI orientation phase complete")
            print("\nFinal graph:\n--------------------------------")
            print("--------------------------------")
            self._print_graph_dict()
            print("--------------------------------")
            print("--------------------------------\n")

        # Return
        return True

    ########################################################################################################################
    ########################################################################################################################
    ########################################################################################################################

    def _run_orientation_phase(self, rule_list, voting):
        """Function for exhaustive application of the orientation rules specified by rule_list. The argument voting specifies the rule with which it is decided whether B is in the separating set of A and C, where A - B - C is an unshielded triple"""

        # Verbose output
        if self.verbosity >= 1:
            print("\nStarting orientation phase")
            print("with rule list: ", rule_list)

        # Run through all priority levels of rule_list
        idx = 0
        while idx <= len(rule_list) - 1:

            # Some rules require that self._graph_full_dict is updated. Therefore, initialize this variable once the while loop (re)-starts at the first priority level
            if idx == 0:
                self._initialize_full_graph()

            ###########################################################################################################
            ### Rule application ######################################################################################

            # Get the current rules
            current_rules = rule_list[idx]

            # Prepare a list to remember marked orientations
            to_orient = []

            # Run through all current rules
            for rule in current_rules:

                # Verbose output
                if self.verbosity >= 1:
                    print("\n{}:".format(rule))

                # Exhaustively apply the rule to the graph...
                orientations = self._apply_rule(rule, voting)

                # Verbose output
                if self.verbosity >= 1:
                    for ((i, j, lag_i), new_link) in set(orientations):
                        print("{:10} ({},{:2}) {:3} ({},{:2}) ==> ({},{:2}) {:3} ({},{:2}) ".format("Marked:", i, lag_i, self._get_link((i, lag_i), (j, 0)), j, 0,i, lag_i, new_link, j, 0))
                    if len(orientations) == 0:
                        print("Found nothing")

                # ... and stage the results for orientation and removal
                to_orient.extend(orientations)

            ###########################################################################################################
            ### Aggregation of marked orientations ####################################################################

            new_ancs = {j: set() for j in range(self.N)}
            new_non_ancs = {j: set() for j in range(self.N)}

            # Run through all of the nested dictionary
            for ((i, j, lag_i), new_link) in to_orient:

                # The old link
                old_link = self._get_link((i, lag_i), (j, 0))

                # Assert that no later variable is marked as an ancestor of a preceding variable
                assert not (lag_i > 0 and new_link[2] == "-")

                # New ancestral relation of (i, lag_i) to (j, 0)
                if new_link[0] == "-" and old_link[0] != "-":
                    new_ancs[j].add((i, lag_i))
                elif new_link[0] == "<" and old_link[0] != "<":
                    new_non_ancs[j].add((i, lag_i))
                
                # New ancestral relation of (j, 0) to (i, lag_i == 0)
                if lag_i == 0:
                    if new_link[2] == "-" and old_link[2] != "-":
                        new_ancs[i].add((j, 0))
                    elif new_link[2] == ">" and old_link[2] != ">":
                        new_non_ancs[i].add((j, 0))

            ###########################################################################################################
            ### Update ancestral information and determine next step ##################################################

            # Update ancestral information. The function called includes conflict resolution
            restart = self._apply_new_ancestral_information(new_non_ancs, new_ancs)

            # If any useful new information was found, go back to idx = 0, else increase idx by 1
            idx = 0 if restart == True else idx + 1

        # end  while idx <= len(rule_list) - 1
        # The algorithm has converged

        # Verbose output
        if self.verbosity >= 1:
            print("\nOrientation phase complete")

        # Return
        return True


    def _get_pds_t(self, A, B):
        """Return pds_t(A, B) according to the current graph"""

        # Unpack A and B, then assert that at least one of them is at lag 0
        var_A, lag_A = A
        var_B, lag_B = B
        assert lag_A == 0 or lag_B == 0

        # If pds_t(A, B) is in memory, return from memory
        memo = self._pds_t[A].get(B) 
        if memo is not None:
            return memo

        # Else, re-compute it with breadth-first search according to the current graph
        visited = set()
        start_from = {((var, lag + lag_A), A) for (var, lag) in self.graph_full_dict[var_A].keys() if lag + lag_A >= -self.tau_max and lag + lag_A <= 0}

        while start_from:

            new_start_from = set()

            for (current_node, previous_node) in start_from:
                visited.add((current_node, previous_node))

                for (var, lag) in self.graph_full_dict[current_node[0]]:

                    next_node = (var, lag + current_node[1])
                    if next_node[1] < -self.tau_max:
                        continue
                    if next_node[1] > 0:
                        continue
                    if (next_node, current_node) in visited:
                        continue
                    if next_node == previous_node:
                        continue
                    if self._get_link(next_node, previous_node) == "" and (self._get_link(previous_node, current_node)[2] == "o" or self._get_link(next_node, current_node)[2] == "o"):
                        continue

                    new_start_from.add((next_node, current_node))

            start_from = new_start_from

        # Cache results and return
        res = {node for (node, _) in visited if node != A and node != B}
        self.max_pds_set_found = max(self.max_pds_set_found, len(res))
        self._pds_t[A][B] = res
        return self._pds_t[A][B]


    def _unorient_all_edges(self):
        """Remove all orientations, except the non-ancestorships implied by time order"""

        for j in range(self.N):
                for (i, lag_i) in self.graph_dict[j].keys():

                    link = self._get_link((i, lag_i), (j, 0))
                    if len(link) > 0:
                        if lag_i == 0:
                            new_link = "o" + link[1] + "o"
                        else:
                            new_link = "o" + link[1] + ">"
                        self.graph_dict[j][(i, lag_i)] = new_link


    def _apply_rule(self, rule, voting):
        """Call the orientation-removal-rule specified by the string argument rule. Pass on voting."""

        if rule == "R-00-d":
            return self._apply_R00(voting)
        elif rule == "R-01":
            return self._apply_R01(voting)
        elif rule == "R-02":
            return self._apply_R02()
        elif rule == "R-03":
            return self._apply_R03(voting)
        elif rule == "R-04":
            return self._apply_R04(voting)
        elif rule == "R-08":
            return self._apply_R08()
        elif rule == "R-09":
            return self._apply_R09(voting)
        elif rule == "R-10":
            return self._apply_R10(voting)


    def _B_not_in_SepSet_AC(self, A, B, C, voting):
        """Return True if B is not in the separating set of A and C. If voting = 'Majority-Preliminary', this is done according to the standard majority rule, and True is also returned if no separating set is found. If voting = 'Majority-Final', A-B-C is marked as an ambiguous triple and False is returned if no separating set is found or if B is in exactly half of them."""

        # Treat A - B - C as the same triple as C - B - A
        # Convention: A is before C or, if they are contemporaneous, the index of A is smaller than that of C
        if C[1] < A[1] or (C[1] == A[1] and C[0] < A[0]):
            return self._B_not_in_SepSet_AC(C, B, A, voting)

        ################################################################################################
        # Only relevant for use with oracle CI
        if self._oracle:
            return self._B_not_in_SepSet_AC_given_answers[((A[0], A[1] - C[1]), (B[0], B[1] - C[1]), (C[0], 0))]
        ################################################################################################

        # If the triple is ambiguous, immediately return False
        if (A, B, C) in self.ambiguous_triples or (C, B, A) in self.ambiguous_triples:
            return False

        # Remember all separating sets that we will find
        all_sepsets = set()

        # Test for independence given all subsets of non-future adjacencies of A
        adj_A = self._get_non_future_adj([A]).difference({A, C})
        adj_C = self._get_non_future_adj([C]).difference({A, C})

        # Depending on the self.max_cond_px and self.max_p_global, determine the maximal cardinality of subsets of adj_A that are tested
        if A[1] < C[1]:
            max_p_A = min([len(adj_A), self.max_cond_px, self.max_p_global]) + 1
        else:
            max_p_A = min([len(adj_A), self.max_p_global]) + 1

        # If self.max_q_global is finite, order adj_A and adj_C according to self.val_min to guarantee order independence
        if not np.isinf(self.max_q_global):
            adj_A = self._sort_search_set(adj_A, A)
            adj_C = self._sort_search_set(adj_C, C)

        # Shift lags
        adj_A = [(var, lag - C[1]) for (var, lag) in adj_A]
        adj_C = [(var, lag - C[1]) for (var, lag) in adj_C]
        X = (A[0], A[1] - C[1])
        Y = (C[0], 0)

        # Test for independence given subsets of non-future adjacencies of A
        for p in range(max_p_A):

            # Count the number of tests made at this value of p
            q_count = 0

            for Z_raw in combinations(adj_A, p):

                # Break if the maximal number of tests specified by self.max_q_global has been exceeded
                q_count = q_count + 1
                if q_count > self.max_q_global:
                    break

                # Prepare the conditioning set
                Z = {node for node in Z_raw if node != X and node != Y}

                # Test for conditional independence of X and Y given Z
                val, pval, dependent = self.cond_ind_test.run_test(X = [X], Y = [Y], Z = list(Z), tau_max = self.tau_max, alpha_or_thres = self.pc_alpha)

                if self.verbosity >= 2:
                    print("BnotinSepSetAC(A):    %s _|_ %s  |  Z = %s: val = %.2f / pval = % .4f" %
                        (X, Y, ' '.join([str(z) for z in list(Z)]), val, pval))

                # Check whether the test result was significant. If yes, remember Z as separating set
                if not dependent:
                    all_sepsets.add(frozenset(Z))

        # Test for independence given subsets of non-future adjacencies of C
        for p in range(min(len(adj_C), self.max_p_global) + 1):

            q_count = 0
            for Z_raw in combinations(adj_C, p):

                q_count = q_count + 1
                if q_count > self.max_q_global:
                    break

                Z = {node for node in Z_raw if node != X and node != Y}

                val, pval, dependent = self.cond_ind_test.run_test(X = [X], Y = [Y], Z = list(Z), tau_max = self.tau_max, alpha_or_thres = self.pc_alpha)

                if self.verbosity >= 2:
                    print("BnotinSepSetAC(C):    %s _|_ %s  |  Z = %s: val = %.2f / pval = % .4f" %
                        (X, Y, ' '.join([str(z) for z in list(Z)]), val, pval))

                if not dependent:
                    all_sepsets.add(frozenset(Z))

        # Count number of sepsets and number of sepsets that contain B
        n_sepsets = len(all_sepsets)
        n_sepsets_with_B = len([1 for Z in all_sepsets if (B[0], B[1] - C[1]) in Z])

        # Determine the answer
        if voting == "Majority-Preliminary":

            # Return True if no separating set was found or if at least one separating set was found and B is in less than half of them, else False
            return True if (n_sepsets == 0 or 2*n_sepsets_with_B < n_sepsets) else False

        elif voting == "Majority-Final":

            # Return True if at least one separating set was found and B is in less than half of them, False if at least one separating set has been found and B is in more than half of them, else mark the triple as ambiguous
            if n_sepsets == 0 or 2*n_sepsets_with_B == n_sepsets:

                #######################################################
                #for (Z, _) in self._get_sepsets(A, C):
                #    return False if B in Z else True
                #######################################################

                self.ambiguous_triples.add((A, B, C))
                return False
            elif 2*n_sepsets_with_B < n_sepsets:
                return True
            else:
                return False

        else:

            assert False


    def _B_in_SepSet_AC(self, A, B, C, voting):
        """Return True if B is in the separating set of A and C. This is done according to the standard majority rule"""

        # Treat A - B - C as the same triple as C - B - A
        # Convention: A is before C or, if they are contemporaneous, the index of A is smaller than that of C
        if C[1] < A[1] or (C[1] == A[1] and C[0] < A[0]):
            return self._B_in_SepSet_AC(C, B, A, voting)

        ################################################################################################
        # Only relevant for use with oracle CI
        if self._oracle:
            return not self._B_not_in_SepSet_AC_given_answers[((A[0], A[1] - C[1]), (B[0], B[1] - C[1]), (C[0], 0))]
        ################################################################################################

        if (A, B, C) in self.ambiguous_triples or (C, B, A) in self.ambiguous_triples:
            return False

        # This function must only be called from the final orientation phase
        if voting != "Majority-Final":
            assert False

        # Remember all separating sets that we will find
        all_sepsets = set()

        # Get the non-future adjacencies of A and C
        adj_A = self._get_non_future_adj([A]).difference({A, C})
        adj_C = self._get_non_future_adj([C]).difference({A, C})

        # Depending on the self.max_cond_px and self.max_p_global, determine the maximal cardinality of subsets of adj_A that are tested
        if A[1] < C[1]:
            max_p_A = min([len(adj_A), self.max_cond_px, self.max_p_global]) + 1
        else:
            max_p_A = min([len(adj_A), self.max_p_global]) + 1

        if not np.isinf(self.max_q_global):
            adj_A = self._sort_search_set(adj_A, A)
            adj_C = self._sort_search_set(adj_C, C)

        # Shift lags
        adj_A = [(var, lag - C[1]) for (var, lag) in adj_A]
        adj_C = [(var, lag - C[1]) for (var, lag) in adj_C]
        X = (A[0], A[1] - C[1])
        Y = (C[0], 0)

        # Test for independence given subsets of non-future adjacencies of A
        for p in range(max_p_A):

            # Count the number of tests made at this value of p
            q_count = 0

            for Z_raw in combinations(adj_A, p):

                # Break if the maximal number of tests specified by self.max_q_global has been exceeded
                q_count = q_count + 1
                if q_count > self.max_q_global:
                    break

                # Prepare the conditioning set
                Z = {node for node in Z_raw if node != X and node != Y}

                # Test conditional independence of X and Y given Z
                val, pval, dependent = self.cond_ind_test.run_test(X = [X], Y = [Y], Z = list(Z), tau_max = self.tau_max, alpha_or_thres = self.pc_alpha)

                if self.verbosity >= 2:
                    print("BinSepSetAC(A):    %s _|_ %s  |  Z = %s: val = %.2f / pval = % .4f" %
                        (X, Y, ' '.join([str(z) for z in list(Z)]), val, pval))

                # Check whether the test result was significant. If yes, remember Z as separating set
                if not dependent:
                    all_sepsets.add(frozenset(Z))

        # Test for independence given subsets of non-future adjacencies of C
        for p in range(min(len(adj_C), self.max_p_global) + 1):

            q_count = 0
            for Z_raw in combinations(adj_C, p):

                q_count = q_count + 1
                if q_count > self.max_q_global:
                    break

                Z = {node for node in Z_raw if node != X and node != Y}

                val, pval, dependent = self.cond_ind_test.run_test(X = [X], Y = [Y], Z = list(Z), tau_max = self.tau_max, alpha_or_thres = self.pc_alpha)

                if self.verbosity >= 2:
                    print("BinSepSetAC(C):    %s _|_ %s  |  Z = %s: val = %.2f / pval = % .4f" %
                        (X, Y, ' '.join([str(z) for z in list(Z)]), val, pval))

                if not dependent:
                    all_sepsets.add(frozenset(Z))

        # Count number of sepsets and number of sepsets that contain B
        n_sepsets = len(all_sepsets)
        n_sepsets_with_B = len([1 for Z in all_sepsets if (B[0], B[1] - C[1]) in Z])

        # Return False if at least one separating set was found and B is in less than half of them, True if at least one separating set has been found and B is in more than half of them, else mark the triple as ambiguous
        if n_sepsets == 0 or 2*n_sepsets_with_B == n_sepsets:

            #######################################################
            #for (Z, _) in self._get_sepsets(A, C):
            #    return True if B in Z else False
            #######################################################

            self.ambiguous_triples.add((A, B, C))
            return  False
        elif 2*n_sepsets_with_B < n_sepsets:
            return False
        else:
            return True

    ########################################################################################################################
    ########################################################################################################################
    ########################################################################################################################

    def _apply_R00(self, voting):
        """Return all orientations implied by orientation rule R-00-d"""

        # Build the output list
        out = []

        # Find all graphical structures that the rule applies to
        if voting == "Majority-Preliminary":
            triples_1 = self._find_triples(pattern_ij='**o', pattern_jk='o**', pattern_ik='')
            triples_2 = self._find_triples(pattern_ij='**>', pattern_jk='o**', pattern_ik='')
            all_appropriate_triples = set(triples_1).union(set(triples_2))
        else:
            triples_1 = self._find_triples(pattern_ij='*-o', pattern_jk='o-*', pattern_ik='')
            triples_2 = self._find_triples(pattern_ij='*->', pattern_jk='o-*', pattern_ik='')
            all_appropriate_triples = set(triples_1).union(set(triples_2))            

        # Run through all appropriate graphical structures
        for (A, B, C) in all_appropriate_triples:

            if self.verbosity >= 2:
                print("R00: ", (A, B, C))

            # Check whether the rule applies
            if self._B_not_in_SepSet_AC(A, B, C, voting):
                # Prepare the new links and append them to the output

                if self.verbosity >= 2:
                    print("   --> not in sepset ")

                # From C to B
                link_CB = self._get_link(C, B)
                new_link_CB = link_CB[0] + link_CB[1] + ">"
                out.append(self._get_pair_key_and_new_link(C, B, new_link_CB))

                # If needed, also from A to B
                link_AB = self._get_link(A, B)
                if link_AB[2] == "o":
                    new_link_AB = link_AB[0] + link_AB[1] + ">"
                    out.append(self._get_pair_key_and_new_link(A, B, new_link_AB))

        # Return the output list
        return out


    def _apply_R01(self, voting):
        """Return all orientations implied by orientation rule R-01"""

        # Build the output list
        out = []

        # Find all graphical structures that the rule applies to
        all_appropriate_triples = self._find_triples(pattern_ij='*->', pattern_jk='o-+', pattern_ik='')

        # Run through all appropriate graphical structures
        for (A, B, C) in all_appropriate_triples:

            if self.verbosity >= 2:
                print("R01: ", (A, B, C))

            # Check whether the rule applies
            if self._B_in_SepSet_AC(A, B, C, voting):

                if self.verbosity >= 2:
                    print(" --> in sepset ")

                # Prepare the new link from B to C and append it to the output list
                link_BC = self._get_link(B, C)
                new_link_BC = "-" + link_BC[1] + ">"
                out.append(self._get_pair_key_and_new_link(B, C, new_link_BC))

        # Return the output list
        return out


    def _apply_R02(self):
        """Return all orientations implied by orientation rule R-02"""

        # Build the output list
        out = []

        # Find all graphical structures that the rule applies to
        all_appropriate_triples = set(self._find_triples(pattern_ij='-->', pattern_jk='*->', pattern_ik='+-o'))
        all_appropriate_triples = all_appropriate_triples.union(set(self._find_triples(pattern_ij='*->', pattern_jk='-->', pattern_ik='+-o')))

        # Run through all appropriate graphical structures
        for (A, B, C) in all_appropriate_triples:

            # The rule applies to all relevant graphical structures. Therefore, prepare the new link and append it to the output list
            link_AC = self._get_link(A, C)
            new_link_AC = link_AC[0] + link_AC[1] + ">"
            out.append(self._get_pair_key_and_new_link(A, C, new_link_AC))

        # Return the output list
        return out


    def _apply_R03(self, voting):
        """Return all orientations implied by orientation rule R-03"""

        # Build the output list
        out = []

        # Find all graphical structures that the rule applies to
        all_appropriate_quadruples = self._find_quadruples(pattern_ij='*->', pattern_jk='<-*', pattern_ik='', 
                                                           pattern_il='+-o', pattern_jl='o-+', pattern_kl='+-o')

        # Run through all appropriate graphical structures
        for (A, B, C, D) in all_appropriate_quadruples:

            # Check whether the rule applies
            if self._B_in_SepSet_AC(A, D, C, voting):

                # Prepare the new link from D to B and append it to the output list
                link_DB = self._get_link(D, B)
                new_link_DB = link_DB[0] + link_DB[1] + ">"
                out.append(self._get_pair_key_and_new_link(D, B, new_link_DB))

        # Return the output list
        return out


    def _apply_R04(self, voting):
        """Return all orientations implied by orientation rule R-04"""

        # Build the output list
        out = []

        # Find all relevant triangles W-V-Y
        all_appropriate_triples = self._find_triples(pattern_ij='<-*', pattern_jk='o-+', pattern_ik='-->')

        # Run through all of these triangles
        for triple in all_appropriate_triples:

            (W, V, Y) = triple

            # Get the current link from W to V, which we will need below
            link_WV = self._get_link(W, V)

            # Find all discriminating paths for this triangle
            # Note: To guarantee order independence, we check all discriminating paths. Alternatively, we could check the rule for all shortest such paths
            discriminating_paths =  self._get_R4_discriminating_paths(triple, max_length = np.inf)

            # Run through all discriminating paths
            for path in discriminating_paths:

                # Get the end point node
                X_1 = path[-1]

                # Check which of the two cases of the rule we are in, then append the appropriate new links to the output list
                if self._B_in_SepSet_AC(X_1, V, Y, voting):
                    # New link from V to Y
                    out.append(self._get_pair_key_and_new_link(V, Y, "-->"))

                elif link_WV != "<-x" and self._B_not_in_SepSet_AC(X_1, V, Y, voting):
                    # New link from V to Y
                    out.append(self._get_pair_key_and_new_link(V, Y, "<->"))

                    # If needed, also the new link from W to V
                    if link_WV != "<->":
                        out.append(self._get_pair_key_and_new_link(W, V, "<->"))

        # Return the output list
        return out

    def _apply_R08(self):
        """Return all orientations implied by orientation rule R-08"""

        # Build the output list
        out = []

        # Find all graphical structures that the rule applies to
        all_appropriate_triples = self._find_triples(pattern_ij='-->', pattern_jk='-->', pattern_ik='o-+')

        # Run through all appropriate graphical structures
        for (A, B, C) in all_appropriate_triples:

            # The rule applies to all relevant graphical structures. Therefore, prepare the new link and append it to the output list
            link_AC = self._get_link(A, C)
            new_link_AC = "-" + link_AC[1] + ">"
            out.append(self._get_pair_key_and_new_link(A, C, new_link_AC))

        # Return the output list
        return out


    def _apply_R09(self, voting):
        """Return all orientations implied by orientation rule R-09"""

        # Build the output list
        out = []

        # Find unshielded triples B_1 o--*--o A o--*--> C or B_1 <--*--o A o--*--> C or B_1 <--*-- A o--*--> C 
        all_appropriate_triples = set(self._find_triples(pattern_ij='o-o', pattern_jk='o->', pattern_ik=''))
        all_appropriate_triples = all_appropriate_triples.union(set(self._find_triples(pattern_ij='<-o', pattern_jk='o->', pattern_ik='')))
        all_appropriate_triples = all_appropriate_triples.union(set(self._find_triples(pattern_ij='<--', pattern_jk='o->', pattern_ik='')))

        # Run through all these triples
        for (B_1, A, C) in all_appropriate_triples:

            # Check whether A is in SepSet(B_1, C), else the rule does not apply
            if not self._B_in_SepSet_AC(B_1, A, C, voting):
                continue

            # Although we do not yet know whether the rule applies, we here determine the new form of the link from A to C if the rule does apply
            link_AC = self._get_link(A, C)
            new_link_AC = "-" + link_AC[1] + ">"
            pair_key, new_link = self._get_pair_key_and_new_link(A, C, new_link_AC)

            # For the search of uncovered potentially directed paths from B_1 to C, determine the initial pattern as dictated by the link from A to B_1
            first_link = self._get_link(A, B_1)
            if self._match_link(pattern='o*o', link=first_link):
                initial_allowed_patterns = ['-->', 'o->', 'o-o']
            elif self._match_link(pattern='o->', link=first_link) or self._match_link(pattern='-->', link=first_link):
                initial_allowed_patterns = ['-->']

            # Find all uncovered potentially directed paths from B_1 to C
            uncovered_pd_paths = self._get_potentially_directed_uncovered_paths_fci(B_1, C, initial_allowed_patterns)

            # Run through all of these paths and check i) whether the node adjacent to B_1 is non-adjacent to A, ii) whether condition iv) of the rule antecedent is true. If there is any such path, then the link can be oriented
            for upd_path in uncovered_pd_paths:

                # Is the node adjacent to B_1 non-adjacent to A (this implies that there are at least three nodes on the path, because else the node adjacent to B_1 is C) and is A not part of the path?
                if len(upd_path) < 3 or A in upd_path or self._get_link(A, upd_path[1]) != "":
                    continue

                # If the link from A to B_1 is into B_1, condition iv) is true
                if first_link[2] == ">":
                    # Mark the link from A to C for orientation, break the for loop to continue with the next triple
                    out.append((pair_key, new_link))
                    break

                # If the link from A to B_1 is not into B_1, we need to check whether B_1 is in SepSet(A, X) where X is the node on upd_path next to B_1
                if not self._B_in_SepSet_AC(A, B_1, upd_path[1], voting):
                    # Continue with the next upd_path
                    continue

                # Now check whether rule iv) for all triples on upd_path
                path_qualifies = True
                for i in range(len(upd_path) - 2):
                    # We consider the unshielded triples upd_path[i] - upd_path[i+1] - upd_path[i+2]

                    # If the link between upd_path[i] and upd_path[i+1] is into the latter, condition iv) is true
                    left_link = self._get_link(upd_path[i], upd_path[i+1])
                    if left_link[2] == ">":
                        # The path qualifies, break the inner for loop
                        break

                    # If not, then we need to continue with checking whether upd_path[i+1] in SepSet(upd_path[i], upd_path[i+2])
                    if not self._B_in_SepSet_AC(upd_path[i], upd_path[i+1], upd_path[i+2], voting):
                        # The path does not qualify, break the inner for loop
                        path_qualifies = False
                        break

                # The path qualifies, mark the edge from A to C for orientation and break the outer for loop to continue with the next triple
                if path_qualifies:
                    out.append((pair_key, new_link))
                    break

                # The path does not qualify, continue with the next upd_path

            # end for upd_path in uncovered_pd_paths
        # end for (B_1, A, C) in all_appropriate_triples

        # Return the output list
        return out


    def _apply_R10(self, voting):
        """Return all orientations implied by orientation rule R-10"""

        # Build the output list
        out = []

        # Find all triples A o--> C <-- P_C
        all_appropriate_triples = set(self._find_triples(pattern_ij='o->', pattern_jk='<--', pattern_ik=''))
        all_appropriate_triples = all_appropriate_triples.union(set(self._find_triples(pattern_ij='o->', pattern_jk='<--', pattern_ik='***')))

        # Collect all triples for the given pair (A, C)
        triple_sorting_dict = {}
        for (A, C, P_C) in all_appropriate_triples:
            if triple_sorting_dict.get((A, C)) is None:
                triple_sorting_dict[(A, C)] = [P_C]
            else:
                triple_sorting_dict[(A, C)].append(P_C)

        # Run through all (A, C) pairs
        for (A, C) in triple_sorting_dict.keys():

            # Find all uncovered potentially directed paths from A to C through any of the P_C nodes
            relevant_paths = []
            for P_C in triple_sorting_dict[(A, C)]:
                for upd_path in self._get_potentially_directed_uncovered_paths_fci(A, P_C, ['-->', 'o->', 'o-o']):

                    # Run through all of these paths and check i) whether the second to last element is not adjacent to C (this requires it to have at least three nodes, because else the second to last element would be A) and ii) whether the left edge of any 3-node sub-path is into the middle node or, if not, whether the middle node is in the separating set of the two end-point nodes (of the 3-node) sub-path and iii) whether C is not element of the path. If path meets these conditions, add its second node (the adjacent to A) to the set second_nodes

                    if len(upd_path) < 3 or C in upd_path or self._get_link(upd_path[-2], C) != "":
                        continue

                    upd_path.append(C)

                    path_qualifies = True
                    for i in range(len(upd_path) - 2):
                        # We consider the unshielded triples upd_path[i] - upd_path[i+1] - upd_path[i+2]

                        # If the link between upd_path[i] and upd_path[i+1] is into the latter, the path qualifies
                        left_link = self._get_link(upd_path[i], upd_path[i+1])
                        if left_link[2] == ">":
                            # The path qualifies, break the inner for loop
                            break

                        # If not, then we need to continue with checking whether upd_path[i+1] in SepSet(upd_path[i], upd_path[i+2])
                        if not self._B_in_SepSet_AC(upd_path[i], upd_path[i+1], upd_path[i+2], voting):
                            # The path does not qualify, break the inner for loop
                            path_qualifies = False
                            break

                    # The path qualifies, add it to relevant_paths and continue with the next upd_path
                    if path_qualifies:
                        relevant_paths.append(upd_path)

                # The path does not qualify, continue with the next upd_path

                # end for upd_path in self._get_potentially_directed_uncovered_paths_fci(A, P_C, ['-->', 'o->', 'o-o'])
            # end for P_C in triple_sorting_dict[(A, C)]

            # Find all second nodes on the relevant paths
            second_nodes = list({path[1] for path in relevant_paths})

            # Check whether there is any pair of non-adjacent nodes in second_nodes, such that A is in their separating set. If yes, mark the link from A to C for orientation
            for i, j in product(range(len(second_nodes)), range(len(second_nodes))):

                if i < j and self._get_link(second_nodes[i], second_nodes[j]) == "" and self._B_in_SepSet_AC(second_nodes[i], A, second_nodes[j], voting):
                    # Append new link and break the for loop
                    link_AC = self._get_link(A, C)
                    new_link_AC = "-" + link_AC[1] + ">"
                    out.append(self._get_pair_key_and_new_link(A, C, new_link_AC))
                    break

        # end for (A, C) in triple_sorting_dict.keys()

        # Return the output list
        return out

    ########################################################################################################################
    ########################################################################################################################
    ########################################################################################################################

    def _get_potentially_directed_uncovered_paths_fci(self, start_node, end_node, initial_allowed_patterns):
        """Find all potentially directed uncovered paths from start_node to end_node whose first link takes one of the forms specified by initial_allowed_patterns"""

        assert start_node != end_node

        # Function for recursive search of potentially directed uncovered paths
        def _search(end_node, path_taken, allowed_patterns):

            # print(path_taken)

            # List for outputting potentially directed uncovered paths
            paths = []

            # The last visited node becomes the new start_node
            start_node = path_taken[-1]

            # Base case: End node has been reached
            if start_node == end_node:
                paths.append(path_taken)

            # Recursive build case
            else:
                # Run through the adjacencies of start_node
                #for next_node in self.graph_full_dict[start_node[0]]:
                for (var, lag) in self.graph_full_dict[start_node[0]].keys():

                    next_node = (var, lag + start_node[1])

                    # Consider only nodes that ...
                    # ... are within the allowed time frame
                    if next_node[1] < -self.tau_max or next_node[1] > 0:
                        continue
                    # ... have not been visited yet
                    if next_node in path_taken:
                        continue
                    # ... are non-adjacent to the node before start_node
                    if len(path_taken) >= 2 and self._get_link(path_taken[-2], next_node) != "":
                        continue
                    # ... are not part of an ambiguous triple
                    if len(path_taken) >= 2 and ((path_taken[-2], start_node, next_node) in self.ambiguous_triples or (next_node, start_node, path_taken[-2]) in self.ambiguous_triples):
                        continue
                    # ... whose link with start_node matches one of the allowed patterns
                    link = self._get_link(start_node, next_node)
                    if not any([self._match_link(pattern = pattern, link = link) for pattern in allowed_patterns]):
                        continue

                    # Determine the allowed patterns for the next recursive call
                    if self._match_link(pattern='o-o', link=link):
                        new_allowed_patters = ["o-o", "o->", "-->"]
                    elif self._match_link(pattern='o->', link=link) or self._match_link(pattern='-->', link=link):
                        new_allowed_patters = ["-->"]

                    # Determine the new path taken
                    new_path_taken = path_taken[:] + [next_node]

                    # Recursive call
                    paths.extend(_search(end_node, new_path_taken, new_allowed_patters))

            # Output list of potentially directed uncovered paths
            return paths

        # end def _search(end_node, path_taken, allowed_patterns)

        # Output potentially directed uncovered paths
        paths = _search(end_node, [start_node], initial_allowed_patterns)
        return [path for path in paths if len(path) > 2]

