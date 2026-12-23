"""Shared machinery of the PC-type causal discovery methods for time series."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

from __future__ import print_function
import warnings
import itertools
from collections import defaultdict
from copy import deepcopy
import numpy as np
from tigramite.independence_tests.independence_tests_base import (
    _call_model_selection_criterion)
from tigramite._too_few_samples import reports_untestable
from tigramite.results import discovery_run
from tigramite.warning_codes import _warn

def resolved_conflict_resolution(contemp_collider_rule, conflict_resolution):
    """Value of conflict_resolution used with this collider rule:
    'automatic' needs the p-values of the 'majority' or 'conservative' rule
    and falls back to True for the 'none' rule (or None)."""
    if (conflict_resolution == 'automatic'
            and (contemp_collider_rule is None
                 or contemp_collider_rule == 'none')):
        return True
    return conflict_resolution


def _create_nested_dictionary(depth=0, lowest_type=dict):
    """Create a series of nested dictionaries to a maximum depth.  The first
    depth - 1 nested dictionaries are defaultdicts, the last is a normal
    dictionary.

    Parameters
    ----------
    depth : int
        Maximum depth argument.
    lowest_type: callable (optional)
        Type contained in leaves of tree.  Ex: list, dict, tuple, int, float ...
    """
    new_depth = depth - 1
    if new_depth <= 0:
        return defaultdict(lowest_type)
    return defaultdict(lambda: _create_nested_dictionary(new_depth))


def _nested_to_normal(nested_dict):
    """Transforms the nested default dictionary into standard dictionaries

    Parameters
    ----------
    nested_dict : default dictionary of default dictionaries of ... etc.
    """
    if isinstance(nested_dict, defaultdict):
        nested_dict = {k: _nested_to_normal(v) for k, v in nested_dict.items()}
    return nested_dict


def _separation_confidence(pvals):
    """Confidence of an orientation that is asserted by accepted
    independence tests (used by ``conflict_resolution='automatic'``).

    The confidence is the largest p-value among the given tests, i.e. the
    strongest separation that supports the decision; larger means more
    reliable. Ranking collider orientations by this value is the ordering
    used by PC-Max (Ramsey 2016, arXiv:1610.00378). ``None``/NaN p-values are
    ignored; if no valid p-value remains, the confidence is ``-inf`` (least
    reliable). The value is a symmetric function of the p-values and hence
    does not depend on the order of the variables.

    Parameters
    ----------
    pvals : iterable of float or None
        p-values of the accepted (independent) tests supporting the decision.

    Returns
    -------
    confidence : float
        Largest valid p-value, or ``-inf`` if there is none.
    """
    valid = [float(p) for p in pvals
             if p is not None and not np.isnan(p)]
    return max(valid) if valid else -np.inf


class PCalgEngine:
    r"""Machinery shared by the PC-type time series methods.

    This mixin holds everything that is common to the PC-type causal
    discovery classes :class:`tigramite.pcmci.PCMCI`,
    :class:`tigramite.pcalg.PCalg`, :class:`tigramite.pcmciplus.PCMCIplus` and
    :class:`tigramite.jpcmciplus.JPCMCIplus`:

    * the PC1 condition-selection algorithm (:meth:`run_pc1_phase`) and its
      helpers,
    * the skeleton, collider and orientation-rule engine of the PC algorithm
      for time series (all private ``_pcalg_*`` methods),
    * the helpers that turn p-value / test statistic matrices into graphs and
      print results.

    The mixin has no ``__init__`` and is not meant to be instantiated on its
    own: it relies on the attributes (``dataframe``, ``cond_ind_test``, ``N``,
    ...) that :class:`tigramite.pcmci_base.PCMCIbase` sets up. It contains no
    ``run_pcmci``, ``run_pcalg`` or ``run_pcmciplus``: those belong to the
    respective method classes, so that a class exposes exactly the methods
    that belong to its algorithm.
    """

    def _iter_conditions(self, parent, conds_dim, all_parents):
        """Yield next condition.

        Yields next condition from lexicographically ordered conditions.

        Parameters
        ----------
        parent : tuple
            Tuple of form (i, -tau).
        conds_dim : int
            Cardinality in current step.
        all_parents : list
            List of form [(0, -1), (3, -2), ...].

        Yields
        -------
        cond :  list
            List of form [(0, -1), (3, -2), ...] for the next condition.
        """
        all_parents_excl_current = [p for p in all_parents if p != parent]
        for cond in itertools.combinations(all_parents_excl_current, conds_dim):
            yield list(cond)

    def _sort_parents(self, parents_vals):
        """Sort current parents according to test statistic values.

        Sorting is from strongest to weakest absolute values.

        Parameters
        ---------
        parents_vals : dict
            Dictionary of form {(0, -1):float, ...} containing the minimum test
            statistic value of a link.

        Returns
        -------
        parents : list
            List of form [(0, -1), (3, -2), ...] containing sorted parents.
        """
        if self.verbosity > 1:
            print("\n    Sorting parents in decreasing order with "
                  "\n    weight(i-tau->j) = min_{iterations} |val_{ij}(tau)| ")
        # Get the absolute value for all the test statistics
        abs_values = {k: np.abs(parents_vals[k]) for k in list(parents_vals)}
        return sorted(abs_values, key=abs_values.get, reverse=True)

    def _print_link_info(self, j, index_parent, parent, num_parents,
                         already_removed=False):
        """Print info about the current link being tested.

        Parameters
        ----------
        j : int
            Index of current node being tested.
        index_parent : int
            Index of the current parent.
        parent : tuple
            Standard (i, tau) tuple of parent node id and time delay
        num_parents : int
            Total number of parents.
        already_removed : bool
            Whether parent was already removed.
        """
        link_marker = {True:"o?o", False:"-?>"}

        abstau = abs(parent[1])
        if self.verbosity > 1:
            print("\n    Link (%s % d) %s %s (%d/%d):" % (
                self.var_names[parent[0]], parent[1], link_marker[abstau==0],
                self.var_names[j],
                index_parent + 1, num_parents))

            if already_removed:
                print("    Already removed.")

    def _print_cond_info(self, Z, comb_index, pval, val):
        """Print info about the condition

        Parameters
        ----------
        Z : list
            The current condition being tested.
        comb_index : int
            Index of the combination yielding this condition.
        pval : float
            p-value from this condition.
        val : float
            value from this condition.
        """
        var_name_z = ""
        for i, tau in Z:
            var_name_z += "(%s % .2s) " % (self.var_names[i], tau)
        if len(Z) == 0: var_name_z = "()"
        print("    Subset %d: %s gives pval = %.5f / val = % .3f" %
              (comb_index, var_name_z, pval, val))

    def _print_a_pc_result(self, nonsig, conds_dim, max_combinations):
        """Print the results from the current iteration of conditions.

        Parameters
        ----------
        nonsig : bool
            Indicate non-significance.
        conds_dim : int
            Cardinality of the current step.
        max_combinations : int
            Maximum number of combinations of conditions of current cardinality
            to test.
        """
        # Start with an indent
        print_str = "    "
        # Determine the body of the text
        if nonsig:
            print_str += "Non-significance detected."
        elif conds_dim > max_combinations:
            print_str += "Still subsets of dimension" + \
                         " %d left," % (conds_dim) + \
                         " but q_max = %d reached." % (max_combinations)
        else:
            print_str += "No conditions of dimension %d left." % (conds_dim)
        # Print the message
        print(print_str)

    def _print_converged_pc_single(self, converged, j, max_conds_dim):
        """
        Print statement about the convergence of the PC1 phase for a single variable.

        Parameters
        ----------
        converged : bool
            True if convergence was reached.
        j : int
            Variable index.
        max_conds_dim : int
            Maximum number of conditions to test.
        """
        if converged:
            print("\nAlgorithm converged for variable %s" %
                  self.var_names[j])
        else:
            print(
                "\nAlgorithm not yet converged, but max_conds_dim = %d"
                " reached." % max_conds_dim)

    def _run_pc1_phase_single(self, j,
                              link_assumptions_j=None,
                              tau_min=1,
                              tau_max=1,
                              save_iterations=False,
                              pc_alpha=0.2,
                              max_conds_dim=None,
                              max_combinations=1):
        """Lagged PC algorithm for estimating lagged parents of a single variable.

        Parameters
        ----------
        j : int
            Variable index.
        link_assumptions_j : dict
            Link assumptions of variable j, i.e., the entry j of the
            dictionary of form {j:{(i, -tau): link_type, ...}, ...} specifying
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
            or the links are assumed absent. If None, all lagged links from
            tau_min to tau_max are tested.
        tau_min : int, optional (default: 1)
            Minimum time lag to test. Useful for variable selection in
            multi-step ahead predictions. Must be greater than zero.
        tau_max : int, optional (default: 1)
            Maximum time lag. Must be larger than or equal to tau_min.
        save_iterations : bool, optional (default: False)
            Whether to save iteration step results such as conditions used.
        pc_alpha : float, optional (default: 0.2)
            Significance level in algorithm. The optimization over a list of
            values (or None) is done in run_pc1_phase.
        max_conds_dim : int, optional (default: None)
            Maximum number of conditions to test. If None is passed, this number
            is unrestricted.
        max_combinations : int, optional (default: 1)
            Maximum number of combinations of conditions of current cardinality
            to test in PC1 step.

        Returns
        -------
        parents : list
            List of estimated parents.
        val_min : dict
            Dictionary of form {(0, -1):float, ...} containing the minimum absolute
            test statistic value of a link.
        val_dict : dict
            Dictionary of form {(0, -1):float, ...} containing the test
            statistic value of a link at its maximum p-value.
        pval_max : dict
            Dictionary of form {(0, -1):float, ...} containing the maximum
            p-value of a link across different conditions.
        iterations : dict
            Dictionary containing further information on algorithm steps.
        """

        if pc_alpha < 0. or pc_alpha > 1.:
            raise ValueError("Choose 0 <= pc_alpha <= 1")

        # Initialize the dictionaries for the pval_max, val_dict, val_min
        # results
        pval_max = dict()
        val_dict = dict()
        val_min = dict()
        if link_assumptions_j is None:
            link_assumptions_j = self._set_link_assumptions(
                None, tau_min, tau_max, remove_contemp=True)[j]
        # Initialize the parents values from the selected links, copying to
        # ensure this initial argument is unchanged.
        parents = []
        for itau in link_assumptions_j:
            link_type = link_assumptions_j[itau]
            if itau != (j, 0) and link_type not in ['<--', '<?-']:
                parents.append(itau)

        val_dict = {(p[0], p[1]): None for p in parents}
        pval_max = {(p[0], p[1]): None for p in parents}

        # Define a nested defaultdict of depth 4 to save all information about
        # iterations
        iterations = _create_nested_dictionary(4)
        # Ensure tau_min is at least 1
        tau_min = max(1, tau_min)

        # Loop over all possible condition dimensions
        max_conds_dim = self._set_max_condition_dim(max_conds_dim,
                                                    tau_min, tau_max)
        # Iteration through increasing number of conditions, i.e. from 
        # [0, max_conds_dim] inclusive
        converged = False
        # Track whether the most recently completed sweep removed any parent.
        # A removal-free sweep at cardinality len(parents)-1 tests every parent
        # against exactly the rest of the final set (a single condition, so
        # max_combinations never blocks it) and thereby certifies the set. A
        # sweep *with* removals shrinks the pool, so the convergence criterion
        # len(parents)-1 < conds_dim can fire before that full-set test ever
        # happens, leaving in a non-parent whose only separating subset was
        # never reached (the PC1 bug).
        removals_last_sweep = False
        conds_dim = 0
        while conds_dim <= max_conds_dim:
            # (Re)initialize the list of non-significant links
            nonsig_parents = list()
            # Check if the algorithm has converged. Only assert convergence once
            # the final parent set has actually been tested, i.e. when the last
            # completed sweep removed nothing. If the criterion is reached right
            # after a sweep that removed parents, the survivors were tested only
            # against the pre-removal pool, so re-test them at len(parents)-1
            # (against the now-final set) rather than converge prematurely.
            if len(parents) - 1 < conds_dim:
                if not removals_last_sweep or len(parents) == 0:
                    converged = True
                    break
                conds_dim = len(parents) - 1
                if conds_dim > max_conds_dim:
                    break
            # Print information about the condition dimension
            if self.verbosity > 1:
                print("\nTesting condition sets of dimension %d:" % conds_dim)

            # Iterate through all possible pairs (that have not converged yet)
            for index_parent, parent in enumerate(parents):
                # Print info about this link
                if self.verbosity > 1:
                    self._print_link_info(j, index_parent, parent, len(parents))
                # Iterate through all possible combinations
                nonsig = False
                for comb_index, Z in \
                        enumerate(self._iter_conditions(parent, conds_dim,
                                                        parents)):
                    # Break if we try too many combinations
                    if comb_index >= max_combinations:
                        break
                    # Perform independence test
                    if link_assumptions_j[parent] == '-->':
                        val = 1.
                        pval = 0.
                        dependent = True
                    else:
                        val, pval, dependent = self.cond_ind_test.run_test(X=[parent],
                                                    Y=[(j, 0)],
                                                    Z=Z,
                                                    tau_max=tau_max,
                                                    alpha_or_thres=pc_alpha,
                                                    )
                    # Print some information if needed
                    if self.verbosity > 1:
                        self._print_cond_info(Z, comb_index, pval, val)
                    # Keep track of maximum p-value and minimum estimated value
                    # for each pair (across any condition)
                    val_min[parent] = \
                        min(np.abs(val), val_min.get(parent,
                                                            float("inf")))

                    if pval_max[parent] is None or pval > pval_max[parent]:
                        pval_max[parent] = pval
                        val_dict[parent] = val

                    # Save the iteration if we need to
                    if save_iterations:
                        a_iter = iterations['iterations'][conds_dim][parent]
                        a_iter[comb_index]['conds'] = deepcopy(Z)
                        a_iter[comb_index]['val'] = val
                        a_iter[comb_index]['pval'] = pval
                    # Delete link later and break while-loop if non-significant
                    if not dependent: #pval > pc_alpha:
                        nonsig_parents.append((j, parent))
                        nonsig = True
                        break

                # Print the results if needed
                if self.verbosity > 1:
                    self._print_a_pc_result(nonsig,
                                            conds_dim, max_combinations)

            # Remove non-significant links
            for _, parent in nonsig_parents:
                del val_min[parent]
            # Record whether this (completed) sweep removed any parent; used
            # below to decide whether the final parent set still needs testing.
            removals_last_sweep = len(nonsig_parents) > 0
            # Return the parents list sorted by the test metric so that the
            # updated parents list is given to the next cond_dim loop
            parents = self._sort_parents(val_min)
            # Print information about the change in possible parents
            if self.verbosity > 1:
                print("\nUpdating parents:")
                self._print_parents_single(j, parents, val_min, pval_max)
            # Advance to the next condition dimension.
            conds_dim += 1

        # Print information about if convergence was reached
        if self.verbosity > 1:
            self._print_converged_pc_single(converged, j, max_conds_dim)
        # Return the results
        return {'parents': parents,
                'val_min': val_min,
                'val_dict': val_dict,
                'pval_max': pval_max,
                'iterations': _nested_to_normal(iterations)}

    def _print_pc_params(self, link_assumptions, tau_min, tau_max, pc_alpha,
                         max_conds_dim, max_combinations):
        """Print the setup of the current PC1 phase run.

        Parameters
        ----------
        link_assumptions : dict or None
            Dictionary of form specifying which links should be tested.
        tau_min : int, default: 1
            Minimum time lag to test.
        tau_max : int, default: 1
            Maximum time lag to test.
        pc_alpha : float or list of floats
            Significance level in algorithm.
        max_conds_dim : int
            Maximum number of conditions to test.
        max_combinations : int
            Maximum number of combinations of conditions to test.
        """
        print("\n##\n## Step 1: PC1 algorithm for selecting lagged conditions\n##"
              "\n\nParameters:")
        if link_assumptions is not None:
            print("link_assumptions = %s" % str(link_assumptions))
        print("independence test = %s" % self.cond_ind_test.measure
              + "\ntau_min = %d" % tau_min
              + "\ntau_max = %d" % tau_max
              + "\npc_alpha = %s" % pc_alpha
              + "\nmax_conds_dim = %s" % max_conds_dim
              + "\nmax_combinations = %d" % max_combinations)
        print("\n")

    def _print_pc_sel_results(self, pc_alpha, results, j, score, optimal_alpha):
        """Print the results from the pc_alpha selection.

        Parameters
        ----------
        pc_alpha : list
            Tested significance levels in algorithm.
        results : dict
            Results from the tested pc_alphas.
        score : array of floats
            scores from each pc_alpha.
        j : int
            Index of current variable.
        optimal_alpha : float
            Optimal value of pc_alpha.
        """
        print("\n# Condition selection results:")
        for iscore, pc_alpha_here in enumerate(pc_alpha):
            names_parents = "[ "
            for pari in results[pc_alpha_here]['parents']:
                names_parents += "(%s % d) " % (
                    self.var_names[pari[0]], pari[1])
            names_parents += "]"
            print("    pc_alpha=%s got score %.4f with parents %s" %
                  (pc_alpha_here, score[iscore], names_parents))
        print("\n==> optimal pc_alpha for variable %s is %s" %
              (self.var_names[j], optimal_alpha))

    def _set_max_condition_dim(self, max_conds_dim, tau_min, tau_max):
        """
        Set the maximum dimension of the conditions. Defaults to
        self.N*(tau_max - tau_min + 1).

        Parameters
        ----------
        max_conds_dim : int
            Input maximum condition dimension.
        tau_min : int
            Minimum tau.
        tau_max : int
            Maximum tau.

        Returns
        -------
        max_conds_dim : int
            Input maximum condition dimension or default.
        """
        # Check if an input was given
        if max_conds_dim is None:
            max_conds_dim = self.N * (tau_max - tau_min + 1)
        # Check this is a valid dimension
        if max_conds_dim < 0:
            raise ValueError("maximum condition dimension must be >= 0")
        return max_conds_dim

    @discovery_run(kind=None)
    @reports_untestable()
    def run_pc1_phase(self,
                      selected_links=None,
                      link_assumptions=None,
                      tau_min=1,
                      tau_max=1,
                      save_iterations=False,
                      pc_alpha=0.2,
                      max_conds_dim=None,
                      max_combinations=1):
        """Lagged PC algorithm for estimating lagged parents of all variables.

        Parents are made available as self.all_parents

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
        tau_min : int, default: 1
            Minimum time lag to test. Useful for multi-step ahead predictions.
            Values smaller than one are set to one.
        tau_max : int, default: 1
            Maximum time lag. Must be larger than or equal to tau_min.
        save_iterations : bool, default: False
            Whether to save iteration step results such as conditions used.
        pc_alpha : float or list of floats, default: 0.2
            Significance level in algorithm. If a list or None is passed, the
            pc_alpha level is optimized for every variable across the given
            pc_alpha values ([0.05, 0.1, 0.2, 0.3, 0.4, 0.5] for None) using
            the score computed in cond_ind_test.get_model_selection_criterion()
            with AIC, which suits a superset of parents as conditions.
        max_conds_dim : int or None
            Maximum number of conditions to test. If None is passed, this number
            is unrestricted.
        max_combinations : int, default: 1
            Maximum number of combinations of conditions of current cardinality
            to test in PC1 step.

        Returns
        -------
        all_parents : dict
            Dictionary of form {0:[(0, -1), (3, -2), ...], 1:[], ...}
            containing estimated parents.
        """
        if selected_links is not None:
            raise ValueError("selected_links is DEPRECATED, use link_assumptions instead.")

        # Create an internal copy of pc_alpha
        _int_pc_alpha = deepcopy(pc_alpha)
        # Check if we are selecting an optimal alpha value
        select_optimal_alpha = True
        # Set the default values for pc_alpha
        if _int_pc_alpha is None:
            _int_pc_alpha = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
        elif not isinstance(_int_pc_alpha, (list, tuple, np.ndarray)):
            _int_pc_alpha = [_int_pc_alpha]
            select_optimal_alpha = False
        # Check the limits on tau_min
        self._check_tau_limits(tau_min, tau_max)
        tau_min = max(1, tau_min)
        # Check that the maximum combinations variable is correct
        if max_combinations <= 0:
            raise ValueError("max_combinations must be > 0")
        # Implement defaultdict for all pval_max, val_max, and iterations
        pval_max = defaultdict(dict)
        val_min = defaultdict(dict)
        val_dict = defaultdict(dict)
        iterations = defaultdict(dict)

        if self.verbosity > 0:
            self._print_pc_params(link_assumptions, tau_min, tau_max,
                              _int_pc_alpha, max_conds_dim,
                              max_combinations)

        # Set the selected links
        # _int_sel_links = self._set_sel_links(selected_links, tau_min, tau_max,
        #                                      remove_contemp=True)
        _int_link_assumptions = self._set_link_assumptions(link_assumptions, 
            tau_min, tau_max, remove_contemp=True)

        # Initialize all parents
        all_parents = dict()
        # Set the maximum condition dimension
        max_conds_dim = self._set_max_condition_dim(max_conds_dim,
                                                    tau_min, tau_max)

        # Loop through the selected variables
        for j in range(self.N):
            # Print the status of this variable
            if self.verbosity > 1:
                print("\n## Variable %s" % self.var_names[j])
                print("\nIterating through pc_alpha = %s:" % _int_pc_alpha)
            # Initialize the scores for selecting the optimal alpha
            score = np.zeros_like(_int_pc_alpha)
            # Initialize the result
            results = {}
            for iscore, pc_alpha_here in enumerate(_int_pc_alpha):
                # Print statement about the pc_alpha being tested
                if self.verbosity > 1:
                    print("\n# pc_alpha = %s (%d/%d):" % (pc_alpha_here,
                                                          iscore + 1,
                                                          score.shape[0]))
                # Get the results for this alpha value
                results[pc_alpha_here] = \
                    self._run_pc1_phase_single(j,
                                               link_assumptions_j=_int_link_assumptions[j],
                                               tau_min=tau_min,
                                               tau_max=tau_max,
                                               save_iterations=save_iterations,
                                               pc_alpha=pc_alpha_here,
                                               max_conds_dim=max_conds_dim,
                                               max_combinations=max_combinations)
                # Figure out the best score if there is more than one pc_alpha
                # value
                if select_optimal_alpha:
                    # AIC: the condition sets should rather include too
                    # many than too few parents
                    score[iscore] = _call_model_selection_criterion(
                        self.cond_ind_test, j,
                        results[pc_alpha_here]['parents'], tau_max,
                        criterion='aic')
            # Record the optimal alpha value
            optimal_alpha = _int_pc_alpha[score.argmin()]
            # Only print the selection results if there is more than one
            # pc_alpha
            if self.verbosity > 1 and select_optimal_alpha:
                self._print_pc_sel_results(_int_pc_alpha, results, j,
                                           score, optimal_alpha)
            # Record the results for this variable
            all_parents[j] = results[optimal_alpha]['parents']
            val_min[j] = results[optimal_alpha]['val_min']
            val_dict[j] = results[optimal_alpha]['val_dict']
            pval_max[j] = results[optimal_alpha]['pval_max']
            iterations[j] = results[optimal_alpha]['iterations']
            # Only save the optimal alpha if there is more than one pc_alpha
            if select_optimal_alpha:
                iterations[j]['optimal_pc_alpha'] = optimal_alpha
        # Save the results in the current status of the algorithm
        self.all_parents = all_parents
        self.val_matrix = self._dict_to_matrix(val_dict, tau_max, self.N, 
                                               default=0.)
        self.p_matrix = self._dict_to_matrix(pval_max, tau_max, self.N,
                                            default=1.)
        self.iterations = iterations
        self.val_min = val_min
        self.pval_max = pval_max
        # Print the results
        if self.verbosity > 0:
            print("\n## Resulting lagged parent (super)sets:")
            self._print_parents(all_parents, val_min, pval_max)
        # Return the parents
        return all_parents

    def run_pc_stable(self, *args, **kwargs):
        """Deprecated alias of :meth:`run_pc1_phase`.

        ``run_pc_stable`` was renamed to ``run_pc1_phase`` in Tigramite 6.0.
        It still works (same arguments, same results) and emits a
        ``DeprecationWarning``.
        """
        _warn('TG901', stacklevel=2, old="run_pc_stable",
              new="run_pc1_phase")
        return self.run_pc1_phase(*args, **kwargs)

    def _print_parents_single(self, j, parents, val_min, pval_max):
        """Print current parents for variable j.

        Parameters
        ----------
        j : int
            Index of current variable.
        parents : list
            List of form [(0, -1), (3, -2), ...].
        val_min : dict
            Dictionary of form {(0, -1):float, ...} containing the minimum absolute
            test statistic value of a link.
        pval_max : dict
            Dictionary of form {(0, -1):float, ...} containing the maximum
            p-value of a link across different conditions.
        """
        if len(parents) < 20 or hasattr(self, 'iterations'):
            print("\n    Variable %s has %d link(s):" % (
                self.var_names[j], len(parents)))
            if (hasattr(self, 'iterations')
                    and 'optimal_pc_alpha' in list(self.iterations[j])):
                print("    [pc_alpha = %s]" % (
                    self.iterations[j]['optimal_pc_alpha']))
            if val_min is None or pval_max is None:
                for p in parents:
                    print("        (%s % .d)" % (
                        self.var_names[p[0]], p[1]))
            else:
                for p in parents:
                    print("        (%s % .d): max_pval = %.5f, |min_val| = % .3f" % (
                        self.var_names[p[0]], p[1], pval_max[p],
                        abs(val_min[p])))
        else:
            print("\n    Variable %s has %d link(s):" % (
                self.var_names[j], len(parents)))

    def _print_parents(self, all_parents, val_min, pval_max):
        """Print current parents.

        Parameters
        ----------
        all_parents : dictionary
            Dictionary of form {0:[(0, -1), (3, -2), ...], 1:[], ...} containing
            the conditioning-parents estimated with the PC algorithm.
        val_min : dict
            Dictionary of form {0:{(0, -1):float, ...}} containing the minimum
            absolute test statistic value of a link.
        pval_max : dict
            Dictionary of form {0:{(0, -1):float, ...}} containing the maximum
            p-value of a link across different conditions.
        """
        for j in [var for var in list(all_parents)]:
            if val_min is None or pval_max is None:
                self._print_parents_single(j, all_parents[j],
                                           None, None)
            else:
                self._print_parents_single(j, all_parents[j],
                                           val_min[j], pval_max[j])

    def _mci_condition_to_string(self, conds):
        """Convert the list of conditions into a string.

        Parameters
        ----------
        conds : list
            List of conditions.
        """
        cond_string = "[ "
        for k, tau_k in conds:
            cond_string += "(%s % d) " % (self.var_names[k], tau_k)
        cond_string += "]"
        return cond_string

    def _print_pcmciplus_conditions(self, lagged_parents, i, j, abstau,
                                    max_conds_py, max_conds_px, 
                                    max_conds_px_lagged):
        """Print information about the conditions for PCMCIplus.

        Parameters
        ----------
        lagged_parents : dictionary of lists
            Dictionary of lagged parents for each node.
        j : int
            Current node.
        i : int
            Parent node.
        abstau : int
            Parent time delay.
        max_conds_py : int
            Max number of parents for node j.
        max_conds_px : int
            Max number of parents for lagged node i.
        max_conds_px_lagged : int
            Maximum number of lagged conditions of X when X is lagged in MCI 
            tests. If None is passed, this number is equal to max_conds_px.
        """
        conds_y = lagged_parents[j][:max_conds_py]
        conds_y_no_i = [node for node in conds_y if node != (i, -abstau)]
        if abstau == 0:
            conds_x = lagged_parents[i][:max_conds_px]
        else:
            if max_conds_px_lagged is None:
                conds_x = lagged_parents[i][:max_conds_px]
            else:
                conds_x = lagged_parents[i][:max_conds_px_lagged]

        # Shift the conditions for X by tau
        conds_x_lagged = [(k, -abstau + k_tau) for k, k_tau in conds_x]
        condy_str = self._mci_condition_to_string(conds_y_no_i)
        condx_str = self._mci_condition_to_string(conds_x_lagged)
        print_str = "    with conds_y = %s" % (condy_str)
        print_str += "\n    with conds_x = %s" % (condx_str)
        print(print_str)

    def get_graph_from_pmatrix(self, p_matrix, alpha_level, 
            tau_min, tau_max, link_assumptions=None):
        """Construct graph from thresholding the p_matrix at an alpha-level.

        Allows one to take into account link_assumptions.

        Parameters
        ----------
        p_matrix : array of shape [N, N, tau_max+1]
            Estimated matrix of p-values, optionally adjusted if fdr_method is
            not 'none'.
        alpha_level : float
            Significance level at which the p_matrix is thresholded to 
            get the graph.
        tau_min : int
            Minimum time delay to test.
        tau_max : int
            Maximum time delay to test.
        link_assumptions : dict or None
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
        Returns
        -------
        graph : array of shape [N, N, tau_max+1]
            Causal graph, see description above for interpretation.
        """  

        # _int_sel_links = self._set_sel_links(selected_links, tau_min, tau_max)
        _int_link_assumptions = self._set_link_assumptions(link_assumptions, tau_min, tau_max)

        if link_assumptions != None:
            # Create a mask for these values
            mask = np.zeros((self.N, self.N, tau_max + 1), dtype='bool')
            # for node1, links_ in _int_sel_links.items():
            #     for node2, lag in links_:
            #         mask[node2, node1, abs(lag)] = True
            for j, links_ in _int_link_assumptions.items():
                for i, lag in links_:
                    if _int_link_assumptions[j][(i, lag)] not in ["<--", "<?-"]:
                        mask[i, j, abs(lag)] = True

        else:
            # Create a mask for these values
            mask = np.ones((self.N, self.N, tau_max + 1), dtype='bool')

        # Threshold p_matrix to get graph; links absent under link_assumptions
        # are excluded via the mask (the caller's p_matrix is not modified).
        graph_bool = np.logical_and(p_matrix <= alpha_level, mask)

        # Convert to string graph representation
        graph = self.convert_to_string_graph(graph_bool)

        # Return the graph
        return graph

    def return_parents_dict(self, graph,
                             val_matrix,
                             include_lagzero_parents=False):
        """Returns dictionary of parents sorted by val_matrix.

        If parents are unclear (edgemarks with 'o' or 'x', or middle mark '?'), 
        then no parent is returned. 

        Parameters
        ----------
        graph : array of shape [N, N, tau_max+1]
            Causal graph, see description above for interpretation.
        val_matrix : array-like
            Matrix of test statistic values. Must be of shape (N, N, tau_max +
            1).
        include_lagzero_parents : bool (default: False)
            Whether the dictionary should also return parents at lag
            zero. 

        Returns
        -------
        parents_dict : dict
            Dictionary of form {0:[(0, -1), (3, -2), ...], 1:[], ...}
            containing estimated parents.
        """

        # Initialize the return value
        parents_dict = dict()
        for j in range(self.N):
            # Get the good links
            if include_lagzero_parents:
                good_links = np.argwhere(graph[:, j, :] == "-->")
                # Build a dictionary from these links to their values
                links = {(i, -tau): np.abs(val_matrix[i, j, abs(tau)])
                         for i, tau in good_links}
            else:
                good_links = np.argwhere(graph[:, j, 1:] == "-->")
                # Build a dictionary from these links to their values
                links = {(i, -tau - 1): np.abs(val_matrix[i, j, abs(tau) + 1])
                         for i, tau in good_links}
            # Sort by value
            parents_dict[j] = sorted(links, key=links.get, reverse=True)
        
        return parents_dict

    def return_significant_links(self, pq_matrix,
                                 val_matrix,
                                 alpha_level=0.01,
                                 include_lagzero_links=False):
        """Returns list of significant links as well as a boolean matrix.

        DEPRECATED. Will be removed in future.

        Parameters
        ----------
        pq_matrix : array-like
            Not used.
        val_matrix : array-like
            Not used.
        alpha_level : float, optional (default: 0.01)
            Not used.
        include_lagzero_links : bool, optional (default: False)
            Not used.

        """
        print("return_significant_links() is DEPRECATED: now run_pcmci(), "
              "run_mci()"
              " and all variants directly return the graph based on thresholding "
              "the p_matrix at alpha_level. The graph can also be updated "
              "based on a (potentially further adjusted) p_matrix using "
              "get_graph_from_pmatrix(). "
              "A dictionary of parents can be obtained "
              "with return_parents_dict().")
        return None

    def print_significant_links(self,
                                p_matrix,
                                val_matrix,
                                conf_matrix=None,
                                graph=None,
                                ambiguous_triples=None,
                                alpha_level=0.01):
        """Prints significant links.

        Used for output of PCMCI and PCMCIplus. For the latter also information
        on ambiguous links and conflicts is printed.

        Parameters
        ----------
        alpha_level : float, optional (default: 0.01)
            Significance level.
        p_matrix : array-like
            Must be of shape (N, N, tau_max + 1).
        val_matrix : array-like
            Must be of shape (N, N, tau_max + 1).
        conf_matrix : array-like, optional (default: None)
            Matrix of confidence intervals of shape (N, N, tau_max+1, 2).
        graph : array-like
            Must be of shape (N, N, tau_max + 1).
        ambiguous_triples : list
            List of ambiguous triples.
        """
        if graph is not None:
            sig_links = (graph != "")*(graph != "<--")
        else:
            sig_links = (p_matrix <= alpha_level)

        print("\n## Significant links at alpha = %s:" % alpha_level)
        for j in range(self.N):
            links = {(p[0], -p[1]): np.abs(val_matrix[p[0], j, abs(p[1])])
                     for p in zip(*np.where(sig_links[:, j, :]))}
            # Sort by value
            sorted_links = sorted(links, key=links.get, reverse=True)
            n_links = len(links)
            string = ("\n    Variable %s has %d "
                      "link(s):" % (self.var_names[j], n_links))
            for p in sorted_links:
                string += ("\n        (%s % d): pval = %.5f" %
                           (self.var_names[p[0]], p[1],
                            p_matrix[p[0], j, abs(p[1])]))
                string += " | val = % .3f" % (
                    val_matrix[p[0], j, abs(p[1])])
                if conf_matrix is not None:
                    string += " | conf = (%.3f, %.3f)" % (
                        conf_matrix[p[0], j, abs(p[1])][0],
                        conf_matrix[p[0], j, abs(p[1])][1])
                if graph is not None:
                    if p[1] == 0 and graph[j, p[0], 0] == "o-o":
                        string += " | unoriented link"
                    if graph[p[0], j, abs(p[1])] == "x-x":
                        string += " | unclear orientation due to conflict"
            print(string)

        # link_marker = {True:"o-o", False:"-->"}

        if ambiguous_triples is not None and len(ambiguous_triples) > 0:
            print("\n## Ambiguous triples (not used for orientation):\n")
            for triple in ambiguous_triples:
                (i, tau), k, j = triple
                print("    [(%s % d), %s, %s]" % (
                    self.var_names[i], tau, 
                    self.var_names[k],
                    self.var_names[j]))

    def print_results(self,
                      return_dict,
                      alpha_level=0.01):
        """Prints significant parents from output of MCI or PCMCI algorithms.

        Parameters
        ----------
        return_dict : dict
            Dictionary of return values, containing keys
                * 'p_matrix'
                * 'val_matrix'
                * 'conf_matrix'

        alpha_level : float, optional (default: 0.01)
            Significance level.
        """
        # Check if conf_matrix is defined
        conf_matrix = None
        conf_key = 'conf_matrix'
        if conf_key in return_dict:
            conf_matrix = return_dict[conf_key]
        # Wrap the already defined function
        if 'graph' in return_dict:
            graph = return_dict['graph']
        else:
            graph = None
        if 'ambiguous_triples' in return_dict:
            ambiguous_triples = return_dict['ambiguous_triples']
        else:
            ambiguous_triples = None
        self.print_significant_links(return_dict['p_matrix'],
                                     return_dict['val_matrix'],
                                     conf_matrix=conf_matrix,
                                     graph=graph,
                                     ambiguous_triples=ambiguous_triples,
                                     alpha_level=alpha_level)

    @staticmethod
    def _resolve_conflict_resolution(contemp_collider_rule, conflict_resolution):
        """Falls back to ``conflict_resolution=True`` for the 'none' collider rule.

        ``conflict_resolution='automatic'`` ranks conflicting orientations by
        the p-values of the collider-phase tests, which only the 'majority'
        and 'conservative' rules compute. With ``contemp_collider_rule`` 'none'
        (or None) conflicts are instead marked as 'x-x', and a warning is
        issued.
        """
        resolved = resolved_conflict_resolution(contemp_collider_rule,
                                                conflict_resolution)
        if resolved != conflict_resolution:
            warnings.warn(
                "conflict_resolution='automatic' requires contemp_collider_rule "
                "in {'majority', 'conservative'}; with "
                "contemp_collider_rule='none' falling back to "
                "conflict_resolution=True (conflicts are marked as 'x-x').",
                UserWarning, stacklevel=3)
            return True
        return conflict_resolution

    def _run_pcalg_test(self, graph, i, abstau, j, S, lagged_parents, max_conds_py,
                        max_conds_px, max_conds_px_lagged, tau_max, alpha_or_thres=None):
        """MCI conditional independence tests within PCMCIplus or PC algorithm.

        Parameters
        ----------
        graph : array
            ...
        i : int
            Variable index.
        abstau : int
            Time lag (absolute value).
        j : int
            Variable index.
        S : list
            List of contemporaneous conditions.
        lagged_parents : dictionary of lists
            Dictionary of lagged parents for each node.
        max_conds_py : int
            Max number of lagged parents for node j.
        max_conds_px : int
            Max number of lagged parents for lagged node i.
        max_conds_px_lagged : int
            Maximum number of lagged conditions of X when X is lagged in MCI 
            tests. If None is passed, this number is equal to max_conds_px.
        tau_max : int
            Maximum time lag.
        alpha_or_thres : float
            Significance level (if significance='analytic' or 'shuffle_test') or
            threshold (if significance='fixed_thres'). If given, run_test returns
            the test decision dependent=True/False.

        Returns
        -------
        val, pval, Z, [dependent] : Tuple of floats, list, and bool
            The test statistic value and the p-value and list of conditions. If alpha_or_thres is
            given, run_test also returns the test decision dependent=True/False.             
        """

        # Perform independence test adding lagged parents
        if lagged_parents is not None:
            conds_y = lagged_parents[j][:max_conds_py]
            # Get the conditions for node i
            if abstau == 0:
                conds_x = lagged_parents[i][:max_conds_px]
            else:
                if max_conds_px_lagged is None:
                    conds_x = lagged_parents[i][:max_conds_px]
                else:
                    conds_x = lagged_parents[i][:max_conds_px_lagged]

        else:
            conds_y = conds_x = []
        # Shift the conditions for X by tau
        conds_x_lagged = [(k, -abstau + k_tau) for k, k_tau in conds_x]

        Z = [node for node in S]
        Z += [node for node in conds_y if
              node != (i, -abstau) and node not in Z]
        # Remove overlapping nodes between conds_x_lagged and conds_y
        Z += [node for node in conds_x_lagged if node not in Z]

        # If middle mark is '-', then set pval=0
        if graph[i,j,abstau] != "" and graph[i,j,abstau][1] == '-':
            val = 1. 
            pval = 0.
            dependent = True
        else:
            val, pval, dependent = self.cond_ind_test.run_test(X=[(i, -abstau)], Y=[(j, 0)],
                                                Z=Z, tau_max=tau_max,
                                                alpha_or_thres=alpha_or_thres,
                                                )

        return val, pval, Z, dependent

    def _print_triple_info(self, triple, index, n_triples):
        """Print info about the current triple being tested.

        Parameters
        ----------
        triple : tuple
            Standard ((i, tau), k, j) tuple of nodes and time delays.
        index : int
            Index of triple.
        n_triples : int
            Total number of triples.
        """
        (i, tau), k, j = triple
        link_marker = {True:"o-o", False:"-->"}

        print("\n    Triple (%s % d) %s %s o-o %s (%d/%d)" % (
            self.var_names[i], tau, link_marker[tau==0], self.var_names[k],
            self.var_names[j], index + 1, n_triples))

    def _tests_remaining(self, i, j, abstau, graph, adjt, p):
        """Helper function returning whether a certain pair still needs to be
        tested."""
        return graph[i, j, abstau] != "" and len(
            [a for a in adjt[j] if a != (i, -abstau)]) >= p

    def _any_tests_remaining(self, graph, adjt, tau_min, tau_max, p):
        """Helper function returning whether any pair still needs to be
        tested."""
        remaining_pairs = self._remaining_pairs(graph, adjt, tau_min, tau_max,
                                                p)

        if len(remaining_pairs) > 0:
            return True
        else:
            return False

    def _remaining_pairs(self, graph, adjt, tau_min, tau_max, p):
        """Helper function returning the remaining pairs that still need to be
        tested."""
        N = graph.shape[0]
        pairs = []
        for (i, j) in itertools.product(range(N), range(N)):
            for abstau in range(tau_min, tau_max + 1):
                if (graph[i, j, abstau] != ""
                        and len(
                            [a for a in adjt[j] if a != (i, -abstau)]) >= p):
                    pairs.append((i, j, abstau))

        return pairs

    def _pcalg_skeleton(self,
                       initial_graph,
                       lagged_parents,
                       mode,
                       pc_alpha,
                       tau_min,
                       tau_max,
                       max_conds_dim,
                       max_combinations,
                       max_conds_py,
                       max_conds_px,
                       max_conds_px_lagged,
                       ):
        """Implements the skeleton discovery step of the PC algorithm for
        time series.

        Parameters
        ----------
        initial_graph : array of shape (N, N, tau_max+1) or None
            Initial graph.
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
        pc_alpha : float
            Significance level.
        max_conds_dim : int, optional (default: None)
            Maximum number of conditions to test. If None is passed, this number
            is unrestricted.
        max_combinations : int
            Maximum number of combinations of conditions of current cardinality
            to test. Must be infinite for consistency.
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
        """
        N = self.N

        # Form complete graph
        if initial_graph is None:
            graph = np.ones((N, N, tau_max + 1), dtype='<U3')
            graph[:, :, 0] = "o?o"
            graph[:, :, 1:] = "-?>"
        else:
            graph = initial_graph

        # Remove lag-zero self-loops
        graph[range(N), range(N), 0] = ""

        # Define adjacencies for standard and contemp_conds mode
        if mode == 'contemp_conds':
            adjt = self._get_adj_time_series_contemp(graph)
        elif mode == 'standard':
            adjt = self._get_adj_time_series(graph)

        val_matrix = np.zeros((N, N, tau_max + 1))
        
        val_min = dict()
        for j in range(self.N):
            val_min[j] = {(p[0], -p[1]): np.inf
                          for p in zip(*np.where(graph[:, j, :] != ""))}

        # Initialize p-values. Set to 1 if there's no link in the initial graph
        p_matrix = np.zeros((N, N, tau_max + 1))
        p_matrix[graph == ""] = 1.

        pval_max = dict()
        for j in range(self.N):
            pval_max[j] = {(p[0], -p[1]): 0.
                           for p in zip(*np.where(graph[:, j, :] != ""))}

        # Initialize sepsets that store the conditions that make i and j
        # independent
        sepsets = self._get_sepsets(tau_min, tau_max)

        if self.verbosity > 1:
            print("\n--------------------------")
            print("Skeleton discovery phase")
            print("--------------------------")

        # Start with zero cardinality conditions
        p = 0
        while (self._any_tests_remaining(graph, adjt, tau_min, tau_max,
                                         p) and p <= max_conds_dim):
            if self.verbosity > 1:
                print(
                    "\nTesting contemporaneous condition sets of dimension "
                    "%d: " % p)

            remaining_pairs = self._remaining_pairs(graph, adjt, tau_min,
                                                    tau_max, p)
            n_remaining = len(remaining_pairs)
            for ir, (i, j, abstau) in enumerate(remaining_pairs):
                # Check if link was not already removed (contemp links)
                if graph[i, j, abstau] != "":
                    if self.verbosity > 1:
                        self._print_link_info(j=j, index_parent=ir,
                                              parent=(i, -abstau),
                                              num_parents=n_remaining)

                    # Generate all subsets of conditions of cardinality p
                    conditions = list(itertools.combinations(
                        [(k, tauk) for (k, tauk) in adjt[j]
                         if not (k == i and tauk == -abstau)], p))

                    n_conditions = len(conditions)
                    if self.verbosity > 1:
                        print(
                            "    Iterate through %d subset(s) of conditions: "
                            % n_conditions)
                        if lagged_parents is not None:
                            self._print_pcmciplus_conditions(lagged_parents, i,
                                                         j, abstau,
                                                         max_conds_py,
                                                         max_conds_px,
                                                         max_conds_px_lagged)
                    nonsig = False
                    # Iterate through condition sets
                    for q, S in enumerate(conditions):
                        if q >= max_combinations:
                            break

                        # Run MCI test
                        val, pval, Z, dependent = self._run_pcalg_test(graph=graph,
                            i=i, abstau=abstau, j=j, S=S, lagged_parents=lagged_parents, 
                            max_conds_py=max_conds_py,
                            max_conds_px=max_conds_px, max_conds_px_lagged=max_conds_px_lagged,
                            tau_max=tau_max, alpha_or_thres=pc_alpha)

                        # Store minimum absolute test statistic value for sorting adjt
                        # (only internally used)
                        val_min[j][(i, -abstau)] = min(np.abs(val),
                                                       val_min[j].get(
                                                           (i, -abstau)))
                        # Store maximum p-value (only internally used)
                        pval_max[j][(i, -abstau)] = max(pval,
                                                        pval_max[j].get(
                                                            (i, -abstau)))

                        # Store max. p-value and corresponding value to return
                        if pval >= p_matrix[i, j, abstau]:
                            p_matrix[i, j, abstau] = pval
                            val_matrix[i, j, abstau] = val

                        if self.verbosity > 1:
                            self._print_cond_info(Z=S, comb_index=q, pval=pval,
                                                  val=val)

                        # If conditional independence is found, remove link
                        # from graph and store sepsets
                        if not dependent: # pval > pc_alpha:
                            nonsig = True
                            if abstau == 0:
                                graph[i, j, 0] = graph[j, i, 0] = ""
                                sepsets[((i, 0), j)] = sepsets[
                                    ((j, 0), i)] = list(S)
                                # Also store p-value and its test statistic
                                # value in other contemp. entry
                                p_matrix[j, i, 0] = p_matrix[i, j, 0]
                                val_matrix[j, i, 0] = val_matrix[i, j, 0]
                            else:
                                graph[i, j, abstau] = ""
                                sepsets[((i, -abstau), j)] = list(S)
                            break

                    # Print the results if needed
                    if self.verbosity > 1:
                        self._print_a_pc_result(nonsig,
                                                conds_dim=p,
                                                max_combinations=
                                                max_combinations)
                else:
                    self._print_link_info(j=j, index_parent=ir,
                                          parent=(i, -abstau),
                                          num_parents=n_remaining,
                                          already_removed=True)

            # Increase condition cardinality
            p += 1

            # Re-compute adj and sort by minimum absolute test statistic value
            if mode == 'contemp_conds':
                adjt = self._get_adj_time_series_contemp(graph, sort_by=val_min)
            elif mode == 'standard':
                adjt = self._get_adj_time_series(graph, sort_by=val_min)

            if self.verbosity > 1:
                print("\nUpdated contemp. adjacencies:")
                self._print_parents(all_parents=adjt, val_min=val_min,
                                    pval_max=pval_max)

        if self.verbosity > 1:
            if not (self._any_tests_remaining(graph, adjt, tau_min, tau_max,
                                              p) and p <= max_conds_dim):
                print("\nAlgorithm converged at p = %d." % (p - 1))
            else:
                print(
                    "\nAlgorithm not yet converged, but max_conds_dim = %d"
                    " reached." % max_conds_dim)

        return {'graph': graph,
                'sepsets': sepsets,
                'p_matrix': p_matrix,
                'val_matrix': val_matrix,
                }

    def _get_sepsets(self, tau_min, tau_max):
        """Returns initial sepsets.

        Parameters
        ----------
        tau_min : int, optional (default: 0)
            Minimum time lag to test.
        tau_max : int, optional (default: 1)
            Maximum time lag. Must be larger than or equal to tau_min.

        Returns
        -------
        sepsets : dict
            Initialized sepsets.
        """
        sepsets = dict([(((i, -tau), j), [])
                       for tau in range(tau_min, tau_max + 1)
                       for i in range(self.N)
                       for j in range(self.N)])

        return sepsets

    def _find_unshielded_triples(self, graph):
        """Find unshielded triples i_tau o-(>) k_t o-o j_t with i_tau -/- j_t.

        Excludes conflicting links.

        Parameters
        ----------
        graph : array of shape [N, N, tau_max+1]
            Causal graph, see description above for interpretation.

        Returns
        -------
        triples : list
            List of triples.
        """

        N = graph.shape[0]
        adjt = self._get_adj_time_series(graph, include_conflicts=False)

        # Find unshielded triples
        # Find triples i_tau o-(>) k_t o-o j_t with i_tau -/- j_t
        triples = []
        for j in range(N):
            for (k, tauk) in adjt[j]:
                if tauk == 0 and graph[k,j,0] == "o-o":
                    for (i, taui) in adjt[k]:
                        if ((i, taui) != (j, 0) 
                            and graph[i,j,abs(taui)] == ""
                            and (graph[i,k,abs(taui)] == "o-o" 
                                or graph[i,k,abs(taui)] == "-->")):
                        # if not (k == j or (
                        #         taui == 0 and (i == k or i == j))):
                        #     if ((taui == 0 and graph[i, j, 0] == "" and
                        #          graph[j, i, 0] == "" and graph[j, k, 0] == "o-o")
                        #             or (taui < 0 and graph[j, k, 0] == "o-o"
                        #                 and graph[i, j, abs(taui)] == "")):
                                triples.append(((i, taui), k, j))

        return triples

    def _pcalg_colliders(self,
                        graph,
                        sepsets,
                        lagged_parents,
                        mode,
                        pc_alpha,
                        tau_max,
                        max_conds_py,
                        max_conds_px,
                        max_conds_px_lagged,
                        contemp_collider_rule,
                        conflict_resolution,
                        link_assumptions=None,
                        max_conds_dim=None,
                        ):
        """Implements the collider orientation step of the PC algorithm for
        time series.

        Parameters
        ----------
        graph : array of shape (N, N, tau_max+1)
            Current graph.
        sepsets : dictionary
            Separating sets. See paper for details.
        lagged_parents : dictionary
            Dictionary of form {0:[(0, -1), (3, -2), ...], 1:[], ...} containing
            additional conditions for each CI test. As part of PCMCIplus
            these are the superset of lagged parents estimated with the PC1
            algorithm.
        mode : {'standard', 'contemp_conds'}
            For ``mode='contemp_conds'`` this implements Steps 2-4 of the
            PCMCIplus method. For ``mode='standard'`` this implements the
            standard PC algorithm adapted to time series.
        pc_alpha : float
            Significance level.
        tau_max : int, optional (default: 1)
            Maximum time lag. Must be larger than or equal to tau_min.
        max_conds_py : int, optional (default: None)
            Maximum number of lagged conditions of Y to use in MCI tests. If
            None is passed, this number is unrestricted.
        max_conds_px : int, optional (default: None)
            Maximum number of lagged conditions of X to use in MCI tests. If
            None is passed, this number is unrestricted.
        max_conds_px_lagged : int, optional (default: None)
            Maximum number of lagged conditions of X when X is lagged in MCI 
            tests. If None is passed, this number is equal to max_conds_px.
        contemp_collider_rule : {'majority', 'conservative', 'none'}
            Rule for collider phase to use. See the paper for details. Only
            'majority' and 'conservative' lead to an order-independent
            algorithm. 'none' decides with the separating sets of the
            skeleton phase and runs no tests. A pair that link_assumptions
            declare as absent was never tested and has no separating set:
            an unshielded triple over such a pair is treated as ambiguous
            (neither oriented as a collider nor used as a non-collider by
            the orientation rules).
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
        link_assumptions : dict or None, optional (default: None)
            Link assumptions of the run in the internal form
            {j: {(i, -tau): link_type, ...}, ...}, in which every pair that
            is not a key is assumed absent. Only used by
            contemp_collider_rule='none' to tell the pairs that were never
            tested from those that were separated by the empty set. If None,
            every non-adjacent pair counts as tested.
        max_conds_dim : int or None, optional (default: None)
            Maximum number of elements of the subsets of the adjacencies
            that the rules 'majority' and 'conservative' test, as in the
            skeleton phase. If None, all subsets are tested.

        Returns
        -------
        graph : array of shape [N, N, tau_max+1]
            Resulting causal graph, see description above for interpretation.
        sepsets : dictionary
            Separating sets. See paper for details.
        ambiguous_triples : list
            List of ambiguous triples. For 'majority' and 'conservative' see
            the paper for details; for 'none' the unshielded triples over a
            pair that was never tested.
        """

        if self.verbosity > 1:
            print("\n----------------------------")
            print("Collider orientation phase")
            print("----------------------------")
            print("\ncontemp_collider_rule = %s" % contemp_collider_rule)
            print("conflict_resolution = %s\n" % conflict_resolution)

        # Check that no middle mark '?' exists
        for (i, j, tau) in zip(*np.where(graph!='')):
            if graph[i,j,tau][1] != '-':
                raise ValueError("Middle mark '?' exists!")

        # Find unshielded triples
        triples = self._find_unshielded_triples(graph)

        v_structures = []
        ambiguous_triples = []

        # For conflict_resolution='automatic' every proposed arrowhead carries
        # a confidence and conflicts are resolved in decreasing order of
        # confidence, never overriding a more confident orientation. This is
        # the ordering principle of BCCD (Claassen & Heskes 2012, UAI); the
        # test-based confidence and its propagation are choices of this
        # implementation. The confidence of a collider is the LARGEST p-value
        # among the accepted separating subsets that EXCLUDE the middle node k
        # (the strongest separation that asserts the collider; this is the
        # collider ordering of PC-Max, Ramsey 2016). Larger == more reliable.
        # v_structure_reliability maps a v-structure (itaukj) to it.
        automatic = (conflict_resolution == 'automatic')
        if conflict_resolution not in (True, False, 'automatic'):
            raise ValueError(
                "conflict_resolution must be True, False, or 'automatic'; "
                "got %r." % (conflict_resolution,))
        v_structure_reliability = {}

        if contemp_collider_rule not in (None, 'none', 'majority',
                                         'conservative'):
            raise ValueError(
                "contemp_collider_rule must be 'majority', 'conservative' or "
                "'none'; got %r." % (contemp_collider_rule,))

        if contemp_collider_rule is None or contemp_collider_rule == 'none':
            if automatic:
                raise ValueError(
                    "conflict_resolution='automatic' requires "
                    "contemp_collider_rule in {'majority', 'conservative'}; "
                    "the 'none' rule runs no CI tests in the collider phase "
                    "and therefore provides no reliability to rank on.")
            # Standard collider orientation rule of PC algorithm
            # If k_t not in sepsets(i_tau, j_t), then orient
            # as i_tau --> k_t <-- j_t
            for itaukj in triples:
                (i, tau), k, j = itaukj
                # A pair that link_assumptions declare as absent was never
                # tested: its (empty) entry in sepsets is not a separating
                # set, and whether k_t is a collider is not known. Such a
                # triple is marked as ambiguous, so that it is neither
                # oriented as a collider here nor used as a non-collider by
                # the orientation rules. (Lagged pairs removed in the PC1
                # phase of PCMCI+ are in link_assumptions: they were
                # separated by lagged conditions, which do not contain k_t.)
                if (link_assumptions is not None
                        and (i, tau) not in link_assumptions[j]):
                    if self.verbosity > 1:
                        print("    (%s % d) and %s were not tested "
                              "(link_assumptions) --> triple with %s "
                              "is ambiguous" % (self.var_names[i], tau,
                              self.var_names[j], self.var_names[k]))
                    ambiguous_triples.append(itaukj)
                    continue
                if (k, 0) not in sepsets[((i, tau), j)]:
                    v_structures.append(itaukj)
        else:
            # Apply 'majority' or 'conservative' rule to orient colliders          
            # Compute all (contemp) subsets of potential parents of i and all 
            # subsets of potential parents of j that make i and j independent
            # As in the skeleton phase, the subsets have at most max_conds_dim
            # elements
            def subsets(s):
                if len(s) == 0: return []
                max_cardinality = len(s)
                if max_conds_dim is not None:
                    max_cardinality = min(max_cardinality, max_conds_dim)
                subsets = []
                for cardinality in range(max_cardinality + 1):
                    subsets += list(itertools.combinations(s, cardinality))
                subsets = [list(sub) for sub in list(set(subsets))]
                return subsets

            # We only consider contemporaneous adjacencies because only these
            # can include the (contemp) k. Furthermore, next to adjacencies of j,
            # we only need to check adjacencies of i for tau=0
            if mode == 'contemp_conds':
                adjt = self._get_adj_time_series_contemp(graph)
            elif mode == 'standard':
                adjt = self._get_adj_time_series(graph)

            n_triples = len(triples)
            for ir, itaukj in enumerate(triples):
                (i, tau), k, j = itaukj

                if self.verbosity > 1:
                    self._print_triple_info(itaukj, ir, n_triples)

                neighbor_subsets_tmp = subsets(
                    [(l, taul) for (l, taul) in adjt[j]
                     if not (l == i and tau == taul)])
                if tau == 0:
                    # Furthermore, we only need to check contemp. adjacencies
                    # of i for tau=0
                    neighbor_subsets_tmp += subsets(
                        [(l, taul) for (l, taul) in adjt[i]
                         if not (l == j and taul == 0)])

                # Make unique
                neighbor_subsets = []
                for subset in neighbor_subsets_tmp:
                    if subset not in neighbor_subsets:
                        neighbor_subsets.append(subset)

                n_neighbors = len(neighbor_subsets)

                if self.verbosity > 1:
                    print(
                        "    Iterate through %d condition subset(s) of "
                        "neighbors: " % n_neighbors)
                    if lagged_parents is not None:
                        self._print_pcmciplus_conditions(lagged_parents, i, j,
                                         abs(tau), max_conds_py, max_conds_px,
                                         max_conds_px_lagged)

                # Test which neighbor subsets separate i and j
                neighbor_sepsets = []
                # Track the p-value of each separating subset so that, for
                # automatic conflict resolution, we can derive the collider
                # reliability from the subsets that EXCLUDE k.
                neighbor_sepset_pvals = {}
                for iss, S in enumerate(neighbor_subsets):
                    val, pval, Z, dependent = self._run_pcalg_test(graph=graph,
                            i=i, abstau=abs(tau), j=j, S=S, lagged_parents=lagged_parents, 
                            max_conds_py=max_conds_py,
                            max_conds_px=max_conds_px, max_conds_px_lagged=max_conds_px_lagged,
                            tau_max=tau_max, alpha_or_thres=pc_alpha)

                    if self.verbosity > 1:
                        self._print_cond_info(Z=S, comb_index=iss, pval=pval,
                                              val=val)

                    if not dependent: #pval > pc_alpha:
                        neighbor_sepsets += [S]
                        neighbor_sepset_pvals[tuple(sorted(S))] = pval

                if len(neighbor_sepsets) > 0:
                    fraction = np.sum(
                        [(k, 0) in S for S in neighbor_sepsets]) / float(
                        len(neighbor_sepsets))

                if contemp_collider_rule == 'conservative':
                    # Triple is labeled as unambiguous if at least one
                    # separating set is found and either k is in ALL
                    # (fraction == 1) or NONE (fraction == 0) of them
                    if len(neighbor_sepsets) == 0:
                        if self.verbosity > 1:
                            print(
                                "    No separating subsets --> ambiguous "
                                "triple found")
                        ambiguous_triples.append(itaukj)
                    else:
                        if fraction == 0:
                            # If (k, 0) is in none of the neighbor_sepsets,
                            # orient as collider
                            v_structures.append(itaukj)
                            if automatic:
                                # Confidence = strongest separation (largest
                                # p-value) among subsets excluding k. Here
                                # fraction==0 means ALL sepsets exclude k.
                                v_structure_reliability[itaukj] = \
                                    _separation_confidence(
                                        [neighbor_sepset_pvals[tuple(sorted(S))]
                                         for S in neighbor_sepsets
                                         if (k, 0) not in S])
                            if self.verbosity > 1:
                                print(
                                    "    Fraction of separating subsets "
                                    "containing (%s 0) is = 0 --> collider "
                                    "found" % self.var_names[k])
                            # Also delete (k, 0) from sepsets (if present)
                            if (k, 0) in sepsets[((i, tau), j)]:
                                sepsets[((i, tau), j)].remove((k, 0))
                            if tau == 0:
                                if (k, 0) in sepsets[((j, tau), i)]:
                                    sepsets[((j, tau), i)].remove((k, 0))
                        elif fraction == 1:
                            # If (k, 0) is in all of the neighbor_sepsets,
                            # leave unoriented
                            if self.verbosity > 1:
                                print(
                                    "    Fraction of separating subsets "
                                    "containing (%s 0) is = 1 --> "
                                    "non-collider found" % self.var_names[k])
                            # Also add (k, 0) to sepsets (if not present)
                            if (k, 0) not in sepsets[((i, tau), j)]:
                                sepsets[((i, tau), j)].append((k, 0))
                            if tau == 0:
                                if (k, 0) not in sepsets[((j, tau), i)]:
                                    sepsets[((j, tau), i)].append((k, 0))
                        else:
                            if self.verbosity > 1:
                                print(
                                    "    Fraction of separating subsets "
                                    "containing (%s 0) is = between 0 and 1 "
                                    "--> ambiguous triple found" %
                                    self.var_names[k])
                            ambiguous_triples.append(itaukj)

                elif contemp_collider_rule == 'majority':

                    if len(neighbor_sepsets) == 0:
                        if self.verbosity > 1:
                            print(
                                "    No separating subsets --> ambiguous "
                                "triple found")
                        ambiguous_triples.append(itaukj)
                    else:
                        if fraction == 0.5:
                            if self.verbosity > 1:
                                print(
                                    "    Fraction of separating subsets "
                                    "containing (%s 0) is = 0.5 --> ambiguous "
                                    "triple found" % self.var_names[k])
                            ambiguous_triples.append(itaukj)
                        elif fraction < 0.5:
                            v_structures.append(itaukj)
                            if automatic:
                                # Confidence = strongest separation (largest
                                # p-value) among the subsets that EXCLUDE k,
                                # i.e. the subsets asserting the collider.
                                excl = [neighbor_sepset_pvals[tuple(sorted(S))]
                                        for S in neighbor_sepsets
                                        if (k, 0) not in S]
                                v_structure_reliability[itaukj] = \
                                    _separation_confidence(excl)
                            if self.verbosity > 1:
                                print(
                                    "    Fraction of separating subsets "
                                    "containing (%s 0) is < 0.5 "
                                    "--> collider found" % self.var_names[k])
                            # Also delete (k, 0) from sepsets (if present)
                            if (k, 0) in sepsets[((i, tau), j)]:
                                sepsets[((i, tau), j)].remove((k, 0))
                            if tau == 0:
                                if (k, 0) in sepsets[((j, tau), i)]:
                                    sepsets[((j, tau), i)].remove((k, 0))
                        elif fraction > 0.5:
                            if self.verbosity > 1:
                                print(
                                    "    Fraction of separating subsets "
                                    "containing (%s 0) is > 0.5 "
                                    "--> non-collider found" %
                                    self.var_names[k])
                            # Also add (k, 0) to sepsets (if not present)
                            if (k, 0) not in sepsets[((i, tau), j)]:
                                sepsets[((i, tau), j)].append((k, 0))
                            if tau == 0:
                                if (k, 0) not in sepsets[((j, tau), i)]:
                                    sepsets[((j, tau), i)].append((k, 0))

        if self.verbosity > 1 and len(v_structures) > 0:
            print("\nOrienting links among colliders:")

        link_marker = {True:"o-o", False:"-->"}

        # link_reliability maps an oriented arrowhead, encoded as the directed
        # tail->head pair (source, head), to the confidence of the decision
        # that produced it (larger == more reliable). It is populated only in
        # automatic mode and passed on to the rule phase so that rule
        # orientations can inherit confidences along their derivation chains
        # (weakest link = minimum over premises).
        link_reliability = {}

        if automatic:
            # Collect the arrowheads proposed by all v-structures and resolve
            # them in one batch: for a collider (i,tau) *-> k <-* j propose
            # j-->k and, if tau==0, i-->k, both with the collider's confidence.
            # The outcome per edge depends only on the strongest proposal in
            # each direction; exact ties are marked 'x-x' (see
            # _resolve_arrowhead_proposals). proposal = (src, head, confidence)
            proposals = []
            for itaukj in v_structures:
                (i, tau), k, j = itaukj
                conf = v_structure_reliability[itaukj]
                proposals.append((j, k, conf))
                if tau == 0:
                    proposals.append((i, k, conf))

            committed = {}
            self._resolve_arrowhead_proposals(
                graph=graph, proposals=proposals, committed=committed,
                tied=set())
            link_reliability = committed

        else:
            # Now go through list of v-structures and (optionally) detect conflicts
            oriented_links = []
            for itaukj in v_structures:
                (i, tau), k, j = itaukj

                if self.verbosity > 1:
                    print("\n    Collider (%s % d) %s %s o-o %s:" % (
                        self.var_names[i], tau, link_marker[
                            tau==0], self.var_names[k],
                        self.var_names[j]))

                if (k, j) not in oriented_links and (j, k) not in oriented_links:
                    if self.verbosity > 1:
                        print("      Orient %s o-o %s as %s --> %s " % (
                            self.var_names[j], self.var_names[k], self.var_names[j],
                            self.var_names[k]))
                    # graph[k, j, 0] = 0
                    graph[k, j, 0] = "<--" #0
                    graph[j, k, 0] = "-->"

                    oriented_links.append((j, k))
                else:
                    if conflict_resolution is False and self.verbosity > 1:
                        print("      Already oriented")

                if conflict_resolution:
                    if (k, j) in oriented_links:
                        if self.verbosity > 1:
                            print(
                                "        Conflict since %s <-- %s already "
                                "oriented: Mark link as 'x-x' in graph" % (
                                    self.var_names[j], self.var_names[k]))
                        graph[j, k, 0] = graph[k, j, 0] = "x-x" #2

                if tau == 0:
                    if (i, k) not in oriented_links and (
                            k, i) not in oriented_links:
                        if self.verbosity > 1:
                            print("      Orient %s o-o %s as %s --> %s " % (
                                self.var_names[i], self.var_names[k],
                                self.var_names[i], self.var_names[k]))
                        graph[k, i, 0] = "<--" #0
                        graph[i, k, 0] = "-->"

                        oriented_links.append((i, k))
                    else:
                        if conflict_resolution is False and self.verbosity > 1:
                            print("      Already oriented")

                    if conflict_resolution:
                        if (k, i) in oriented_links:
                            if self.verbosity > 1:
                                print(
                                    "        Conflict since %s <-- %s already "
                                    "oriented: Mark link as 'x-x' in graph" % (
                                        self.var_names[i], self.var_names[k]))
                            graph[i, k, 0] = graph[k, i, 0] = "x-x"  #2

        if self.verbosity > 1:
            adjt = self._get_adj_time_series(graph)
            print("\nUpdated adjacencies:")
            self._print_parents(all_parents=adjt, val_min=None, pval_max=None)

        return {'graph': graph,
                'sepsets': sepsets,
                'ambiguous_triples': ambiguous_triples,
                'link_reliability': link_reliability,
                }

    def _find_triples_rule1(self, graph):
        """Find triples i_tau --> k_t o-o j_t with i_tau -/- j_t.

        Excludes conflicting links.

        Parameters
        ----------
        graph : array of shape [N, N, tau_max+1]
            Causal graph, see description above for interpretation.

        Returns
        -------
        triples : list
            List of triples.
        """
        adjt = self._get_adj_time_series(graph, include_conflicts=False)

        N = graph.shape[0]
        triples = []
        for j in range(N):
            for (k, tauk) in adjt[j]:
                if tauk == 0 and graph[j, k, 0] == 'o-o':
                    for (i, taui) in adjt[k]:
                        if ((i, taui) != (j, 0) 
                            and graph[i,j,abs(taui)] == ""
                            and (graph[i,k,abs(taui)] == "-->")):
                                triples.append(((i, taui), k, j))
        return triples

    def _find_triples_rule2(self, graph):
        """Find triples i_t --> k_t --> j_t with i_t o-o j_t.

        Excludes conflicting links.

        Parameters
        ----------
        graph : array of shape [N, N, tau_max+1]
            Causal graph, see description above for interpretation.

        Returns
        -------
        triples : list
            List of triples.
        """

        adjtcont = self._get_adj_time_series_contemp(graph,
                                                     include_conflicts=False)
        N = graph.shape[0]

        triples = []
        for j in range(N):
            for (k, tauk) in adjtcont[j]:
                if graph[k, j, 0] == '-->':
                    for (i, taui) in adjtcont[k]:
                        if graph[i, k, 0] == '-->' and (i, taui) != (j, 0):
                            if graph[i, j, 0] == 'o-o' and graph[j, i, 0] == 'o-o':
                                triples.append(((i, 0), k, j))
        return triples

    def _find_chains_rule3(self, graph, ambiguous_triples=()):
        """Find chains i_t o-o k_t --> j_t and i_t o-o l_t --> j_t with
           i_t o-o j_t and k_t -/- l_t.

        Excludes conflicting links. R3 relies on the unshielded triple
        k_t o-o i_t o-o l_t being a non-collider (with i_t <-- j_t,
        acyclicity would force the collider k_t --> i_t <-- l_t); chains
        where this triple is ambiguous (majority or conservative collider
        rule) are excluded, as in the conservative PC algorithm.

        Parameters
        ----------
        graph : array of shape [N, N, tau_max+1]
            Causal graph, see description above for interpretation.
        ambiguous_triples : collection, optional (default: ())
            Ambiguous unshielded triples ((i, tau), k, j) with middle node k.

        Returns
        -------
        chains : list
            List of chains.
        """
        N = graph.shape[0]
        adjtcont = self._get_adj_time_series_contemp(graph,
                                                     include_conflicts=False)

        chains = []
        for j in range(N):
            for (i, _) in adjtcont[j]:
                if graph[j, i, 0] == 'o-o':
                    for (k, _) in adjtcont[j]:
                        for (l, _) in adjtcont[j]:
                            if ((k != l) 
                                and (k != i) 
                                and (l != i)
                                and graph[k,j,0] == "-->"
                                and graph[l,j,0] == "-->"
                                and graph[k,i,0] == "o-o"
                                and graph[l,i,0] == "o-o"
                                and graph[k,l,0] == ""
                                and ((k, 0), i, l) not in ambiguous_triples
                                and ((l, 0), i, k) not in ambiguous_triples
                                ):
                                chains.append((((i, 0), k, j),
                                               ((i, 0), l, j)))

        return chains

    def _find_chains_rule4(self, graph, ambiguous_triples=()):
        """Find configurations of Meek's rule R4: i_t o-o j_t, i_t o-o k_t,
        k_t --> l_t --> j_t, i_t adjacent to l_t and k_t -/- j_t; then
        i_t --> j_t (Meek 1995).

        Without background knowledge the collider phase and rules R1-R3
        already orient everything that can be oriented, so R4 never fires.
        It completes the orientations implied by contemporaneous directions
        fixed in link_assumptions. All nodes are contemporaneous: i_t o-o k_t
        is unoriented, and l_t is caused by k_t and causes j_t. The unshielded
        triple k_t o-o i_t o-o j_t must be a non-collider, so configurations
        where it is ambiguous (majority or conservative collider rule) are
        skipped. Conflicting ('x-x') links are excluded.

        Parameters
        ----------
        graph : array of shape [N, N, tau_max+1]
            Causal graph, see description above for interpretation.
        ambiguous_triples : collection, optional (default: ())
            Ambiguous triples ((i, -tau), k, j) of the collider phase.

        Returns
        -------
        chains : list
            List of ((i, 0), j, k, l): orient i_t --> j_t, with the premise
            arrowheads k_t --> l_t and l_t --> j_t.
        """
        N = graph.shape[0]
        adjtcont = self._get_adj_time_series_contemp(graph,
                                                     include_conflicts=False)
        neighbors = {v: set(a for (a, _) in adjtcont[v]) for v in range(N)}

        chains = []
        for i in range(N):
            for j in range(N):
                if i == j or graph[i, j, 0] != 'o-o':
                    continue
                for k in range(N):
                    if (k in (i, j) or graph[i, k, 0] != 'o-o'
                            or graph[j, k, 0] != ''):
                        continue
                    if (((k, 0), i, j) in ambiguous_triples
                            or ((j, 0), i, k) in ambiguous_triples):
                        continue
                    for l in neighbors[i]:
                        if (l not in (i, j, k)
                                and graph[k, l, 0] == '-->'
                                and graph[l, j, 0] == '-->'):
                            chains.append(((i, 0), j, k, l))
        return chains

    def _pcalg_rules_timeseries(self,
                                graph,
                                ambiguous_triples,
                                conflict_resolution,
                                link_reliability=None,
                                ):
        """Implements the rule orientation step of the PC algorithm for
        time series.

        Parameters
        ----------
        graph : array of shape (N, N, tau_max+1)
            Current graph.
        ambiguous_triples : list
            List of ambiguous triples, only relevant for 'majority' and
            'conservative' rules, see paper for details.
        conflict_resolution : bool or 'automatic'
            Whether to mark conflicts in orientation rules. For True this
            leads to an order-independent algorithm that marks unresolved
            conflicts as 'x-x'. For 'automatic' conflicts are resolved by
            reliability (BCCD-style, Claassen & Heskes 2012): orientations are
            applied in decreasing order of reliability and never override a
            more reliable orientation; 'x-x' marks are produced only for
            exact reliability ties.
        link_reliability : dict, optional
            Maps committed arrowheads (src, head) from the collider phase to
            their confidence (larger == more reliable). Only used (and
            required) when conflict_resolution=='automatic'; rule
            orientations inherit the smallest confidence among their premise
            arrowheads (weakest link), and lagged arrowheads are certain.

        Returns
        -------
        graph : array of shape [N, N, tau_max+1]
            Resulting causal graph, see description above for interpretation.
        """

        if conflict_resolution == 'automatic':
            return self._pcalg_rules_timeseries_automatic(
                graph=graph,
                ambiguous_triples=ambiguous_triples,
                link_reliability=(
                    {} if link_reliability is None else link_reliability),
            )


        def rule1(graph, oriented_links):
            """Find (unambiguous) triples i_tau --> k_t o-o j_t with
               i_tau -/- j_t and orient as i_tau --> k_t --> j_t.

            Parameters
            ----------
            graph : array of shape (N, N, tau_max+1)
                Current graph.
            oriented_links : list
                Links oriented so far, used to detect conflicts.

            """
            triples = self._find_triples_rule1(graph)
            triples_left = False

            for itaukj in triples:
                if itaukj not in ambiguous_triples:
                    triples_left = True
                    # Orient as i_tau --> k_t --> j_t
                    (i, tau), k, j = itaukj
                    if (j, k) not in oriented_links and (
                            k, j) not in oriented_links:
                        if self.verbosity > 1:
                            print(
                                "    R1: Found (%s % d) --> %s o-o %s, "
                                "orient as %s --> %s" % (
                                    self.var_names[i], tau, self.var_names[k],
                                    self.var_names[j],
                                    self.var_names[k], self.var_names[j]))
                        # graph[j, k, 0] = 0
                        graph[k, j, 0] = '-->'
                        graph[j, k, 0] = '<--'  # 0

                        oriented_links.append((k, j))

                    if conflict_resolution:
                        if (j, k) in oriented_links:
                            if self.verbosity > 1:
                                print(
                                    "        Conflict since %s <-- %s already"
                                    " oriented: Mark link as 'x-x' in graph" % (
                                        self.var_names[k], self.var_names[j]))
                            # graph[j, k, 0] = graph[k, j, 0] = 2
                            graph[j, k, 0] = graph[k, j, 0] = 'x-x'

            return triples_left, graph, oriented_links

        def rule2(graph, oriented_links):
            """Find (unambiguous) triples i_t --> k_t --> j_t with i_t o-o j_t
               and orient as i_t --> j_t.

            Parameters
            ----------
            graph : array of shape (N, N, tau_max+1)
                Current graph.
            oriented_links : list
                Links oriented so far, used to detect conflicts.

            """

            triples = self._find_triples_rule2(graph)
            triples_left = False

            for itaukj in triples:
                # (R2 rests on no unshielded triple: i_t --> k_t --> j_t is
                # shielded since i_t o-o j_t, so it is never ambiguous)
                triples_left = True
                # Orient as i_t --> j_t
                (i, tau), k, j = itaukj
                if (j, i) not in oriented_links and (
                        i, j) not in oriented_links:
                    if self.verbosity > 1:
                        print(
                            "    R2: Found %s --> %s --> %s  with  %s "
                            "o-o %s, orient as %s --> %s" % (
                                self.var_names[i], self.var_names[k],
                                self.var_names[j],
                                self.var_names[i], self.var_names[j],
                                self.var_names[i], self.var_names[j]))
                    graph[i, j, 0] = '-->'
                    graph[j, i, 0] = '<--'  # 0

                    oriented_links.append((i, j))
                if conflict_resolution:
                    if (j, i) in oriented_links:
                        if self.verbosity > 1:
                            print(
                                "        Conflict since %s <-- %s already "
                                "oriented: Mark link as 'x-x' in graph" % (
                                    self.var_names[i], self.var_names[j]))
                        # graph[j, i, 0] = graph[i, j, 0] = 2
                        graph[j, i, 0] = graph[i, j, 0] = 'x-x'

            return triples_left, graph, oriented_links

        def rule3(graph, oriented_links):
            """Find (unambiguous) chains i_t o-o k_t --> j_t
               and i_t o-o l_t --> j_t with i_t o-o j_t
               and k_t -/- l_t: Orient as i_t --> j_t.

            Parameters
            ----------
            graph : array of shape (N, N, tau_max+1)
                Current graph.
            oriented_links : list
                Links oriented so far, used to detect conflicts.

            """
            # First find all chains i_t -- k_t --> j_t with i_t -- j_t
            # and k_t -/- l_t, where k_t o-o i_t o-o l_t is not ambiguous
            chains = self._find_chains_rule3(graph, ambiguous_triples)

            chains_left = False

            for (itaukj, itaulj) in chains:
                chains_left = True
                # Orient as i_t --> j_t
                (i, tau), k, j = itaukj
                _       , l, _ = itaulj

                if (j, i) not in oriented_links and (
                        i, j) not in oriented_links:
                    if self.verbosity > 1:
                        print(
                            "    R3: Found %s o-o %s --> %s and %s o-o "
                            "%s --> %s with %s o-o %s and %s -/- %s, "
                            "orient as %s --> %s" % (
                                self.var_names[i], self.var_names[k],
                                self.var_names[j], self.var_names[i],
                                self.var_names[l], self.var_names[j],
                                self.var_names[i], self.var_names[j],
                                self.var_names[k], self.var_names[l],
                                self.var_names[i], self.var_names[j]))
                    graph[i, j, 0] = '-->'
                    graph[j, i, 0] = '<--'  # 0

                    oriented_links.append((i, j))
                if conflict_resolution:
                    if (j, i) in oriented_links:
                        if self.verbosity > 1:
                            print(
                                "        Conflict since %s <-- %s already "
                                "oriented: Mark link as 'x-x' in graph" % (
                                    self.var_names[i], self.var_names[j]))
                        graph[j, i, 0] = graph[i, j, 0] = 'x-x'

            return chains_left, graph, oriented_links

        def rule4(graph, oriented_links):
            """Find chains i_t o-o k_t --> l_t --> j_t with i_t o-o j_t,
               i_t adjacent to l_t and k_t -/- j_t: Orient as i_t --> j_t
               (Meek's rule R4). Only fires when contemporaneous directions
               are fixed by link_assumptions.

            Parameters
            ----------
            graph : array of shape (N, N, tau_max+1)
                Current graph.
            oriented_links : list
                Links oriented so far, used to detect conflicts.

            """
            chains = self._find_chains_rule4(graph, ambiguous_triples)
            chains_left = False

            for ((i, tau), j, k, l) in chains:
                chains_left = True
                if (j, i) not in oriented_links and (
                        i, j) not in oriented_links:
                    if self.verbosity > 1:
                        print(
                            "    R4: Found %s o-o %s, %s o-o %s, %s --> %s "
                            "--> %s with %s -/- %s, orient as %s --> %s" % (
                                self.var_names[i], self.var_names[j],
                                self.var_names[i], self.var_names[k],
                                self.var_names[k], self.var_names[l],
                                self.var_names[j], self.var_names[k],
                                self.var_names[j],
                                self.var_names[i], self.var_names[j]))
                    graph[i, j, 0] = '-->'
                    graph[j, i, 0] = '<--'

                    oriented_links.append((i, j))
                if conflict_resolution:
                    if (j, i) in oriented_links:
                        if self.verbosity > 1:
                            print(
                                "        Conflict since %s <-- %s already "
                                "oriented: Mark link as 'x-x' in graph" % (
                                    self.var_names[i], self.var_names[j]))
                        graph[j, i, 0] = graph[i, j, 0] = 'x-x'

            return chains_left, graph, oriented_links

        if self.verbosity > 1:
            print("\n")
            print("----------------------------")
            print("Rule orientation phase")
            print("----------------------------")

        oriented_links = []
        graph_new = np.copy(graph)
        any1 = any2 = any3 = any4 = True
        while (any1 or any2 or any3 or any4):
            if self.verbosity > 1:
                print("\nTry rule(s) %s" % (
                    np.where(np.array([0, any1, any2, any3, any4]))))
            any1, graph_new, oriented_links = rule1(graph_new, oriented_links)
            any2, graph_new, oriented_links = rule2(graph_new, oriented_links)
            any3, graph_new, oriented_links = rule3(graph_new, oriented_links)
            any4, graph_new, oriented_links = rule4(graph_new, oriented_links)

        if self.verbosity > 1:
            adjt = self._get_adj_time_series(graph_new)
            print("\nUpdated adjacencies:")
            self._print_parents(all_parents=adjt, val_min=None, pval_max=None)

        return graph_new

    def _resolve_arrowhead_proposals(self, graph, proposals, committed,
                                     tied, tie_tol=1e-12):
        """Resolve one batch of proposed contemporaneous arrowheads.

        Used by both the collider and the rule phase of
        ``conflict_resolution='automatic'``. Only proposals whose target link
        is 'o-o' at the start of the call are considered. They are processed
        in decreasing order of confidence; an arrowhead is committed unless
        the opposite arrowhead was already committed in this call. Because of
        the ordering, the per-edge outcome depends only on the largest
        confidence m_ab, m_ba proposed in each direction: a-->b if
        m_ab > m_ba + tie_tol, b-->a if m_ba > m_ab + tie_tol, and 'x-x'
        otherwise (an exact tie, which cannot be broken without referring to
        the variable order). In particular the result does not depend on the
        order of ``proposals``.

        Parameters
        ----------
        graph : array of shape [N, N, tau_max+1]
            Modified in place.
        proposals : list of (src, head, confidence)
            Proposed arrowheads src_t --> head_t; larger confidence is more
            reliable.
        committed : dict
            (src, head) -> confidence of committed arrowheads; updated in
            place.
        tied : set
            Frozensets {a, b} of links marked 'x-x' by a tie; updated.
        tie_tol : float, optional (default: 1e-12)
            Two maximal confidences closer than this are an exact tie.

        Returns
        -------
        changed : bool
            Whether any link mark was changed.
        """
        open_links = {frozenset((src, head)) for (src, head, _) in proposals
                      if graph[src, head, 0] == 'o-o'
                      and frozenset((src, head)) not in tied}
        changed = False
        for (src, head, conf) in sorted(proposals, key=lambda p: -p[2]):
            link = frozenset((src, head))
            if link not in open_links or link in tied:
                continue
            if (src, head) in committed:
                continue
            if (head, src) in committed:
                # Committed earlier in this call, hence at least as confident.
                conf_existing = committed[(head, src)]
                if conf < conf_existing - tie_tol:
                    if self.verbosity > 1:
                        print("      Skip %s --> %s (less reliable: "
                              "%.3g < %.3g)" % (self.var_names[src],
                              self.var_names[head], conf, conf_existing))
                    continue
                del committed[(head, src)]
                graph[src, head, 0] = "x-x"
                graph[head, src, 0] = "x-x"
                tied.add(link)
                changed = True
                if self.verbosity > 1:
                    print("      Tie on %s -- %s (%.3g): mark x-x" % (
                        self.var_names[src], self.var_names[head], conf))
                continue
            graph[src, head, 0] = "-->"
            graph[head, src, 0] = "<--"
            committed[(src, head)] = conf
            changed = True
            if self.verbosity > 1:
                print("      Orient %s --> %s (%.3g)" % (
                    self.var_names[src], self.var_names[head], conf))
        return changed

    def _pcalg_rules_timeseries_automatic(self,
                                          graph,
                                          ambiguous_triples,
                                          link_reliability,
                                          ):
        """Confidence-resolved version of the rule phase (R1-R4).

        Implements the same rules as ``_pcalg_rules_timeseries``, applied in
        passes: each pass collects all rule instances on the current graph
        (without modifying it; cf. the list-based rule application of
        Colombo & Maathuis 2014), then resolves them in one batch with
        ``_resolve_arrowhead_proposals``. Passes are repeated until no mark
        changes. A rule conclusion inherits the confidence of its weakest
        premise arrowhead (minimum over premises). Lagged arrowheads are
        certain by time order (confidence +inf), as is any arrowhead without
        a recorded confidence (e.g. from background knowledge). Exact ties
        between contradictory conclusions are marked 'x-x'.

        Parameters
        ----------
        graph : array of shape [N, N, tau_max+1]
            Graph after the collider phase.
        ambiguous_triples : list
            Ambiguous triples; rule instances based on them are skipped.
        link_reliability : dict
            (src, head) -> confidence of contemporaneous arrowheads committed
            in the collider phase (larger is more reliable).

        Returns
        -------
        graph : array of shape [N, N, tau_max+1]
            Resulting graph.
        """
        if self.verbosity > 1:
            print("\n")
            print("----------------------------")
            print("Rule orientation phase (automatic conflict resolution)")
            print("----------------------------")

        graph_new = np.copy(graph)

        # committed[(a, b)] = confidence of arrowhead a --> b (contemporaneous)
        committed = dict(link_reliability)
        tied = set()
        CERTAIN = np.inf

        def conf_of(a, b, tau=0):
            """Confidence of an existing arrowhead a_{t-|tau|} --> b_t.

            Parameters
            ----------
            a : int
                Source variable index.
            b : int
                Target variable index.
            tau : int, optional (default: 0)
                Lag of the source; lagged arrowheads are certain.
            """
            if tau != 0:
                return CERTAIN          # lagged: certain by time order
            return committed.get((a, b), CERTAIN)

        def collect():
            proposals = []
            # R1: i_tau --> k_t o-o j_t with i_tau -/- j_t  =>  k_t --> j_t.
            for itaukj in self._find_triples_rule1(graph_new):
                if itaukj in ambiguous_triples:
                    continue
                (i, tau), k, j = itaukj
                proposals.append((k, j, conf_of(i, k, tau)))
            # R2: i_t --> k_t --> j_t with i_t o-o j_t  =>  i_t --> j_t.
            for itaukj in self._find_triples_rule2(graph_new):
                (i, tau), k, j = itaukj
                proposals.append((i, j, min(conf_of(i, k), conf_of(k, j))))
            # R3: i_t o-o k_t --> j_t and i_t o-o l_t --> j_t with i_t o-o j_t
            # and k_t -/- l_t  =>  i_t --> j_t, unless k_t o-o i_t o-o l_t is
            # ambiguous.
            for (itaukj, itaulj) in self._find_chains_rule3(
                    graph_new, ambiguous_triples):
                (i, tau), k, j = itaukj
                _, l, _ = itaulj
                proposals.append((i, j, min(conf_of(k, j), conf_of(l, j))))
            # R4: i_t o-o k_t --> l_t --> j_t with i_t o-o j_t, i_t adjacent
            # to l_t and k_t -/- j_t  =>  i_t --> j_t. Premise arrowheads
            # fixed by link_assumptions are certain.
            for ((i, tau), j, k, l) in self._find_chains_rule4(
                    graph_new, ambiguous_triples):
                proposals.append((i, j, min(conf_of(k, l), conf_of(l, j))))
            return proposals

        while self._resolve_arrowhead_proposals(
                graph=graph_new, proposals=collect(), committed=committed,
                tied=tied):
            pass

        if self.verbosity > 1:
            adjt = self._get_adj_time_series(graph_new)
            print("\nUpdated adjacencies:")
            self._print_parents(all_parents=adjt, val_min=None, pval_max=None)

        return graph_new
