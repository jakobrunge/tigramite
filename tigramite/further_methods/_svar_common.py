"""Methods shared by SVARFCI and SVARRFCI."""

# Author: Andreas Gerhardus, Jakob Runge
#
# License: GNU General Public License v3.0

from itertools import product

import numpy as np


class _SVARHelpers():
    """Mixin with the link assumption handling and the bookkeeping of test
    statistics and p-values used by SVARFCI and SVARRFCI."""

    def _apply_link_assumptions(self):
        """Apply the background knowledge specified by 'link_assumptions':
        - Write the specified edge types to self.graph_dict. A link whose
          middle mark is '-' is known to exist and is never tested; a link
          with middle mark '?' may still be removed.
        - Links specified as absent get p-value 1 and test statistic 0.
        - Remember the fixed edge marks, which are re-applied whenever the
          algorithm resets orientations.
        """

        self._fixed_adjacencies = set()
        self._assumed_marks = {}
        for j, links_j in self.link_assumptions.items():
            for (i, lag_i), link in links_j.items():

                self.graph_dict[j][(i, lag_i)] = link

                if link == "":
                    if lag_i < 0 or i < j:
                        self.pval_max[j][(i, lag_i)] = 1.
                        self.val_min[j][(i, lag_i)] = 0.
                    continue

                self._assumed_marks[((i, lag_i), (j, 0))] = link
                if link[1] == "-":
                    self._fixed_adjacencies.add(((i, lag_i), (j, 0)))
                    if lag_i == 0:
                        self._fixed_adjacencies.add(((j, 0), (i, 0)))

    def _reapply_link_assumption_marks(self):
        """Re-apply the edge marks fixed by 'link_assumptions' to the links
        that still exist (after the orientations have been reset)."""

        for ((i, lag_i), (j, _)), link in self._assumed_marks.items():
            current = self.graph_dict[j][(i, lag_i)]
            if current == "":
                continue
            left = link[0] if link[0] != "o" else current[0]
            right = link[2] if link[2] != "o" else current[2]
            self.graph_dict[j][(i, lag_i)] = left + current[1] + right

    def _apply_tau_min_restriction(self):
        """Remove all links with a lag smaller than tau_min. Their p-values
        are set to 1 and their test statistics to 0."""

        for (i, j, tau) in product(range(self.N), range(self.N), range(0, self.tau_min)):
            if tau > 0 or j != i:
                self.graph_dict[j][(i, -tau)] = ""

            if tau > 0 or i < j:
                self.pval_max[j][(i, -tau)] = 1.
                self.val_min[j][(i, -tau)] = 0.

    def _apply_new_ancestral_information(self, new_non_ancs, new_ancs):
        """Apply the new ancestorships and non-ancestorships specified by new_non_ancs and new_ancs to the current graph. Conflicts are resolved by marking. Returns True if any circle mark was turned into a head or tail, else False."""

        #######################################################################################################
        ### Preprocessing #####################################################################################

        # Memory variables
        add_to_def_non_ancs = {j: set() for j in range(self.N)}
        add_to_def_ancs = {j: set() for j in range(self.N)}
        add_to_ambiguous_ancestorships = {j: set() for j in range(self.N)}
        put_head_or_tail = False

        # Default values
        if new_non_ancs is None:
            new_non_ancs = {j: set() for j in range(self.N)}

        if new_ancs is None:
            new_ancs = {j: set() for j in range(self.N)}

        # Marking A as ancestor of B implies that B is marked as a non-ancestor of A. This is only non-trivial for A before B
        for j in range(self.N):
            for (i, lag_i) in new_ancs[j]:
                if lag_i == 0:
                    new_non_ancs[i].add((j, 0))

        #######################################################################################################
        ### Conflict resolution ###############################################################################

        # Iterate through new_non_ancs
        for j in range(self.N):
            for (i, lag_i) in new_non_ancs[j]:
                # X = (i, lag_i), Y = (j, 0)
                # X is marked as non-ancestor for Y

                # Conflict resolution
                if (i, lag_i) in self.ambiguous_ancestorships[j]:
                    # There is a conflict, since it is already marked as ambiguous whether X is an ancestor of Y
                  if self.verbosity >= 1:
                        print("{:10} ({}, {:2}) marked as non-anc of {} but saved as ambiguous".format("Conflict:", i, lag_i, (j, 0)))

                elif (i, lag_i) in self.def_ancs[j]:
                    # There is a conflict, since X is already marked as ancestor of Y
                    add_to_ambiguous_ancestorships[j].add((i, lag_i))

                    if self.verbosity >= 1:
                        print("{:10} ({}, {:2}) marked as non-anc of {} but saved as anc".format("Conflict:", i, lag_i, (j, 0)))

                elif (i, lag_i) in new_ancs[j]:
                    # There is a conflict, since X is also marked as a new ancestor of Y
                    add_to_ambiguous_ancestorships[j].add((i, lag_i))

                    if self.verbosity >= 1:
                        print("{:10} ({}, {:2}) marked as both anc- and non-anc of {}".format("Conflict:", i, lag_i, (j, 0)))

                else:
                    # There is no conflict
                    add_to_def_non_ancs[j].add((i, lag_i))
                    
        # Iterate through new_ancs
        for j in range(self.N):
            for (i, lag_i) in new_ancs[j]:
                # X = (i, lag_i), Y = (j, 0)
                # X is marked as ancestor for Y

                # Conflict resolution
                if (i, lag_i) in self.ambiguous_ancestorships[j]:
                    # There is a conflict, since it is already marked as ambiguous whether X is an ancestor of Y
                    if self.verbosity >= 1:
                        print("{:10} ({}, {:2}) marked as anc of {} but saved as ambiguous".format("Conflict:", i, lag_i, (j, 0)))

                elif lag_i == 0 and (j, 0) in self.ambiguous_ancestorships[i]:
                    # There is a conflict, since X and Y are contemporaneous and it is already marked as ambiguous whether Y is an ancestor of X
                    # Note: This is required here, because X being an ancestor of Y implies that Y is not an ancestor of X. This ambiguity cannot exist when X is before Y
                    if self.verbosity >= 1:
                        print("{:10} ({}, {:2}) marked as anc of {} but saved as ambiguous".format("Conflict:", i, lag_i, (j, 0)))

                elif (i, lag_i) in self.def_non_ancs[j]:
                    # There is a conflict, since X is already marked as non-ancestor of Y
                    add_to_ambiguous_ancestorships[j].add((i, lag_i))

                    if self.verbosity >= 1:
                        print("{:10} ({}, {:2}) marked as anc of {} but saved as non-anc".format("Conflict:", i, lag_i, (j, 0)))

                elif (i, lag_i) in new_non_ancs[j]:
                    # There is a conflict, since X is also marked as a new non-ancestor of Y
                    add_to_ambiguous_ancestorships[j].add((i, lag_i))

                    if self.verbosity >= 1:
                        print("{:10} ({}, {:2}) marked as both anc- and non-anc of {}".format("Conflict:", i, lag_i, (j, 0)))

                else:
                    # There is no conflict
                    add_to_def_ancs[j].add((i, lag_i))

        #######################################################################################################

        #######################################################################################################
        ### Apply the ambiguous information ###################################################################

        for j in range(self.N):

            for (i, lag_i) in add_to_ambiguous_ancestorships[j]:

                old_link = self._get_link((i, lag_i), (j, 0))
                if len(old_link) > 0 and old_link[0] != "x":

                    new_link = "x" + old_link[1] + old_link[2]
                    self._write_link((i, lag_i), (j, 0), new_link, verbosity = self.verbosity)

                if self.verbosity >= 1:
                    if (i, lag_i) in self.def_ancs[j]:
                        print("{:10} Removing ({}, {:2}) as anc of {}".format("Update:", i, lag_i, (j, 0)))
                    if (i, lag_i) in self.def_non_ancs[j]:
                        print("{:10} Removing ({}, {:2}) as non-anc of {}".format("Update:", i, lag_i, (j, 0)))

                self.def_ancs[j].discard((i, lag_i))
                self.def_non_ancs[j].discard((i, lag_i))

                if lag_i == 0:

                    if self.verbosity >= 1 and (j, 0) in self.def_ancs[i]:
                        print("{:10} Removing {} as anc of {}".format("Update:", (j, 0), (i, lag_i)))

                    self.def_ancs[i].discard((j, 0))
                    # Do we also need the following?
                    # self.def_non_ancs[i].discard((j, 0))

                if self.verbosity >= 1 and (i, lag_i) not in self.ambiguous_ancestorships[j]:
                    print("{:10} Marking ancestorship of ({}, {:2}) to {} as ambiguous".format("Update:", i, lag_i, (j, 0)))

                self.ambiguous_ancestorships[j].add((i, lag_i))

        #######################################################################################################
        ### Apply the unambiguous information #################################################################

        for j in range(self.N):

            for (i, lag_i) in add_to_def_non_ancs[j]:

                old_link = self._get_link((i, lag_i), (j, 0))
                if len(old_link) > 0 and old_link[0] != "<":
                    new_link = "<" + old_link[1] + old_link[2]
                    self._write_link((i, lag_i), (j, 0), new_link, verbosity = self.verbosity)
                    put_head_or_tail = True

                if self.verbosity >= 1 and (i, lag_i) not in self.def_non_ancs[j]:
                    print("{:10} Marking ({}, {:2}) as non-anc of {}".format("Update:", i, lag_i, (j, 0)))  

                self.def_non_ancs[j].add((i, lag_i))


            for (i, lag_i) in add_to_def_ancs[j]:

                old_link = self._get_link((i, lag_i), (j, 0))
                if len(old_link) > 0 and (old_link[0] != "-" or old_link[2] != ">"):
                    new_link = "-" + old_link[1] + ">"
                    self._write_link((i, lag_i), (j, 0), new_link, verbosity = self.verbosity)
                    put_head_or_tail = True

                if self.verbosity >= 1 and (i, lag_i) not in self.def_ancs[j]:
                    print("{:10} Marking ({}, {:2}) as anc of {}".format("Update:", i, lag_i, (j, 0)))

                self.def_ancs[j].add((i, lag_i))

                if lag_i == 0:

                    if self.verbosity >= 1 and (j, 0) not in self.def_non_ancs[i]:
                        print("{:10} Marking {} as non-anc of {}".format("Update:",(j, 0), (i, 0)))

                    self.def_non_ancs[i].add((j, 0))

        #######################################################################################################

        return put_head_or_tail

    def _sort_search_set(self, search_set, reference_node):
        """Sort the nodes in search_set by their val_min value with respect to the reference_node. Nodes with higher values appear earlier""" 

        sort_by = [self._get_val_min(reference_node, node) for node in search_set]
        return [x for _, x in sorted(zip(sort_by, search_set), reverse = True)]

    def _freeze_val_min(self):
        """Keep a copy of self.val_min for the sorting of search sets. Within one iteration of a removal phase, the search sets are sorted by the minimum test statistics at the start of the iteration. Otherwise the order would depend on which pairs have already been tested in this iteration, i.e., on the order of the variables"""

        self._val_min_sort = {j: dict(values) for j, values in self.val_min.items()}

    def _unfreeze_val_min(self):
        """Sort search sets by the current values of self.val_min again"""

        self._val_min_sort = None

    def _get_val_min(self, X, Y):
        """Return the minimum test statistic of the variable pair (X, Y), where X and Y can be at any lags within tau_max of each other. The value is read from the copy made by _freeze_val_min if there is one, else from self.val_min"""

        val_min = self.val_min if self._val_min_sort is None else self._val_min_sort

        # self.val_min[j][(i, -tau)] belongs to the pair ((i, -tau), (j, 0)), with i < j for tau = 0. Hence shift the pair such that
        # its later node is at lag 0. (The code of Gerhardus and Runge (2020) reads self.val_min[Y[0]][X] or self.val_min[X[0]][Y]
        # without shifting, which is the entry of another pair unless Y is at lag 0 and after X.)
        lag_YX = Y[1] - X[1]
        if lag_YX < 0:
            return val_min[X[0]][(Y[0], lag_YX)]
        elif lag_YX > 0:
            return val_min[Y[0]][(X[0], -lag_YX)]
        else:
            return val_min[max(X[0], Y[0])][(min(X[0], Y[0]), 0)]

    def _update_val_min(self, X, Y, val):
        """Some conditional independence test for X and Y has given the test statistic value val. Update the val_min dictionary accordingly"""

        if X[1] < 0 or X[0] < Y[0]:
            self.val_min[Y[0]][X] = min(self.val_min[Y[0]][X], np.abs(val))
        else:
            self.val_min[X[0]][Y] = min(self.val_min[X[0]][Y], np.abs(val))

    def _update_pval_max(self, X, Y, pval):
        """Some conditional independence test for X and Y has given the p-value pval. Update the pval_max dictionary accordingly"""

        if X[1] < 0 or X[0] < Y[0]:
            self.pval_max[Y[0]][X] = max(self.pval_max[Y[0]][X], pval)
        else:
            self.pval_max[X[0]][Y] = max(self.pval_max[X[0]][Y], pval)

    def _update_cardinality(self, X, Y, cardinality):
        """X and Y were found conditionally independent given a separating set of cardinality cardinality. Update self.max_cardinality accordingly"""

        if X[1] < 0 or X[0] < Y[0]:
            self.max_cardinality[Y[0]][X] = max(self.max_cardinality[Y[0]][X], cardinality)
        else:
            self.max_cardinality[X[0]][Y] = max(self.max_cardinality[X[0]][Y], cardinality)
