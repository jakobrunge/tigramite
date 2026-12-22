"""Graph helpers shared by LPCMCI, SVARFCI and SVARRFCI.

The three methods represent the partial ancestral graph in the same way:
self.graph_dict[j][(i, -tau)] is the link from (i, -tau) to (j, 0), and
self.graph_full_dict also contains the forward links.
"""

# Author: Andreas Gerhardus, Jakob Runge
#
# License: GNU General Public License v3.0

from itertools import product

import numpy as np


class _PAGHelpers():
    """Mixin with the link, separating set and graph search helpers."""

    def _check_tau_min_tau_max(self):
        """Check whether the choice of tau_min and tau_max is valid."""

        if not 0 <= self.tau_min <= self.tau_max:
            raise ValueError("tau_min = {}, ".format(self.tau_min) + \
                             "tau_max = {}, ".format(self.tau_max) + \
                             "but 0 <= tau_min <= tau_max required.")

    def _check_link_assumptions(self):
        """Check the validity of user-specified 'link_assumptions'.

        The checks assert:
        - Valid dictionary keys
        - Valid edge types
        - That no causal cycle is specified
        - That no almost causal cycle is specified

        The checks do not assert that maximality is not violated."""

        # Ancestorship matrices
        ancs_mat_contemp = np.zeros((self.N, self.N), dtype = "int32")
        ancs_mat = np.zeros((self.N*(self.tau_max + 1),
            self.N*(self.tau_max + 1)), dtype = "int32")

        # Run through the outer dictionary
        for j, links_j in self.link_assumptions.items():

            # Check validity of keys of outer dictionary
            if not 0 <= j <= self.N - 1:
                raise ValueError("The argument 'link_assumptions' must be a "\
                    "dictionary whose keys are in {0, 1, ..., N-1}, where N "\
                    "is the number of component time series. Here, "\
                    f"N = {self.N}.")

            # Run through the inner dictionary
            for (i, lag_i), link_ij in links_j.items():

                # Check validity of keys of inner dictionary
                if i == j and lag_i == 0:
                    raise ValueError(f"The dictionary 'link_assumptions'[{j}] "\
                        f"must not have the key ({j}, 0), because this refers "\
                        "to a self-link.")

                if (not (0 <= i <= self.N - 1)
                    or not (-self.tau_max <= lag_i <= -self.tau_min)):
                    raise ValueError("All values of 'link_assumptions' must "\
                        "be dictionaries whose keys are of the form (i, "\
                        "lag_i), where i in {0, 1, ..., N-1} with N the "\
                        "number of component time series and lag_i in "\
                        "{-tau_max, ..., -tau_min} with tau_max the maximum "\
                        "considered time lag and tau_min the minimum assumed "\
                        f"time lag. Here, N = {self.N} and tau_max = "\
                        f"{self.tau_max} and tau_min = {self.tau_min}.")

                # Check for validity of entries. At the same time mark the
                # ancestorships in ancs_mat_contemp and ancs_mat

                if link_ij == "":

                    # Check for symmetry of lag zero links
                    # (an unspecified entry is an absent link as well)
                    if lag_i == 0:

                        if (self.link_assumptions.get(i) is not None
                            and self.link_assumptions[i].get((j, 0), "") != ""):
                            raise ValueError("The lag zero links specified by "\
                                "'link_assumptions' must be symmetric: Because "\
                                f"'link_assumptions'[{j}][({i}, {0})] = '', "\
                                "there must also be "\
                                f"'link_assumptions'[{i}][({j}, {0})] = ''.")
                    continue

                if len(link_ij) != 3:
                    if lag_i < 0:
                        raise ValueError("Invalid link: "\
                            f"'link_assumptions'[{j}][({i}, {lag_i})] = "\
                            f"{link_ij}. Allowed are: '-?>', '-->', '<?>', "\
                            "'<->', 'o?>', 'o->'.")
                    else:
                        raise ValueError("Invalid link: "\
                            f"'link_assumptions'[{j}][({i}, {lag_i})] = "\
                            f"{link_ij}. Allowed are: '-?>', '-->', '<?>', "\
                            "'<->', 'o?>', 'o->', '<?-', '<--', '<?o', '<-o', "\
                            "'o-o', 'o?o'.")

                if link_ij[0] == "-":

                    if link_ij[2] != ">":
                        raise ValueError("Invalid link: "\
                            f"'link_assumptions'[{j}][({i}, {lag_i})] = "\
                            f"{link_ij}. The first character is '-', which says "\
                            f"that ({i}, {lag_i}) is an ancestor (cause) of "\
                            f"({j}, 0). Hence, ({j}, 0) is a non-ancestor "\
                            f"(non-cause) of ({i}, {lag_i}) and the third "\
                            "character must be '>'.")

                    # Mark the ancestorship
                    if lag_i == 0:
                        ancs_mat_contemp[i, j] = 1
                    for Delta_t in range(0, self.tau_max + 1 - abs(lag_i)):
                        ancs_mat[self.N*(abs(lag_i) + Delta_t) + i,
                            self.N*Delta_t + j] = 1

                elif link_ij[0] in ["<", "o"]:

                    if lag_i < 0:

                        if link_ij[2] != ">":
                            raise ValueError("Invalid link: "\
                                f"'link_assumptions'[{j}][({i}, {lag_i})] = "\
                                f"{link_ij}. Since {lag_i} < 0, ({j}, 0) "\
                                f"cannot be an ancestor (cause) of "\
                                f"({i}, {lag_i}). Hence, the third character "\
                                f"must be '>'.")

                    else:

                        if link_ij[2] not in ["-", ">", "o"]:
                            raise ValueError("Invalid link: "\
                                f"'link_assumptions'[{j}][({i}, {0})] = "\
                                f"{link_ij}. The third character must be one "\
                                "of the following: 1) '-', which says that "\
                                f"({j}, 0) is an ancestor (cause) of "\
                                f"({i}, {0}). 2) '>', which says that "\
                                f"({j}, 0) is a non-ancestor (non-cause) of "\
                                f"({i}, {0}). 3) 'o', which says that it is "\
                                f"unknown whether or not ({j}, {0}) is an "\
                                f"ancestor (cause) of ({i}, {0}).")

                        if link_ij[2] == "-":

                            if link_ij[0] != "<":
                                raise ValueError("Invalid link: "\
                                    f"'link_assumptions'[{j}][({i}, {0})] = "\
                                    f"{link_ij}. The third character is '-', "\
                                    f"which says that ({j}, {0}) is an "\
                                    f"ancestor (cause) of ({i}, 0). Hence, "\
                                    f"({i}, 0) is a non-ancestor (non-cause) "\
                                    f"of ({j}, {0}) and the first character "\
                                    "must be '<'.")

                            # Mark the ancestorship
                            ancs_mat_contemp[j, i] = 1
                            for Delta_t in range(0, self.tau_max + 1):
                                ancs_mat[self.N*Delta_t + j,
                                    self.N*Delta_t + i] = 1

                else:
                    raise ValueError(f"Invalid link: "\
                        f"'link_assumptions'[{j}][({i}, {lag_i})] = "\
                        f"{link_ij}. The first character must be one of the "\
                        f"following: 1) '-', which says that ({i}, {lag_i}) "\
                        f"is an ancestor (cause) of ({j}, 0). 2) '<', which "\
                        f"says that ({i}, {lag_i}) is a non-ancestor "\
                        f"(non-cause) of ({j}, 0). 3) 'o', which says that it "\
                        f"is unknown whether or not ({i}, {lag_i}) is an "\
                        f"ancestor (cause) of ({j}, {0}).")

                if link_ij[1] not in ["-", "?"]:
                    raise ValueError("Invalid link: "\
                        f"'link_assumptions'[{j}][({i}, {lag_i})] = "\
                        f"{link_ij}. The second character must be one of the "\
                        "following: 1) '-', which says that the link "\
                        f"({i}, {lag_i}) {link_ij} ({j}, 0) is definitely "\
                        "part of the graph. 2) '?', which says that the link "\
                        "might be but does not need to be part of the graph.")

                # Check for symmetry of lag zero links
                if lag_i == 0:

                    if (self.link_assumptions.get(i) is None
                        or self.link_assumptions[i].get((j, 0)) is None
                        or self.link_assumptions[i][(j, 0)] != self._reverse_link(link_ij)):
                        raise ValueError(f"The lag zero links specified by "\
                            "'link_assumptions' must be symmetric: Because "\
                            f"'link_assumptions'[{j}][({i}, {0})] = "\
                            f"'{link_ij}' there must also be "\
                            f"'link_assumptions'[{i}][({j}, {0})] = "\
                            f"'{self._reverse_link(link_ij)}'.")

        # Check for contemporaneous cycles
        ancs_mat_contemp_to_N = np.linalg.matrix_power(ancs_mat_contemp, self.N)
        if np.sum(ancs_mat_contemp_to_N) != 0:
            raise ValueError("According to 'link_assumptions', there is a "\
                "contemporaneous causal cycle. Causal cycles are not allowed.")

        # Check for almost directed cycles. The transitive closure is built
        # with boolean operations (a matrix inverse has round-off errors that
        # a comparison with zero takes for directed paths).
        has_directed_path = ancs_mat.astype(bool)
        for k in range(has_directed_path.shape[0]):
            has_directed_path |= np.outer(has_directed_path[:, k],
                                          has_directed_path[k, :])
        for j, links_j in self.link_assumptions.items():
            for (i, lag_i), link_ij in links_j.items():
                if (link_ij != ""
                    and link_ij[0] == "<"
                    and has_directed_path[self.N*abs(lag_i) + i, j]):
                    raise ValueError(f"Inconsistency in 'link_assumptions': "\
                        f"Since 'link_assumptions'[{j}][({i}, {lag_i})] "\
                        f"= {link_ij}, variable ({i}, {lag_i}) is a "\
                        f"non-ancestor (non-cause) of ({j}, 0). At the same "\
                        "time, however, 'link_assumptions' specifies a "\
                        f"directed path (causal path) from ({i}, {lag_i}) to "\
                        f"({j}, 0).")

        # Replace absent entries by ''
        for j in range(self.N):
            if self.link_assumptions.get(j) is None:
                self.link_assumptions[j] = {(i, -tau_i): ""
                    for (i, tau_i) in product(range(self.N), range(self.tau_min, self.tau_max+1))
                    if (tau_i > 0 or i != j)}
            else:
                for (i, tau_i) in product(range(self.N), range(self.tau_min, self.tau_max+1)):
                    if (tau_i > 0 or i != j):
                        if self.link_assumptions[j].get((i, -tau_i)) is None:
                            self.link_assumptions[j][(i, -tau_i)] = ""

    def _initialize_full_graph(self):
        """
        The function _get_na_pds_t() needs to know the future adjacencies of a given node, not only the non-future adjacencies that are
        stored in self.graph_dict. To aid this, this function initializes the dictionary graph_full_dict:

        self.graph_full_dict[j][(i, -tau_i)] contains all adjacencies of (j, 0), in particular those for which tau_i < 0.
        """

        # Build from an empty nested dictionary
        self.graph_full_dict = {j: {} for j in range(self.N)}

        # Run through the entire nested dictionary self.graph_dict
        for j in range(self.N):
            for ((var, lag), link) in self.graph_dict[j].items():

                if link != "":
                    # Add non-future adjacencies
                    self.graph_full_dict[j][(var, lag)] = link

                    # Add the future adjacencies 
                    if lag < 0:
                        self.graph_full_dict[var][(j, -lag)] = self._reverse_link(link)

        # Return nothing
        return None

    def _get_link(self, A, B):
        """Get the current link from node A to B"""

        (var_A, lag_A) = A
        (var_B, lag_B) = B

        if abs(lag_A - lag_B) > self.tau_max:
            return ""
        elif lag_A <= lag_B:
            return self.graph_dict[var_B][(var_A, lag_A - lag_B)]
        else:
            return self._reverse_link(self.graph_dict[var_A][(var_B, lag_B - lag_A)])

    def _write_link(self, A, B, new_link, verbosity = 0):
        """Write the information that the link from node A to node B takes the form of new_link into self.graph_dict. Neither is it assumed
        that at least one of the nodes is at lag 0, nor must A be before B. If A and B are contemporaneous, also the link from B to A is written
        as the reverse of new_link"""

        # Unpack A and B
        (var_A, lag_A) = A
        (var_B, lag_B) = B

        # Write the link from A to B
        if lag_A < lag_B:

            if verbosity >= 1:
                print("{:10} ({},{:2}) {:3} ({},{:2}) ==> ({},{:2}) {:3} ({},{:2}) ".format("Writing:", var_A, lag_A - lag_B, self.graph_dict[var_B][(var_A, lag_A - lag_B)], var_B, 0, var_A, lag_A - lag_B, new_link, var_B, 0))

            self.graph_dict[var_B][(var_A, lag_A - lag_B)] = new_link


        elif lag_A == lag_B:

            if verbosity >= 1:
                print("{:10} ({},{:2}) {:3} ({},{:2}) ==> ({},{:2}) {:3} ({},{:2}) ".format("Writing:", var_A, lag_A - lag_B, self.graph_dict[var_B][(var_A, 0)], var_B, 0, var_A, 0, new_link, var_B, 0))
                print("{:10} ({},{:2}) {:3} ({},{:2}) ==> ({},{:2}) {:3} ({},{:2}) ".format("Writing:", var_B, 0, self.graph_dict[var_A][(var_B, 0)], var_A, 0, var_B, 0, self._reverse_link(new_link), var_A, 0))

            self.graph_dict[var_B][(var_A, 0)] = new_link
            self.graph_dict[var_A][(var_B, 0)] = self._reverse_link(new_link)

        else:

            if verbosity >= 1:
                print("{:10} ({},{:2}) {:3} ({},{:2}) ==> ({},{:2}) {:3} ({},{:2}) ".format("Writing:", var_B, lag_B - lag_A, self.graph_dict[var_A][(var_B, lag_B - lag_A)], var_A, 0, var_B, lag_B - lag_A, self._reverse_link(new_link), var_A, 0))

            self.graph_dict[var_A][(var_B, lag_B - lag_A)] = self._reverse_link(new_link)

    def _save_sepset(self, X, Y, Z):
        """Save Z as a separating set of X and Y. Y is assumed to be at lag 0"""

        # Unpack X and Y
        (i, lag_i) = X
        (j, lag_j) = Y

        assert lag_j == 0

        # Save the sepset
        if lag_i < 0 or i < j:
            self.sepsets[j][X].add(Z)
        else:
            self.sepsets[i][Y].add(Z)

    def _get_sepsets(self, A, B):
        """For two non-adjacent nodes, get their separating sets stored in self.sepsets."""

        (var_A, lag_A) = A
        (var_B, lag_B) = B

        def _shift(Z, lag_B):
            return frozenset([(var, lag + lag_B) for (var, lag) in Z])

        if lag_A < lag_B:
            out = {(_shift(Z, lag_B), status) for (Z, status) in self.sepsets[var_B][(var_A, lag_A - lag_B)]}
        elif lag_A > lag_B:
            out = {(_shift(Z, lag_A), status) for (Z, status) in self.sepsets[var_A][(var_B, lag_B - lag_A)]}
        else:
            out = {(_shift(Z, lag_A), status) for (Z, status) in self.sepsets[max(var_A, var_B)][(min(var_A, var_B), 0)]}

        return out

    def _delete_sepsets(self, X, Y):
        """Delete all separating sets of X and Y. Y is assumed to be at lag 0"""

        # Unpack X and Y
        (i, lag_i) = X
        (j, lag_j) = Y

        assert lag_j == 0

        # Delete the sepsets
        if lag_i < 0 or i < j:
            self.sepsets[j][X] = set()
        else:
            self.sepsets[i][Y] = set()

    def _find_adj(self, graph, node, patterns, exclude=None, ignore_time_bounds=True):
        """Find adjacencies of node matching patterns."""
        
        # Setup
        i, lag_i = node
        if exclude is None: exclude = []
        if type(patterns) == str:
            patterns = [patterns]

        # Init
        adj = []
        # Find adjacencies going forward/contemp
        for k, lag_ik in zip(*np.where(graph[i,:,:])):  
            matches = [self._match_link(patt, graph[i, k, lag_ik]) for patt in patterns]
            if np.any(matches):
                match = (k, lag_i + lag_ik)
                if match not in adj and (k, lag_i + lag_ik) not in exclude and (-self.tau_max <= lag_i + lag_ik <= 0 or ignore_time_bounds):
                    adj.append(match)
        
        # Find adjacencies going backward/contemp
        for k, lag_ki in zip(*np.where(graph[:,i,:])):  
            matches = [self._match_link(self._reverse_link(patt), graph[k, i, lag_ki]) for patt in patterns]
            if np.any(matches):
                match = (k, lag_i - lag_ki)
                if match not in adj and (k, lag_i - lag_ki) not in exclude and (-self.tau_max <= lag_i - lag_ki <= 0 or ignore_time_bounds):
                    adj.append(match)
     
        return adj

    def _get_non_future_adj(self, node_list):
        """Return all non-future adjacencies of all nodes in node_list"""

        # Build the output starting from an empty set
        out = set()

        # For each node W in node_list ...
        for A in node_list:
            # Unpack A
            (var_A, lag_A) = A
            # Add all (current) non-future adjacencies of A to the set out
            out = out.union({(var, lag + lag_A) for ((var, lag), link) in self.graph_dict[var_A].items() if len(link) > 0 and lag + lag_A >= -self.tau_max})

        # Return the desired set
        return out

    def _is_smaller(self, X, Y):
        """
        A node X is said to be smaller than node Y if
        i)  X is before Y or
        ii) X and Y are contemporaneous and the variable index of X is smaller than that of Y.

        Return True if X is smaller than Y, else return False
        """

        return (X[1] < Y [1]) or (X[1] == Y[1] and X[0] < Y[0])

    def _get_pair_key_and_new_link(self, A, B, link_AB):
        """The link from A to B takes the form link_AB. Bring this information into a form appropriate for the output of rule applications"""

        (var_A, lag_A) = A
        (var_B, lag_B) = B

        if lag_A <= lag_B:
            return ((var_A, var_B, lag_A - lag_B), link_AB)
        elif lag_A > lag_B:
            return ((var_B, var_A, lag_B - lag_A), self._reverse_link(link_AB))

    def _match_link(self, pattern, link):
        """Matches pattern including wildcards with link."""
        
        if pattern == '' or link == '':
            return True if pattern == link else False
        else:
            left_mark, middle_mark, right_mark = pattern
            if left_mark != '*':
                if left_mark == '+':
                    if link[0] not in ['<', 'o']: return False
                else:
                    if link[0] != left_mark: return False

            if right_mark != '*':
                if right_mark == '+':
                    if link[2] not in ['>', 'o']: return False
                else:
                    if link[2] != right_mark: return False    
            
            if middle_mark != '*' and link[1] != middle_mark: return False    
                       
            return True

    def _dict2graph(self):
        """Convert self.graph_dict to graph array of shape (N, N, self.tau_max + 1)."""

        graph = np.zeros((self.N, self.N, self.tau_max + 1), dtype='U3')
        for j in range(self.N):
            for adj in self.graph_dict[j]:
                (i, lag_i) = adj
                graph[i, j, abs(lag_i)] = self.graph_dict[j][adj]

        return graph

    def _is_match(self, graph, X, Y, pattern_ij):
        """Check whether the link between X and Y agrees with pattern_ij"""

        (i, lag_i) = X
        (j, lag_j) = Y
        tauij = lag_j - lag_i
        if abs(tauij) >= graph.shape[2]:
            return False
        return ((tauij >= 0 and self._match_link(pattern_ij, graph[i, j, tauij])) or
               (tauij < 0 and self._match_link(self._reverse_link(pattern_ij), graph[j, i, abs(tauij)])))

    def _find_triples(self, pattern_ij, pattern_jk, pattern_ik):
        """Find triples (i, lag_i), (j, lag_j), (k, lag_k) that match patterns."""
  
        # Graph as array makes it easier to search forward AND backward in time
        graph = self._dict2graph()

        # print(graph[:,:,0])
        # print(graph[:,:,1])
        # print("matching ", pattern_ij, pattern_jk, pattern_ik)

        matched_triples = []
                
        for i in range(self.N):
            # Set lag_i = 0 without loss of generality, will be adjusted at end
            lag_i = 0
            adjacencies_i = self._find_adj(graph, (i, lag_i), pattern_ij)
            # print(i, adjacencies_i)
            for (j, lag_j) in adjacencies_i:

                adjacencies_j = self._find_adj(graph, (j, lag_j), pattern_jk,
                                          exclude=[(i, lag_i)])
                # print(j, adjacencies_j)
                for (k, lag_k) in adjacencies_j:
                    if self._is_match(graph, (i, lag_i), (k, lag_k), pattern_ik):                            
                        # Now use stationarity and shift triple such that the right-most
                        # node (on a line t=..., -2, -1, 0, 1, 2, ...) is at lag 0
                        righmost_lag = max(lag_i, lag_j, lag_k)
                        match = ((i, lag_i - righmost_lag), 
                                 (j, lag_j - righmost_lag),
                                 (k, lag_k - righmost_lag))
                        largest_lag = min(lag_i - righmost_lag, lag_j - righmost_lag, lag_k - righmost_lag)
                        if match not in matched_triples and \
                            -self.tau_max <= largest_lag <= 0:
                            matched_triples.append(match)                       
                
        return matched_triples  

    def _find_quadruples(self, pattern_ij, pattern_jk, pattern_ik, 
                               pattern_il, pattern_jl, pattern_kl):
        """Find quadruples (i, lag_i), (j, lag_j), (k, lag_k), (l, lag_l) that match patterns."""
  
        # We assume this later
        assert pattern_il != ''

        # Graph as array makes it easier to search forward AND backward in time
        graph = self._dict2graph()

        matched_quadruples = []
                
        # First get triple ijk
        ijk_triples = self._find_triples(pattern_ij, pattern_jk, pattern_ik)

        for triple in ijk_triples:
            # Unpack triple
            (i, lag_i), (j, lag_j), (k, lag_k) = triple

            # Search through adjacencies
            adjacencies = set(self._find_adj(graph, (i, lag_i), pattern_il,
                                          exclude=[(j, lag_j), (k, lag_k)]))
            if pattern_jl != '':
                adjacencies = adjacencies.intersection(set(
                                self._find_adj(graph, (j, lag_j), pattern_jl,
                                          exclude=[(i, lag_i), (k, lag_k)])))
            else:
                adjacencies = set([adj for adj in adjacencies 
                                if self._is_match(graph, (j, lag_j), adj, '')])

            if pattern_kl != '':
                adjacencies = adjacencies.intersection(set(
                                self._find_adj(graph, (k, lag_k), pattern_kl,
                                          exclude=[(i, lag_i), (j, lag_j)])))
            else:
                adjacencies = set([adj for adj in adjacencies 
                                if self._is_match(graph, (k, lag_k), adj, '')])

            for adj in adjacencies:
                (l, lag_l) = adj
                    
                # Now use stationarity and shift quadruple such that the right-most
                # node (on a line t=..., -2, -1, 0, 1, 2, ...) is at lag 0
                righmost_lag = max(lag_i, lag_j, lag_k, lag_l)
                match = ((i, lag_i - righmost_lag), 
                         (j, lag_j - righmost_lag),
                         (k, lag_k - righmost_lag),
                         (l, lag_l - righmost_lag),
                         )
                largest_lag = min(lag_i - righmost_lag, 
                                  lag_j - righmost_lag, 
                                  lag_k - righmost_lag,
                                  lag_l - righmost_lag,
                                  )
                if match not in matched_quadruples and \
                    -self.tau_max <= largest_lag <= 0:
                    matched_quadruples.append(match)                       
                
        return matched_quadruples 

    def _get_R4_discriminating_paths(self, triple, max_length = np.inf):
        """Find all discriminating paths starting from triple"""

        def _search(path_taken, max_length):

            # Get the last visited node and its link to Y
            last_node = path_taken[-1]
            link_to_Y = self._get_link(last_node, path_taken[0])

            # Base Case: If the current path is a discriminating path, return it as single entry of a list
            if len(path_taken) > 3 and link_to_Y == "":
                return [path_taken]            

            # If the current path is not a discriminating path, continue the path
            paths = []

            if self._get_link(last_node, path_taken[-2])[0] == "<" and link_to_Y == "-->" and len(path_taken) < max_length:

                # Search through all adjacencies of the last node
                for (var, lag) in self.graph_full_dict[last_node[0]].keys():

                    # Build the next node and get its link to the previous
                    next_node = (var, lag + last_node[1])
                    next_link = self._get_link(next_node, last_node)

                    # Check whether this node can be visited
                    if next_node[1] <= 0 and next_node[1] >= -self.tau_max and next_node not in path_taken and self._match_link("*->", next_link):

                        # Recursive call
                        paths.extend(_search(path_taken[:] + [next_node], max_length))

            # Return the list of discriminating paths
            return paths

        # Unpack the triple
        (W, V, Y) = triple

        # Return all discriminating paths starting at this triple
        return _search([Y, V, W], max_length)

    def _fix_all_edges(self):
        """Set the middle mark of all links to '-'"""

        for j in range(self.N):
            for (i, lag_i) in self.graph_dict[j].keys():

                link = self._get_link((i, lag_i), (j, 0))
                if len(link) > 0:
                    new_link = link[0] + "-" + link[2]
                    self.graph_dict[j][(i, lag_i)] = new_link

    def _print_graph_dict(self):
        """Print all links in graph_dict"""

        for j in range(self.N):
            for ((i, lag_i), link) in self.graph_dict[j].items():
                if len(link) > 0 and (lag_i < 0 or i < j):
                    print("({},{:2}) {} {}".format(i, lag_i, link, (j, 0)))
