"""Tigramite causal discovery for time series."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

from __future__ import print_function
import functools
import inspect
import itertools
import warnings
from copy import deepcopy
import numpy as np
from tigramite._link_utils import reverse_link, links_to_graph
from joblib import Parallel, delayed
from tigramite.independence_tests.independence_tests_base import (
    _call_model_selection_criterion)
from tigramite._too_few_samples import reports_untestable, TooFewSamplesWarning
from tigramite.results import discovery_run, DEFAULT_PC_ALPHA_GRID
from tigramite.warning_codes import _warn, nested_run

def memoize_ci_tests(method):
    """Decorator for causal discovery methods that repeat identical CI tests.

    During one call of ``method``, ``cond_ind_test.run_test`` answers repeated
    calls with identical arguments from a memo instead of constructing the
    data array again (the existing ``cached_ci_results`` lookup needs that
    array to hash it). The results are the same as without the memo. The memo
    is discarded when ``method`` returns, so changes to the dataframe between
    calls (e.g., RPCMCI updating the mask) are seen.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        test = self.cond_ind_test
        if getattr(test, '_run_test_memo', None) is not None:
            return method(self, *args, **kwargs)
        test._run_test_memo = {}
        try:
            return method(self, *args, **kwargs)
        finally:
            test._run_test_memo = None
    return wrapper

class PCMCIbase():
    r"""PCMCI base class.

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
        the conditioning-parents estimated with PC algorithm.
    val_min : dictionary
        Dictionary of form val_min[j][(i, -tau)] = float
        containing the minimum absolute test statistic value for each link estimated in
        the PC algorithm.
    pval_max : dictionary
        Dictionary of form pval_max[j][(i, -tau)] = float containing the maximum
        p-value for each link estimated in the PC algorithm.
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
        # Set the data for this iteration of the algorithm
        self.dataframe = dataframe
        # Set the conditional independence test to be used
        self.cond_ind_test = deepcopy(cond_ind_test)
        if isinstance(self.cond_ind_test, type):
            raise ValueError("PCMCI requires that cond_ind_test "
                             "is instantiated, e.g. cond_ind_test =  "
                             "ParCorr().")
        self.cond_ind_test.set_dataframe(self.dataframe)
        # Set the verbosity for debugging/logging messages
        self.verbosity = verbosity
        # Set the variable names 
        self.var_names = self.dataframe.var_names

        # Store the shape of the data in the T and N variables
        self.T = self.dataframe.T
        self.N = self.dataframe.N


    def _reverse_link(self, link):
        """Reverse a given link, taking care to replace > with < and vice versa."""
        return reverse_link(link)

    def _check_cyclic(self, link_dict):
        """Return True if the link_dict has a contemporaneous cycle.

        """

        path = set()
        visited = set()

        def visit(vertex):
            if vertex in visited:
                return False
            visited.add(vertex)
            path.add(vertex)
            for itaui in link_dict.get(vertex, ()):
                i, taui = itaui
                link_type = link_dict[vertex][itaui] 
                if taui == 0 and link_type in ['-->', '-?>']:
                    if i in path or visit(i):
                        return True
            path.remove(vertex)
            return False

        return any(visit(v) for v in link_dict)

    def _set_link_assumptions(self, link_assumptions, tau_min, tau_max,
                       remove_contemp=False):
        """Helper function to set and check the link_assumptions argument

        Parameters
        ----------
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
        tau_min : int
            Minimum time delay to test.
        tau_max : int
            Maximum time delay to test.
        remove_contemp : bool
            Whether contemporaneous links (at lag zero) should be removed.

        Returns
        -------
        link_assumptions : dict
            Cleaned links.
        """
        # Copy and pass into the function
        _int_link_assumptions = deepcopy(link_assumptions)
        # Set the default selected links if none are set
        _vars = list(range(self.N))
        _lags = list(range(-(tau_max), -tau_min + 1, 1))
        if _int_link_assumptions is None:
            _int_link_assumptions = {}
            # Set the default as all combinations
            for j in _vars:
                _int_link_assumptions[j] = {}
                for i in _vars:
                    for lag in range(tau_min, tau_max + 1):
                        if not (i == j and lag == 0):
                            if lag == 0:
                                _int_link_assumptions[j][(i, 0)] = 'o?o'
                            else:
                                _int_link_assumptions[j][(i, -lag)] = '-?>'
  
        else:

            if remove_contemp:
                for j in _int_link_assumptions.keys():
                    _int_link_assumptions[j] = {link:_int_link_assumptions[j][link] 
                                        for link in _int_link_assumptions[j]
                                         if link[1] != 0}

        valid_types = [
                    'o-o',
                    'o?o',
                    '-->',
                    '-?>',
                    '<--',
                    '<?-',
                        ]

        # For lagged links the tail mark is given by time order, so 'o->' and
        # 'o?>' (as returned by build_link_assumptions) mean '-->' and '-?>'
        valid_lagged_types = valid_types + ['o->', 'o?>']

        # Check the link types as given (before lagged links are oriented)
        for j in _int_link_assumptions:
            for link, link_type in _int_link_assumptions[j].items():
                if link_type not in (valid_lagged_types if link[1] != 0
                                     else valid_types):
                    raise ValueError(
                        "link_assumptions[%s][%s] = %r is not a valid link "
                        "type; valid are %s." % (
                            j, link, link_type,
                            str(valid_lagged_types if link[1] != 0
                                else valid_types)))
                if link[1] != 0 and link_type in ('<--', '<?-'):
                    raise ValueError(
                        "link_assumptions[%s][%s] = %r points backwards in "
                        "time. A lagged link can only point from the past to "
                        "the present: use '-->' (exists) or '-?>' (may "
                        "exist) for %s --> (%s, 0). A lagged link in the "
                        "other direction is link_assumptions[%s][(%s, %s)]; "
                        "a link that is left out of the dictionary is "
                        "assumed absent."
                        % (j, link, link_type, link, j, link[0], j,
                           link[1]))

        # Make contemporaneous assumptions consistent and orient lagged links
        for j in _vars:
            for link in _int_link_assumptions[j]:
                i, tau = link
                link_type = _int_link_assumptions[j][link]
                if tau == 0:
                    if (j, 0) in _int_link_assumptions[i]:
                        if _int_link_assumptions[j][link] != self._reverse_link(_int_link_assumptions[i][(j, 0)]):
                            raise ValueError("Inconsistent link assumptions for indices %d - %d " %(i, j))
                    else:
                        _int_link_assumptions[i][(j, 0)] = self._reverse_link(_int_link_assumptions[j][link])
                else:
                    # Orient lagged links by time order while leaving the
                    # middle mark ('o-o' and 'o?o' leave the orientation open)
                    new_link_type = '-' + link_type[1] + '>'
                    _int_link_assumptions[j][link] = new_link_type

        # Otherwise, check that our assumptions are sane
        # Check that the link_assumptions refer to links that are inside the
        # data range and types
        _key_set = set(_int_link_assumptions.keys())
        valid_entries = _key_set == set(range(self.N))

        for links in _int_link_assumptions.values():
            if isinstance(links, dict) and len(links) == 0:
                continue
            for var, lag in links:
                if var not in _vars or lag not in _lags:
                    valid_entries = False
                if links[(var, lag)] not in valid_types:
                    valid_entries = False


        if not valid_entries:
            raise ValueError("link_assumptions"
                             " must be dictionary with keys for all [0,...,N-1]"
                             " variables and contain only links from "
                             "these variables in range [tau_min, tau_max] "
                             "and with link types in %s" %str(valid_types))

        # Check for contemporaneous cycles
        if self._check_cyclic(_int_link_assumptions):
            raise ValueError("link_assumptions has contemporaneous cycle(s).")

        # Return the _int_link_assumptions
        return _int_link_assumptions

    def _dict_to_matrix(self, val_dict, tau_max, n_vars, default=1):
        """Helper function to convert dictionary to matrix format.

        Parameters
        ---------
        val_dict : dict
            Dictionary of form {0:{(0, -1):float, ...}, 1:{...}, ...}.
        tau_max : int
            Maximum lag.
        n_vars : int
            Number of variables.
        default : int
            Default value for entries not part of val_dict.

        Returns
        -------
        matrix : array of shape (N, N, tau_max+1)
            Matrix format of p-values and test statistic values.
        """
        matrix = np.ones((n_vars, n_vars, tau_max + 1))
        matrix *= default

        for j in val_dict.keys():
            for link in val_dict[j].keys():
                k, tau = link
                if tau == 0:
                    matrix[k, j, 0] = matrix[j, k, 0] = val_dict[j][link]
                else:
                    matrix[k, j, abs(tau)] = val_dict[j][link]
        return matrix


    def _check_tau_limits(self, tau_min, tau_max):
        """Check the tau limits adhere to 0 <= tau_min <= tau_max.

        Parameters
        ----------
        tau_min : float
            Minimum tau value.
        tau_max : float
            Maximum tau value.
        """
        if not 0 <= tau_min <= tau_max:
            raise ValueError("tau_max = %d, " % (tau_max) + \
                             "tau_min = %d, " % (tau_min) + \
                             "but 0 <= tau_min <= tau_max")

    def get_corrected_pvalues(self, p_matrix,
                              fdr_method='fdr_bh',
                              exclude_contemporaneous=True,
                              tau_min=0,
                              tau_max=1,
                              link_assumptions=None,
                              ):
        """Returns p-values corrected for multiple testing.

        Currently implemented is Benjamini-Hochberg False Discovery Rate
        method. Correction is performed either among all links if
        exclude_contemporaneous==False, or only among lagged links.

        Parameters
        ----------
        p_matrix : array-like
            Matrix of p-values. Must be of shape (N, N, tau_max + 1).
        tau_min : int, default: 0
            Minimum time lag. Only used as consistency check of link_assumptions. 
        tau_max : int, default: 1
            Maximum time lag. Must be larger than or equal to tau_min. Only used as 
            consistency check of link_assumptions. 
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
        fdr_method : str, optional (default: 'fdr_bh')
            Correction method, currently implemented is Benjamini-Hochberg
            False Discovery Rate method.     
        exclude_contemporaneous : bool, optional (default: True)
            Whether to exclude contemporaneous links from correction.

        Returns
        -------
        q_matrix : array-like
            Matrix of shape (N, N, tau_max + 1) containing corrected p-values.
        """

        def _ecdf(x):
            """No frills empirical cdf used in fdr correction.
            """
            nobs = len(x)
            return np.arange(1, nobs + 1) / float(nobs)

        # Get the shape parameters from the p_matrix
        _, N, tau_max_plusone = p_matrix.shape
        # Check the limits on tau
        self._check_tau_limits(tau_min, tau_max)
        # Include only link_assumptions if given
        if link_assumptions != None:
            # Create a mask for these values
            mask = np.zeros((N, N, tau_max_plusone), dtype='bool')
            _int_link_assumptions = self._set_link_assumptions(link_assumptions, tau_min, tau_max)
            for j, links_ in _int_link_assumptions.items():
                for link in links_:
                    i, lag = link
                    if _int_link_assumptions[j][link] not in ["<--", "<?-"]:    
                        mask[i, j, abs(lag)] = True
        else:
            # Create a mask for these values
            mask = np.ones((N, N, tau_max_plusone), dtype='bool')
        # Ignore values from lag-zero 'autocorrelation' indices
        mask[range(N), range(N), 0] = False
        # Exclude all contemporaneous values if requested
        if exclude_contemporaneous:
            mask[:, :, 0] = False
        # Create the return value
        q_matrix = np.array(p_matrix)
        # Use the multiple tests function
        if fdr_method is None or fdr_method == 'none':
            pass
        elif fdr_method == 'fdr_bh':
            pvs = p_matrix[mask]
            pvals_sortind = np.argsort(pvs)
            pvals_sorted = np.take(pvs, pvals_sortind)

            ecdffactor = _ecdf(pvals_sorted)

            pvals_corrected_raw = pvals_sorted / ecdffactor
            pvals_corrected = np.minimum.accumulate(
                pvals_corrected_raw[::-1])[::-1]
            del pvals_corrected_raw

            pvals_corrected[pvals_corrected > 1] = 1
            pvals_corrected_ = np.empty_like(pvals_corrected)
            pvals_corrected_[pvals_sortind] = pvals_corrected
            del pvals_corrected

            q_matrix[mask] = pvals_corrected_

        else:
            raise ValueError('Only FDR method fdr_bh implemented')

        # Return the new matrix
        return q_matrix


    def _get_adj_time_series(self, graph, include_conflicts=True, sort_by=None):
        """Helper function that returns dictionary of adjacencies from graph.

        Parameters
        ----------
        graph : array of shape [N, N, tau_max+1]
            Resulting causal graph, see description above for interpretation.
        include_conflicts : bool, optional (default: True)
            Whether conflicting links (marked as 'x-x' in graph) should be returned.
        sort_by : dict or None, optional (default: None)
            If not None, the adjacencies are sorted by the absolute values of
            the corresponding entries.

        Returns
        -------
        adjt : dictionary
            Adjacency dictionary.
        """
        N, N, tau_max_plusone = graph.shape
        adjt = {}
        if include_conflicts:
            for j in range(N):
                where = np.where(graph[:, j, :] != "")
                adjt[j] = list(zip(*(where[0], -where[1])))
        else:
            for j in range(N):
                where = np.where(np.logical_and.reduce((graph[:,j,:] != "", 
                                                        graph[:,j,:] != "x-x",
                                                        graph[:,j,:] != "x?x")))
                # where = np.where(graph[:, j, :] == 1)
                adjt[j] = list(zip(*(where[0], -where[1])))

        if sort_by is not None:
            for j in range(N):
                # Get the absolute value for all the test statistics
                abs_values = {k: np.abs(sort_by[j][k]) for k in list(sort_by[j])
                              if k in adjt[j]}
                adjt[j] = sorted(abs_values, key=abs_values.get, reverse=True)

        return adjt

    def _get_adj_time_series_contemp(self, graph, include_conflicts=True,
                                     sort_by=None):
        """Helper function that returns dictionary of contemporaneous
        adjacencies from graph.

        Parameters
        ----------
        graph : array of shape [N, N, tau_max+1]
            Resulting causal graph, see description above for interpretation.
        include_conflicts : bool, optional (default: True)
            Whether conflicting links (marked as 'x-x' in graph) should be returned.
        sort_by : dict or None, optional (default: None)
            If not None, the adjacencies are sorted by the absolute values of
            the corresponding entries.

        Returns
        -------
        adjt : dictionary
            Contemporaneous adjacency dictionary.
        """
        N, N, tau_max_plusone = graph.shape
        adjt = self._get_adj_time_series(graph,
                                         include_conflicts=include_conflicts,
                                         sort_by=sort_by)
        for j in range(N):
            adjt[j] = [a for a in adjt[j] if a[1] == 0]
            # adjt[j] = list(np.where(graph[:,j,0] != 0)[0])

        return adjt


    def _get_simplicial_node(self, circle_cpdag, variable_order):
        """Find simplicial nodes in circle component CPDAG.

        A vertex V is simplicial if all vertices adjacent to V are also adjacent
        to each other (form a clique).

        Parameters
        ----------
        circle_cpdag : array of shape (N, N, tau_max+1)
            Circle component of PCMCIplus graph.
        variable_order : list of length N
            Order of variables in which to search for simplicial nodes.

        Returns
        -------
        (j, adj_j) or None
            First found simplicial node and its adjacencies.
        """

        for j in variable_order:
            adj_j = np.where(np.logical_or(circle_cpdag[:,j,0] == "o-o",
                                           circle_cpdag[:,j,0] == "o?o"))[0].tolist()

            # Make sure the node has any adjacencies
            all_adjacent = len(adj_j) > 0

            # If it has just one adjacency, it's also simplicial
            if len(adj_j) == 1:
                return (j, adj_j)  
            else:
                for (var1, var2) in itertools.combinations(adj_j, 2):
                    if circle_cpdag[var1, var2, 0] == "": 
                        all_adjacent = False
                        break

                if all_adjacent:
                    return (j, adj_j)

        return None

    def _get_dag_from_cpdag(self, cpdag_graph, variable_order):
        """Yields one member of the Markov equivalence class of a CPDAG.

        Conflicting contemporaneous links (``x-x``) are adjacencies with an
        unknown orientation; they are treated like ``o-o`` links, so every
        adjacency of the CPDAG is kept and oriented.

        Used in run_optimize_alpha_of to run model selection on the output of
        PCMCIplus in order to, e.g., optimize pc_alpha.

        Based on Zhang 2008, Theorem 2 (simplified for CPDAGs): Let H be the
        graph resulting from the following procedure applied to a CPDAG:
 
        Consider the circle component of the CPDAG (sub graph consisting of all
        o-o edges, i.e., only for contemporaneous links), CPDAG^C and turn into
        a DAG with no unshielded colliders. Then H is a member of the Markov
        equivalence class of the CPDAG.

        We use the approach mentioned in Colombo and Maathuis (2015) Lemma 7.6:
        First note that CPDAG^C is chordal, that is, any cycle of length four or
        more has a chord, which is an edge joining two vertices that are not
        adjacent in the cycle; see the proof of Lemma 4.1 of Zhang (2008b). Any
        chordal graph with more than one vertex has two simplicial vertices,
        that is, vertices V such that all vertices adjacent to V are also
        adjacent to each other. We choose such a vertex V1 and orient any edges
        incident to V1 into V1. Since V1 is simplicial, this does not create
        unshielded colliders. We then remove V1 and these edges from the graph.
        The resulting graph is again chordal and therefore again has at least
        two simplicial vertices. Choose such a vertex V2, and orient any edges
        incident to V2 into V2. We continue this procedure until all edges are
        oriented. The resulting ordering is called a perfect elimination scheme
        for CPDAG^C. Then the combined graph with the directed edges already
        contained in the CPDAG is returned.

        A finite-sample result need not have a chordal circle component. If
        no simplicial vertex is left, the first vertex in variable_order that
        still has undirected links is used instead, so all links are
        oriented. The result is then not necessarily Markov equivalent to the
        input, but every adjacency enters the model selection score.

        Parameters
        ----------
        cpdag_graph : array of shape (N, N, tau_max+1)
            Result of PCMCIplus, a CPDAG.
        variable_order : list of length N
            Order of variables in which to search for simplicial nodes.

        Returns
        -------
        dag : array of shape (N, N, tau_max+1)
            One member of the Markov equivalence class of the CPDAG.
        """

        # Initialize resulting MAG
        dag = np.copy(cpdag_graph)

        # Turn circle component CPDAG^C into a DAG with no unshielded colliders.
        circle_cpdag = np.copy(cpdag_graph)
        # All lagged links are directed by time, remove them here
        circle_cpdag[:,:,1:] = ""
        # Conflicting links are adjacencies with unknown orientation
        circle_cpdag[circle_cpdag=="x-x"] = "o-o"
        # Find undirected links, remove directed links
        for i, j, tau in zip(*np.where(circle_cpdag != "")):
            if circle_cpdag[i,j,0][1] == '?':
                raise ValueError("Invalid middle mark.")
            if circle_cpdag[i,j,0] == "-->":
                circle_cpdag[i,j,0] = ""

        def has_directed_path(start, end):
            # Whether dag has a contemporaneous directed path
            # start --> ... --> end
            seen = set([start])
            stack = [start]
            while stack:
                node = stack.pop()
                for child in np.where(dag[node, :, 0] == "-->")[0]:
                    if child == end:
                        return True
                    if child not in seen:
                        seen.add(child)
                        stack.append(child)
            return False

        def next_node():
            node = self._get_simplicial_node(circle_cpdag, variable_order)
            if node is None:
                # Circle component not chordal: continue with the first
                # vertex in variable_order that has undirected links left.
                for j in variable_order:
                    adj_j = np.where(circle_cpdag[:, j, 0] == "o-o")[0].tolist()
                    if len(adj_j) > 0:
                        return (j, adj_j)
            return node

        # Iterate through simplicial nodes
        simplicial_node = next_node()
        while simplicial_node is not None:

            # Choose such a vertex V1 and orient any edges incident to V1 into
            # V1 in the MAG and remove V1 and these edges from the circle
            # component PAG
            (j, adj_j) = simplicial_node
            for var in adj_j:
                if has_directed_path(j, var):
                    # Only possible for a circle component that is not
                    # chordal (finite samples, conflicting links): orient
                    # the other way to keep the graph acyclic
                    dag[j, var, 0] = "-->"
                    dag[var, j, 0] = "<--"
                else:
                    dag[var, j, 0] = "-->"
                    dag[j, var, 0] = "<--"
                circle_cpdag[var, j, 0] = circle_cpdag[j, var, 0] = "" 

            # Iterate
            simplicial_node = next_node()

        return dag

    def get_cpdag_from_dag(self, dag, link_assumptions=None):
        """Returns the CPDAG (stationary time series essential graph) of a
        fully oriented stationary DAG template.

        Lagged orientations are kept (time order), contemporaneous edges
        are reset to 'o-o', template-level unshielded colliders are
        oriented, and the result is closed under Meek rules R1-R4 with
        stationary tying (R1 admits lagged premises; R2-R4 are
        contemporaneous). By the stationary completeness result the output
        equals the enumerate-and-intersect essential graph.

        Parameters
        ----------
        dag : array of shape (N, N, tau_max+1)
            Fully oriented stationary DAG template with string marks:
            '-->' / '<--' at lag 0 (both directions filled), '-->' for
            lagged links, '' for absent links.
        link_assumptions : dict, optional (default: None)
            Background knowledge of form {j:{(i, -tau): link_type, ...}, ...}
            as in _set_link_assumptions. The orientations '-->', '-?>',
            '<--', '<?-' of contemporaneous links in the DAG are kept before
            the Meek rules are applied; the result is then the maximally
            oriented PDAG. They must agree with the DAG.

        Returns
        -------
        cpdag : array of shape (N, N, tau_max+1)
            Compelled contemporaneous edges as '-->' / '<--', reversible
            ones as 'o-o', lagged part unchanged.
        """
        g = np.asarray(dag).copy()
        if g.ndim != 3 or g.shape[0] != g.shape[1]:
            raise ValueError("dag must have shape (N, N, tau_max+1), got %s"
                             % (g.shape,))
        N, _N2, P1 = g.shape
        p = P1 - 1

        # ---- input validation: a fully oriented stationary DAG template ----
        for i in range(N):
            if g[i, i, 0] != "":
                raise ValueError("dag[%d, %d, 0] = %r: no contemporaneous "
                                 "self-link allowed" % (i, i, g[i, i, 0]))
            for j in range(N):
                m = g[i, j, 0]
                if m not in ("", "-->", "<--"):
                    raise ValueError("dag[%d, %d, 0] = %r: contemporaneous "
                                     "marks must be '', '-->' or '<--' "
                                     "(fully oriented DAG; no 'o-o'/'x-x')"
                                     % (i, j, m))
                mirror = {"": "", "-->": "<--", "<--": "-->"}[m]
                if g[j, i, 0] != mirror:
                    raise ValueError("dag[%d, %d, 0] = %r but dag[%d, %d, 0] "
                                     "= %r: contemporaneous marks must be "
                                     "mirrored" % (i, j, m, j, i, g[j, i, 0]))
                for tau in range(1, p + 1):
                    if g[i, j, tau] not in ("", "-->"):
                        raise ValueError("dag[%d, %d, %d] = %r: lagged marks "
                                         "must be '' or '-->'"
                                         % (i, j, tau, g[i, j, tau]))
        # contemporaneous acyclicity (Kahn)
        indeg = [sum(1 for i in range(N) if g[i, j, 0] == "-->")
                 for j in range(N)]
        queue = [j for j in range(N) if indeg[j] == 0]
        seen = 0
        while queue:
            v = queue.pop()
            seen += 1
            for w in range(N):
                if g[v, w, 0] == "-->":
                    indeg[w] -= 1
                    if indeg[w] == 0:
                        queue.append(w)
        if seen < N:
            cyc = [j for j in range(N) if indeg[j] > 0]
            raise ValueError("dag contains a contemporaneous cycle through "
                             "variables %s" % (cyc,))

        def adjacent(gg, a, b):
            (i, la), (j, lb) = a, b
            d = la - lb
            if i == j and d == 0:
                return False
            if abs(d) > p:
                return False
            if d == 0:
                return bool(gg[i, j, 0])
            if d < 0:
                return bool(gg[i, j, -d])
            return bool(gg[j, i, d])

        def collider_set(gg):
            # template-level unshielded collider triples (c at slice 0)
            out = set()
            for j in range(N):
                c = (j, 0)
                pars = []
                for i in range(N):
                    if i != j and gg[i, j, 0] == "-->":
                        pars.append((i, 0))
                    for tau in range(1, p + 1):
                        if gg[i, j, tau] == "-->":
                            pars.append((i, -tau))
                for x in range(len(pars)):
                    for y in range(x + 1, len(pars)):
                        a, b = pars[x], pars[y]
                        if not adjacent(gg, a, b):
                            out.add((c, frozenset((a, b))))
            return out

        ref_coll = collider_set(g)
        out = g.copy()
        for i in range(N):
            for j in range(N):
                if i != j and out[i, j, 0] in ("-->", "<--"):
                    out[i, j, 0] = "o-o"
        # collider phase
        for (c, pr) in ref_coll:
            (j, _z) = c
            for (i, lag) in pr:
                if lag == 0:
                    out[i, j, 0] = "-->"
                    out[j, i, 0] = "<--"

        # background knowledge
        if link_assumptions is not None:
            for j in link_assumptions:
                for (i, lag), link in link_assumptions[j].items():
                    if lag != 0 or g[i, j, 0] == "" or link[0] == link[2]:
                        continue
                    if link[2] == ">":
                        tail, head = i, j
                    else:
                        tail, head = j, i
                    if g[tail, head, 0] != "-->":
                        raise ValueError("dag contradicts the link assumption "
                                         "%s for the link %d - %d"
                                         % (link, i, j))
                    out[tail, head, 0] = "-->"
                    out[head, tail, 0] = "<--"

        # Meek fixpoint
        def adj(a, b):
            return adjacent(out, a, b)

        def dir_into(node):
            j, lag = node
            res = []
            for i in range(N):
                if i != j and out[i, j, 0] == "-->":
                    res.append((i, lag))
                for tau in range(1, p + 1):
                    if out[i, j, tau] == "-->":
                        res.append((i, lag - tau))
            return res

        changed = True
        while changed:
            changed = False
            for b in range(N):
                for c in range(N):
                    if b == c or out[b, c, 0] != "o-o":
                        continue
                    bn, cn = (b, 0), (c, 0)
                    # R1: a *-> b - c, a,c non-adjacent => b -> c
                    fire = any(not adj(a, cn) for a in dir_into(bn))
                    # R2: b -> d -> c with b - c => b -> c
                    if not fire:
                        fire = any(out[b, d, 0] == "-->" and
                                   out[d, c, 0] == "-->"
                                   for d in range(N) if d not in (b, c))
                    # R3: b - d1, b - d2, d1 -> c, d2 -> c, d1,d2 non-adjacent,
                    #     b - c => b -> c
                    if not fire:
                        ds = [d for d in range(N) if d not in (b, c)
                              and out[b, d, 0] == "o-o"
                              and out[d, c, 0] == "-->"]
                        fire = any(not adj((d1, 0), (d2, 0))
                                   for x1, d1 in enumerate(ds)
                                   for d2 in ds[x1 + 1:])
                    # R4: b - d, d -> e, e -> c, b adjacent e, d and c
                    #     NON-adjacent, b - c => b -> c
                    if not fire:
                        for d in range(N):
                            if d in (b, c) or out[b, d, 0] != "o-o":
                                continue
                            if adj((d, 0), (c, 0)):
                                continue
                            for e in range(N):
                                if e in (b, c, d):
                                    continue
                                if out[d, e, 0] == "-->" and \
                                        out[e, c, 0] == "-->" and \
                                        adj((b, 0), (e, 0)):
                                    fire = True
                                    break
                            if fire:
                                break
                    if fire:
                        out[b, c, 0] = "-->"
                        out[c, b, 0] = "<--"
                        changed = True
        return out

    def convert_to_string_graph(self, graph_bool):
        """Converts the 0,1-based graph returned by PCMCI to a string array
        with links '-->'.

        Parameters
        ----------
        graph_bool : array
            0,1-based graph array output by PCMCI.

        Returns
        -------
        graph : array
            graph as string array with links '-->'.
        """

        graph = np.zeros(graph_bool.shape, dtype='<U3')
        graph[:] = ""
        # Lagged links
        graph[:,:,1:][graph_bool[:,:,1:]==1] = "-->"
        # Unoriented contemporaneous links
        graph[:,:,0][np.logical_and(graph_bool[:,:,0]==1, 
                                    graph_bool[:,:,0].T==1)] = "o-o"
        # Conflicting contemporaneous links
        graph[:,:,0][np.logical_and(graph_bool[:,:,0]==2, 
                                    graph_bool[:,:,0].T==2)] = "x-x"
        # Directed contemporaneous links
        for (i,j) in zip(*np.where(
            np.logical_and(graph_bool[:,:,0]==1, graph_bool[:,:,0].T==0))):
            graph[i,j,0] = "-->"
            graph[j,i,0] = "<--"

        return graph

    def symmetrize_p_and_val_matrix(self, p_matrix, val_matrix, link_assumptions, conf_matrix=None):
        """Symmetrizes the p_matrix, val_matrix, and conf_matrix based on link_assumptions
           and the larger p-value.

        Parameters
        ----------
        val_matrix : array of shape [N, N, tau_max+1]
            Estimated matrix of test statistic values.
        p_matrix : array of shape [N, N, tau_max+1]
            Estimated matrix of p-values. Set to 1 if val_only=True.
        conf_matrix : array of shape [N, N, tau_max+1,2]
            Estimated matrix of confidence intervals of test statistic values.
            Only computed if set in cond_ind_test, where also the percentiles
            are set.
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
        val_matrix : array of shape [N, N, tau_max+1]
            Estimated matrix of test statistic values.
        p_matrix : array of shape [N, N, tau_max+1]
            Estimated matrix of p-values. Set to 1 if val_only=True.
        conf_matrix : array of shape [N, N, tau_max+1,2]
            Estimated matrix of confidence intervals of test statistic values.
            Only computed if set in cond_ind_test, where also the percentiles
            are set.
        """

        # Symmetrize p_matrix and val_matrix and conf_matrix
        for i in range(self.N):
            for j in range(self.N):
                # If both the links are present in link_assumptions, symmetrize using maximum p-value
                # if ((i, 0) in link_assumptions[j] and (j, 0) in link_assumptions[i]):
                if (i, 0) in link_assumptions[j]:
                    if link_assumptions[j][(i, 0)] in ["o-o", 'o?o']:
                        if (p_matrix[i, j, 0]
                                >= p_matrix[j, i, 0]):
                            p_matrix[j, i, 0] = p_matrix[i, j, 0]
                            val_matrix[j, i, 0] = val_matrix[i, j, 0]
                            if conf_matrix is not None:
                                conf_matrix[j, i, 0] = conf_matrix[i, j, 0]

                    # If only one of the links is present in link_assumptions, symmetrize using the p-value of the link present
                    # elif ((i, 0) in link_assumptions[j] and (j, 0) not in link_assumptions[i]):
                    elif link_assumptions[j][(i, 0)] in ["-->", '-?>']:
                        p_matrix[j, i, 0] = p_matrix[i, j, 0]
                        val_matrix[j, i, 0] = val_matrix[i, j, 0]
                        if conf_matrix is not None:
                            conf_matrix[j, i, 0] = conf_matrix[i, j, 0]
                    else:
                        # Links not present in link_assumptions
                        pass

        # Return the values as a dictionary and store in class
        results = {'val_matrix': val_matrix,
                   'p_matrix': p_matrix,
                   'conf_matrix': conf_matrix}
        return results

    def _check_method_available(self, method):
        """Raises a ValueError if this class does not implement ``method``.

        Since 6.0 every discovery method lives in its own class (``PCMCI``,
        ``PCMCIplus``, ``PCalg``, ``FullCI``, ``BivCI``, ``LPCMCI``,
        ``JPCMCIplus``, ``SVARFCI``, ``SVARRFCI``, ``TSBOSS``,
        ``PCMCIOmega``); the generic
        wrappers below (sliding windows, bootstrap, alpha optimization) can
        only run methods of the class they are called on.
        """
        if not callable(getattr(self, method, None)):
            raise ValueError(
                "%s has no method '%s'. The discovery methods are "
                "implemented in separate classes: run_pcmci/run_pc1_phase/"
                "run_mci in PCMCI, run_pcmciplus in PCMCIplus, run_pcalg in "
                "PCalg, run_fullci in FullCI, run_bivci in BivCI, run_lpcmci "
                "in LPCMCI, run_jpcmciplus in JPCMCIplus, run_svarfci in "
                "SVARFCI, run_svarrfci in SVARRFCI, run_tsboss in TSBOSS, "
                "run_pcmciomega in PCMCIOmega."
                % (type(self).__name__, method))

    @discovery_run(kind='meta')
    @reports_untestable(overwrite=False)
    def run_sliding_window_of(self, method, method_args, 
                        window_step,
                        window_length,
                        conf_lev = 0.9,
                        ):
        """Runs chosen method on sliding windows taken from DataFrame.

        The function returns summary_results and window_results (containing the
        individual window results). summary_results contains val_matrix_mean
        and val_matrix_interval, the latter containing the confidence bounds for
        conf_lev. If the method also returns a graph, then 'most_frequent_links'
        containing the most frequent link outcome (specific link type) in each
        entry of graph, as well as 'link_frequency',
        containing the occurrence frequency of the most frequent link outcome,
        are returned.

        Parameters
        ----------
        method : str
            Name of a discovery method of this class, e.g. 'run_pcmci' for
            PCMCI or 'run_pcmciplus' for PCMCIplus.
        method_args : dict
            Arguments passed to method.
        window_step : int
            Time step of windows.
        window_length : int
            Length of sliding window.
        conf_lev : float, optional (default: 0.9)
            Two-sided confidence interval for summary results.

        Returns
        -------
        Dictionary of summary results and results for every sliding window.
        """

        # (run_pc1_phase returns parents instead of a graph and cannot be
        # summarized)
        valid_methods = ['run_mci',
                          'get_lagged_dependencies',
                          'run_fullci',
                          'run_bivci',
                          'run_pcmci',
                          'run_pcalg',
                          'run_lpcmci',
                          'run_jpcmciplus',
                          # 'run_pcalg_non_timeseries_data',
                          'run_pcmciplus',
                          'run_svarfci',
                          'run_svarrfci',
                          'run_tsboss',
                          'run_pcmciomega',]

        if method not in valid_methods:
            raise ValueError("method must be one of %s" % str(valid_methods))
        self._check_method_available(method)

        if self.dataframe.reference_points_is_none is False:
            raise ValueError("Reference points are not accepted in "
                             "sliding window analysis; align the data beforehand and use masking"
                             " and/or missing values.")

        T = self.dataframe.largest_time_step

        if getattr(self.cond_ind_test, 'recycle_residuals', False):
            # recycle_residuals clashes with sliding windows...
            raise ValueError("cond_ind_test.recycle_residuals must be False.")

        if self.verbosity > 0:
            print("\n##\n## Running sliding window analysis of %s " % method +
                  "\n##\n" +
                  "\nwindow_step = %s \n" % window_step +
                  "\nwindow_length = %s \n" % window_length
                  )

        original_reference_points = deepcopy(self.dataframe.reference_points)

        # (including the last window that fits into the time series)
        window_start_points = np.arange(0, T - window_length + 1, window_step)
        n_windows = len(window_start_points)

        if len(window_start_points) == 0:
            raise ValueError("Empty list of windows, check window_length and window_step!")

        window_results = {}
        try:
            for iw, w in enumerate(window_start_points):
                if self.verbosity > 0:
                    print("\n# Window start %s (%d/%d) \n" %(w, iw+1, len(window_start_points)))
                # Construct reference_points from window
                time_window = np.arange(w, w + window_length, 1)
                # Remove points beyond T
                time_window = time_window[time_window < T]

                self.dataframe.reference_points = time_window
                window_res = deepcopy(getattr(self, method)(**method_args))

                # Aggregate val_matrix and other arrays to new arrays with
                # windows as first dimension. Lists and other objects
                # are stored in dictionary
                for key in window_res:
                    res_item = window_res[key]
                    if iw == 0:
                        if type(res_item) is np.ndarray:
                            window_results[key] = np.empty((n_windows,)
                                                         + res_item.shape,
                                                         dtype=res_item.dtype)
                        else:
                            window_results[key] = {}

                    window_results[key][iw] = res_item
        finally:
            # Reset to the original reference points for further analyses,
            # also if the method raised
            self.dataframe.reference_points = original_reference_points

        # Generate summary results
        summary_results = self.return_summary_results(results=window_results, 
                                                      conf_lev=conf_lev)

        return {'summary_results': summary_results, 
                'window_results': window_results}

    #: Discovery methods that also apply to data without time order, see
    #: :meth:`run_non_timeseries_version_of`.
    NON_TIMESERIES_METHODS = ('run_pcalg', 'run_pcmciplus', 'run_lpcmci',
                              'run_svarfci', 'run_svarrfci', 'run_tsboss',
                              'run_jpcmciplus', 'run_pac_pcmciplus',
                              'run_sac_pcmciplus')

    @discovery_run()
    @reports_untestable(overwrite=False)
    def run_non_timeseries_version_of(self, method, method_args=None):
        """Runs a discovery method on data without time order.

        The samples are treated as independent and identically distributed:
        the method runs with ``tau_min = tau_max = 0``, so only
        contemporaneous links are estimated. This gives the PC algorithm
        for 'run_pcalg' and 'run_pcmciplus', FCI for 'run_svarfci', RFCI for
        'run_svarrfci', an FCI-type algorithm for 'run_lpcmci', BOSS for
        'run_tsboss', Joint Causal Inference with the PC algorithm for
        'run_jpcmciplus' (several datasets with context nodes), and the
        adaptive PC algorithm for an endogenous context of Günther et al.
        (NeurIPS 2024) for 'run_pac_pcmciplus' and 'run_sac_pcmciplus' (the
        two coincide without lags).

        Methods that need lags are not available: 'run_pcmci' (at lag 0 it
        only tests unconditional dependencies), 'run_pcmciomega',
        'run_rpcmci', 'run_fullci' and 'run_bivci'.

        As for time series, a link X --> Y means that X causes Y; links of
        unknown orientation are 'o-o' (PC, BOSS) or carry circle marks
        (FCI-type methods).

        Parameters
        ----------
        method : str
            Name of a discovery method of this class, one of
            NON_TIMESERIES_METHODS, e.g. 'run_pcalg' for PCalg.
        method_args : dict, optional
            Arguments passed to the method, without 'tau_min' and 'tau_max'
            (or with both 0). Link assumptions may only contain lag 0.

        Returns
        -------
        results : dict
            The results of the method. The arrays keep a lag axis of length
            1 (shape (N, N, 1)), so that the plotting functions apply. The
            separating sets map pairs (i, j) to lists of variable indices,
            and the ambiguous triples are (i, k, j), without lags.
        """
        if method not in self.NON_TIMESERIES_METHODS:
            raise ValueError("method must be one of %s for data without time "
                             "order, got %r." % (
                                 str(list(self.NON_TIMESERIES_METHODS)),
                                 method))
        self._check_method_available(method)
        method_args = dict(method_args or {})
        for key in ('tau_min', 'tau_max'):
            if method_args.get(key, 0) != 0:
                raise ValueError("%s must be 0 (or not given) for data "
                                 "without time order." % key)
        method_args['tau_max'] = 0
        if 'tau_min' in inspect.signature(getattr(self, method)).parameters:
            method_args['tau_min'] = 0
        if method == 'run_pcalg':
            method_args.setdefault('mode', 'standard')
        results = getattr(self, method)(**method_args)

        # Remove the lags from separating sets and ambiguous triples (also
        # in the results per context of PAC-/SAC-PCMCI+).
        parts = [results] + list((results.get('context_results') or {})
                                 .values())
        for part in parts:
            if 'sepsets' in part:
                part['sepsets'] = {
                    (pair[0][0], pair[1]): [cond[0] for cond in conds]
                    for pair, conds in part['sepsets'].items()}
            if 'ambiguous_triples' in part:
                part['ambiguous_triples'] = [
                    (triple[0][0], triple[1], triple[2])
                    for triple in part['ambiguous_triples']]
        return results

    @discovery_run(kind='meta')
    def run_bootstrap_of(self, method, method_args,
                        boot_samples=100,
                        boot_blocklength=1,
                        conf_lev=0.9, aggregation="majority", seed=None):
        """Runs chosen method on bootstrap samples drawn from DataFrame.

        This is the bootstrap aggregation (bagging) of Debeire et al. (2024),
        e.g. Bagged-PCMCI+ for method='run_pcmciplus', with link confidences
        given by the bootstrap link frequencies.

        Bootstraps for tau=0 are drawn from [2xtau_max, ..., T] and all lagged
        variables constructed in DataFrame.construct_array are consistently
        shifted with respect to this bootstrap sample to ensure that lagged
        relations in the bootstrap sample are preserved.

        The function returns summary_results and boot_results (containing the
        individual bootstrap results). summary_results contains
        val_matrix_mean and val_matrix_interval, the latter containing the
        confidence bounds for conf_lev. If the method also returns a graph,
        then 'most_frequent_links' containing the most frequent link outcome
        (specific link type) in each entry of graph, as well
        as 'link_frequency', containing the occurrence frequency of the most
        frequent link outcome, are returned. Two aggregation methods are
        available for 'most_frequent_links'. By default, "majority"
        provides the most frequent link outcome. Alternatively 
        "no_edge_majority" provides an alternative aggregation strategy.
        As explained in Debeire et al. (2024), in the first step of this 
        alternative approach, the orientation of edges is ignored, and the 
        focus is only on determining the adjacency of each pair of vertices. 
        This is done through majority voting between no edge and all other 
        edge types. In the second step, the adjacencies identified in the
        first step are oriented based on majority voting. This alternative 
        approach ensures that no edge can only be voted on if it appears 
        in more than half of the bootstrap ensemble of graphs.

        Assumes that method uses cond_ind_test.run_test() function with cut_off
        = '2xtau_max'.

        Utilizes parallelization via joblib.

        Parameters
        ----------
        method : str
            Name of a discovery method of this class, e.g. 'run_pcmci' for
            PCMCI or 'run_pcmciplus' for PCMCIplus. For data without time
            order: 'run_non_timeseries_version_of' with method_args
            dict(method='run_pcalg', method_args=dict(pc_alpha=...)).
        method_args : dict
            Arguments passed to method.
        boot_samples : int
            Number of bootstrap samples to draw.
        boot_blocklength : int, optional (default: 1)
            Block length for block-bootstrap.
        conf_lev : float, optional (default: 0.9)
            Two-sided confidence interval for summary results.
        seed : int, optional(default = None)
            Seed for RandomState (default_rng)
        aggregation : str, optional (default: "majority")
            Chosen aggregation strategy: "majority" or "no_edge_majority".

        Returns
        -------
        Dictionary of summary results and results for every bootstrap sample.

        References
        ----------
        K. Debeire, A. Gerhardus, J. Runge, V. Eyring: Bootstrap aggregation
        and confidence measures to improve time series causal discovery.
        Proceedings of the Third Conference on Causal Learning and Reasoning
        (CLeaR 2024), PMLR 236:979-1007, 2024.
        https://proceedings.mlr.press/v236/debeire24a.html
        """

        # (run_pc1_phase returns parents instead of a graph and cannot be
        # summarized)
        valid_methods = ['run_mci',
                          'get_lagged_dependencies',
                          'run_fullci',
                          'run_bivci',
                          'run_pcmci',
                          'run_pcalg',
                          'run_pcalg_non_timeseries_data',
                          'run_non_timeseries_version_of',
                          'run_pcmciplus',
                          'run_lpcmci',
                          'run_jpcmciplus',
                          'run_svarfci',
                          'run_svarrfci',
                          'run_tsboss',
                          'run_pcmciomega',
                          ]
        if method not in valid_methods:
            raise ValueError("method must be one of %s" % str(valid_methods))
        self._check_method_available(method)

        seed_sequence = np.random.SeedSequence(seed)
        #global_random_state = np.random.default_rng(seed)

        # Extract tau_max to construct bootstrap draws
        if ('tau_max' not in method_args
                and method not in ('run_pcalg_non_timeseries_data',
                                   'run_non_timeseries_version_of')):
            raise ValueError("tau_max must be explicitly set in method_args.")

        if getattr(self.cond_ind_test, 'recycle_residuals', False):
            # recycle_residuals clashes with bootstrap draws...
            raise ValueError("cond_ind_test.recycle_residuals must be False.")

        if self.verbosity > 0:
            print("\n##\n## Running Bootstrap of %s " % method +
                  "\n##\n" +
                  "\nboot_samples = %s \n" % boot_samples +
                  "\nboot_blocklength = %s \n" % boot_blocklength
                  )

        # Set bootstrap attribute to be passed to dataframe
        self.dataframe.bootstrap = {}
        self.dataframe.bootstrap['boot_blocklength'] = boot_blocklength

        boot_results = {}
        #for b in range(boot_samples):
            # Generate random state for this boot and set it in dataframe
            # which will generate a draw with replacement
            #boot_seed = global_random_state.integers(0, boot_samples, 1)
            #boot_random_state = np.random.default_rng(boot_seed)
            #self.dataframe.bootstrap['random_state'] = boot_random_state

        child_seeds = seed_sequence.spawn(boot_samples)

        try:
            aggregated_results = Parallel(n_jobs=-1)(
                delayed(self.parallelized_bootstraps)(method, method_args, boot_seed=child_seeds[b]) for
                b in range(boot_samples))
        finally:
            # Reset bootstrap to None for further analyses, also if the
            # method raised
            self.dataframe.bootstrap = None

        for b in range(boot_samples):
            # Aggregate val_matrix and other arrays to new arrays with
            # boot_samples as first dimension. Lists and other objects
            # are stored in dictionary
            boot_res = aggregated_results[b]
            for key in boot_res:
                res_item = boot_res[key]
                if type(res_item) is np.ndarray:
                    if b == 0:
                        boot_results[key] = np.empty((boot_samples,) 
                                                     + res_item.shape,
                                                     dtype=res_item.dtype) 
                    boot_results[key][b] = res_item
                else:
                    if b == 0:
                        boot_results[key] = {}
                    boot_results[key][b] = res_item

        n_untestable = sum(1 for links in
                           boot_results.get('untestable_links', {}).values()
                           if links)
        if n_untestable > 0:
            _warn('TG109', n_untestable=n_untestable, boot_samples=boot_samples)

        # Generate summary results
        summary_results = self.return_summary_results(results=boot_results, 
                                                      conf_lev=conf_lev,
                                                      aggregation=aggregation)

        return {'summary_results': summary_results, 
                'boot_results': boot_results}

    def parallelized_bootstraps(self, method, method_args, boot_seed):
        # Pass seed sequence for this boot and set it in dataframe
        # which will generate a draw with replacement
        boot_random_state = np.random.default_rng(boot_seed)
        self.dataframe.bootstrap['random_state'] = boot_random_state
        # Tests with too few samples are reported once by run_bootstrap_of.
        # The bootstrap samples are nested runs: plain results dictionaries,
        # no checks.
        with warnings.catch_warnings(), nested_run():
            warnings.simplefilter('ignore', TooFewSamplesWarning)
            boot_res = getattr(self, method)(**method_args)
        return boot_res

    @discovery_run()
    @reports_untestable(overwrite=False)
    def run_optimize_alpha_of(self,
                      method,
                      pc_alpha,
                      tau_max,
                      precomputed_results=None,
                      return_score=False,
                      criterion='bic',
                      **kwargs
                      ):
        """Optimizes pc_alpha for a given PCMCI method.

        If a list or None is passed for ``pc_alpha``, the significance level is
        optimized for every graph across the given ``pc_alpha`` values using the
        score computed in ``cond_ind_test.get_model_selection_criterion()``.
        For each value, one DAG of the resulting graph is scored by the average
        over all variables of the criterion of their parents; the value with
        the lowest score is chosen. BIC is the default criterion: in
        simulations with linear Gaussian processes it chose pc_alpha values
        closest to the best ones, while AIC favours too many links and
        drifts to the largest value offered.

        This is the method-agnostic pc_alpha optimization (formerly the
        PCMCIplus-specific ``_optimize_pcmciplus_alpha``). The cut_off used
        when scoring is the same for all values of pc_alpha: '2xtau_max' for
        PCMCI+ and J-PCMCI+, as in their conditional independence tests, and
        'tau_max' for the PC algorithm.

        Parameters
        ----------
        method : str
            Name of the discovery method to optimize, one of
            {'run_pcmciplus', 'run_jpcmciplus', 'run_pcalg'}. The method is
            called as ``getattr(self, method)(pc_alpha=..., tau_max=...,
            **kwargs)``.
        pc_alpha : list of floats or None
            If None, the default list [0.001, 0.005, 0.01, 0.025, 0.05] is
            used. If a list/array is passed, the optimal value across it is
            selected. A single float raises a ValueError.
        tau_max : int
            Maximum time lag, passed through to the method and used for scoring.
        precomputed_results : dict, optional (default: None)
            Optional mapping {pc_alpha_value: results_dict} of already computed
            results to avoid recomputation.
        return_score : bool, optional (default: False)
            If True, the minimal score is added to the returned results under
            the key 'score'.
        criterion : {'bic', 'aic', 'corrected_aic'}, optional (default: 'bic')
            Information criterion passed to
            ``cond_ind_test.get_model_selection_criterion``. Tests whose score
            is not an information criterion (CMIknn, CMIknnMixed: cross-
            validation; GPDC: marginal likelihood) ignore it.
        **kwargs
            Further keyword arguments passed through to ``method``.

        Returns
        -------
        Results dict of ``method`` for the optimal pc_alpha, augmented with
        the key 'optimal_alpha' (and 'score' if return_score is True).
        """
        if precomputed_results is None:
            precomputed_results = {}

        valid_methods = ['run_pcmciplus',
                         'run_jpcmciplus',
                         'run_pcalg',
                         ]
        if method not in valid_methods:
            raise ValueError("method must be one of %s" % str(valid_methods))
        self._check_method_available(method)

        # A single number means no optimization
        if np.isscalar(pc_alpha):
            raise ValueError("run_optimize_alpha_of should only be called for "
                             "pc_alpha given as None or a list/array of floats.")

        if pc_alpha is None:
            pc_alpha_list = list(DEFAULT_PC_ALPHA_GRID)
        else:
            pc_alpha_list = list(pc_alpha)

        if self.verbosity > 0:
            print("\n##\n## Optimizing pc_alpha over " +
                  "pc_alpha_list = %s" % str(pc_alpha_list) +
                  "\n##")

        # Select the conditioning cut_off matching the method's array
        # construction, so model-selection scores are comparable.
        if method in ('run_pcmciplus', 'run_jpcmciplus'):
            cut_off = '2xtau_max'
        elif method == 'run_pcalg':
            cut_off = 'tau_max'

        results = {}
        score = np.zeros(len(pc_alpha_list))
        for iscore, pc_alpha_here in enumerate(pc_alpha_list):
            if self.verbosity > 0:
                print("\n## pc_alpha = %s (%d/%d):" % (pc_alpha_here,
                                                       iscore + 1,
                                                       score.shape[0]))
            if pc_alpha_here in precomputed_results:
                results[pc_alpha_here] = precomputed_results[pc_alpha_here]
            else:
                results[pc_alpha_here] = getattr(self, method)(
                                            pc_alpha=pc_alpha_here,
                                            tau_max=tau_max,
                                            **kwargs)

            # Get one member of the Markov equivalence class of the result,
            # which is a CPDAG. First create an order based on a feature of the
            # variables to avoid order-dependence of the DAG, i.e., it should
            # not matter in which order the variables appear in the dataframe.
            # Here we use the sum of absolute val_matrix values incident at j.
            val_matrix = results[pc_alpha_here]['val_matrix']
            variable_order = np.argsort(
                                np.abs(val_matrix).sum(axis=(0, 2)))[::-1]

            dag = self._get_dag_from_cpdag(
                            cpdag_graph=results[pc_alpha_here]['graph'],
                            variable_order=variable_order)

            # Compute the average score when the model selection is applied
            # to all scored variables (all N variables except, for J-PCMCI+,
            # the dummy nodes).
            scored_nodes = self._model_selection_nodes()
            for j in scored_nodes:
                parents = []
                for i, tau in zip(*np.where(dag[:, j, :] == "-->")):
                    parents.append((int(i), -int(tau)))
                score_j = _call_model_selection_criterion(
                        self.cond_ind_test, j, parents, tau_max,
                        criterion=criterion, cut_off=cut_off)
                score[iscore] += score_j
            score[iscore] /= float(len(scored_nodes))

        if not np.all(np.isfinite(score)):
            warnings.warn("run_optimize_alpha_of: the model selection score "
                          "is not finite for some pc_alpha values (%s), e.g. "
                          "because a variable is constant, so the selected "
                          "pc_alpha is not meaningful." % str(
                              [a for a, s in zip(pc_alpha_list, score)
                               if not np.isfinite(s)]))

        # Record the optimal alpha value
        optimal_alpha = pc_alpha_list[score.argmin()]

        if self.verbosity > 0:
            print("\n##" +
                  "\n\n## Scores for individual pc_alpha values:\n")
            for iscore, pc_alpha_here in enumerate(pc_alpha_list):
                print("   pc_alpha = %7s yields score = %.5f" % (pc_alpha_here,
                                                                 score[iscore]))
            print("\n##\n## Results for optimal " +
                  "pc_alpha = %s\n##" % optimal_alpha)
            self.print_results(results[optimal_alpha], alpha_level=optimal_alpha)

        optimal_results = results[optimal_alpha]
        optimal_results['optimal_alpha'] = optimal_alpha
        if return_score:
            optimal_results['score'] = score.min()
        return optimal_results

    def _model_selection_nodes(self):
        """Variables whose model selection score enters the pc_alpha score
        of run_optimize_alpha_of. Overridden by JPCMCIplus to exclude the
        dummy nodes."""
        return list(range(self.N))

    @staticmethod
    def return_summary_results(results, conf_lev=0.9, aggregation="majority"):
        """Return summary results for causal graphs.

        The function returns summary_results of an array of PCMCI(+) results.
        Summary_results contains val_matrix_mean and val_matrix_interval, the latter 
        containing the confidence bounds for conf_lev. If the method also returns a graph,
        then 'most_frequent_links' containing the most frequent link outcome
        (specific link type) in each entry of graph, as well
        as 'link_frequency', containing the occurrence frequency of the most 
        frequent link outcome, are returned. Two aggregation methods are
        available for 'most_frequent_links'. By default, "majority"
        provides the most frequent link outcome. Alternatively 
        "no_edge_majority" provides an alternative aggregation strategy.
        As explained in Debeire et al. (2024), in the first step of this 
        alternative approach, the orientation of edges is ignored, and the 
        focus is only on determining the adjacency of each pair of vertices. 
        This is done through majority voting between no edge and all other 
        edge types. In the second step, the adjacencies identified in the
        first step are oriented based on majority voting. This alternative 
        approach ensures that no edge can only be voted on if it appears 
        in more than half of the bootstrap ensemble of graphs.

        Parameters
        ----------
        results : dict
            Results dictionary where the numpy arrays graph and val_matrix are
            of shape (n_results, N, N, tau_max + 1).
        conf_lev : float, optional (default: 0.9)
            Two-sided confidence interval for summary results.
        aggregation : str, optional (default: "majority")
            Chosen aggregation strategy: "majority" or "no_edge_majority".
        Returns
        -------
        Dictionary of summary results.

        References
        ----------
        K. Debeire, A. Gerhardus, J. Runge, V. Eyring: Bootstrap aggregation
        and confidence measures to improve time series causal discovery.
        Proceedings of the Third Conference on Causal Learning and Reasoning
        (CLeaR 2024), PMLR 236:979-1007, 2024.
        https://proceedings.mlr.press/v236/debeire24a.html
        """

        valid_aggregations = {"majority", "no_edge_majority"}
        if aggregation not in valid_aggregations:
            raise ValueError(f"Invalid aggregation mode: {aggregation}. Expected one of {valid_aggregations}")

        # Generate summary results
        summary_results = {}

        if 'graph' in results:
            n_results, N, N, tau_max_plusone = results['graph'].shape
            tau_max = tau_max_plusone - 1
            # print(repr(results['graph']))
            summary_results['most_frequent_links'] = np.zeros((N, N, tau_max_plusone),
                                dtype=results['graph'][0].dtype)
            summary_results['link_frequency'] = np.zeros((N, N, tau_max_plusone),
                                dtype='float')
            
            #preferred order in case of ties in the spirit of 
            #keeping the least assertive and most cautious claims in the presence of ties.
            #In case of ties between other link types, a conflicting link "x-x" is assigned
            preferred_order = [
            "",       # No link (most conservative)
            #"o?o",    # No claim made (lag 0 only)
            #"<?>",    # Neither is ancestor
            "x-x",    # Conflict (used to break <--> vs --> vs <-- ties)
            "o-o",    # Undirected link (lag 0 only)
            # "<-o",    # X^i not ancestor, but linked (lag 0 only)
            # "o->",    # X^j not ancestor, but linked
            # rest is solved by conflict
            # "<->",
            # "-->",
            # "<--",
            ]

            for (i, j) in itertools.product(range(N), range(N)):
                for abstau in range(0, tau_max + 1):
                    links, counts = np.unique(results['graph'][:,i,j,abstau], 
                                        return_counts=True)
                    list_of_most_freq = links[counts == counts.max()]
                    if aggregation=="majority":
                        if len(list_of_most_freq) == 1:
                            choice = list_of_most_freq[0]
                        else:
                            ordered_list = [link for link in preferred_order
                                            if link in list_of_most_freq]
                            if len(ordered_list) == 0:
                                choice = "x-x"
                            else:
                                choice = ordered_list[0]
                        summary_results['most_frequent_links'][i,j, abstau] = choice
                        summary_results['link_frequency'][i,j, abstau] = \
                                    counts[counts == counts.max()].sum()/float(n_results)

                    elif aggregation=="no_edge_majority":
                        if counts[links == ""].size == 0: #handle the case where there is no "" in links
                            freq_of_no_edge=0
                        else:
                            # make scalar count (counts[...] returns a 1-element array)
                            freq_of_no_edge = int(counts[links == ""].sum())
                            
                        freq_of_adjacency = n_results - freq_of_no_edge
                        if freq_of_adjacency > freq_of_no_edge:
                            adja_links = np.delete(links,np.where(links == ""))
                            adja_counts = np.delete(counts,np.where(links == ""))
                            list_of_most_freq_adja = adja_links[adja_counts == adja_counts.max()]
                            if len(list_of_most_freq_adja) == 1:
                                choice = list_of_most_freq_adja[0]
                            else:
                                ordered_list = [link for link in preferred_order
                                                if link in list_of_most_freq_adja]
                                if len(ordered_list) == 0:
                                    choice = "x-x"
                                else:
                                    choice = ordered_list[0]
                            summary_results['most_frequent_links'][i,j, abstau] = choice
                            summary_results['link_frequency'][i,j, abstau] = \
                                    adja_counts[adja_counts == adja_counts.max()].sum()/float(n_results)
                        else: 
                            choice= ""
                            summary_results['most_frequent_links'][i,j, abstau] = choice
                            summary_results['link_frequency'][i,j, abstau] = \
                                    freq_of_no_edge/float(n_results)
        # Confidence intervals for val_matrix; interval is two-sided
        c_int = (1. - (1. - conf_lev)/2.)
        summary_results['val_matrix_mean'] = np.mean(
                                    results['val_matrix'], axis=0)

        summary_results['val_matrix_interval'] = np.stack(np.percentile(
                                    results['val_matrix'], axis=0,
                                    q = [100*(1. - c_int), 100*c_int]), axis=3)
        return summary_results

    @staticmethod
    def graph_to_dict(graph):
        """Helper function to convert graph to dictionary of links.

        Parameters
        ---------
        graph : array of shape (N, N, tau_max+1)
            Matrix format of graph in string format.

        Returns
        -------
        links : dict
            Dictionary of form {0:{(0, -1): o-o, ...}, 1:{...}, ...}.
        """
        N = graph.shape[0]

        links = dict([(j, {}) for j in range(N)])

        for (i, j, tau) in zip(*np.where(graph!='')):
            links[int(j)][(int(i), -int(tau))] = str(graph[i,j,tau])

        return links

    # @staticmethod
    def _dict_to_graph(self, links, tau_max=None):
        """Helper function to convert dictionary of links to graph.

        Parameters
        ----------
        links : dict
            Dictionary of form {0:{(0, -1): 'o-o', ...}, 1:{...}, ...}.
        tau_max : int, optional (default: None)
            Maximum time lag of the graph. If None, the maximum lag in links
            is used.

        Returns
        -------
        graph : array of shape (N, N, tau_max+1)
            Matrix format of graph in string format.
        """

        N = len(links)

        # Get maximum time lag
        max_lag = 0
        for j in range(N):
            for link in links[j]:
                var, lag = link
                if isinstance(links[j], dict):
                    link_type = links[j][link]
                    if link_type != "":
                        max_lag = max(max_lag, abs(lag))
                else:
                    max_lag = max(max_lag, abs(lag))

        if tau_max is None:
            tau_max = max_lag
        else:
            if tau_max < max_lag:
                raise ValueError("maxlag(links) > tau_max")

        graph = np.zeros((N, N, tau_max + 1), dtype='<U3')
        graph[:] = ""
        for j in range(N):
            for link in links[j]:
                i, tau = link
                if isinstance(links[j], dict):
                    link_type = links[j][link]
                    graph[i, j, abs(tau)] = link_type
                else:
                    graph[i, j, abs(tau)] = '-->'

        return graph

    @staticmethod
    def get_graph_from_dict(links, tau_max=None):
        """Helper function to convert dictionary of links to graph array format.

        Parameters
        ---------
        links : dict
            Dictionary of form {0:[((0, -1), coeff, func), ...], 1:[...], ...}.
            Also format {0:[(0, -1), ...], 1:[...], ...} is allowed.
        tau_max : int or None
            Maximum lag. If None, the maximum lag in links is used.

        Returns
        -------
        graph : array of shape (N, N, tau_max+1)
            Matrix format of graph with '-->' for true links (and '<--' in
            the mirrored lag-zero entry) and '' else.
        """
        return links_to_graph(links, tau_max=tau_max)

    @staticmethod
    def build_link_assumptions(link_assumptions_absent_link_means_no_knowledge,
                               n_component_time_series,
                               tau_max,
                               tau_min=0):
        
        """Link assumptions where an absent link means no knowledge.

        Parameters
        ----------
        link_assumptions_absent_link_means_no_knowledge : dict
            Dictionary of form {j:{(i, -tau): link_type, ...}, ...} with the
            known link types. Links that do not appear may exist. '' removes
            the link from (i, -tau) to j. For tau = 0 this only says that i is
            not a parent of j (the entry becomes '<?-', and the link from j to
            i remains possible), unless [i][(j, 0)] is also ''. A
            contemporaneous entry also sets the entry [i][(j, 0)] of the
            other direction, unless that entry is given.
        n_component_time_series : int
            Number of variables.
        tau_max, tau_min : int
            Lags.

        Returns
        -------
        link_assumptions : dict
            All links between tau_min and tau_max: the given ones, and 'o?o'
            (contemporaneous) or 'o?>' (lagged, the same as '-?>') for the
            others.
        """
        out = {j: {(i, -tau_i): ("o?>" if tau_i > 0 else "o?o")
             for i in range(n_component_time_series) for tau_i in range(tau_min, tau_max+1)
             if (tau_i > 0 or i != j)} for j in range(n_component_time_series)}
        
        given = link_assumptions_absent_link_means_no_knowledge
        for j, links_j in given.items():
            for (i, lag_i), link_ij in links_j.items():
                if lag_i != 0 or i == j:
                    if link_ij == "":
                        out[j].pop((i, lag_i), None)
                    else:
                        out[j][(i, lag_i)] = link_ij
                    continue
                # A contemporaneous link is stored in both directions,
                # out[j][(i, 0)] and out[i][(j, 0)]
                link_ji = given.get(i, {}).get((j, 0))
                if link_ij == "":
                    if link_ji == "":
                        # No link in either direction
                        out[j].pop((i, 0), None)
                        out[i].pop((j, 0), None)
                    elif link_ji is None:
                        # i is not a parent of j, j may be a parent of i
                        out[j][(i, 0)] = "<?-"
                        out[i][(j, 0)] = "-?>"
                    # else the given entry out[i][(j, 0)] decides
                else:
                    out[j][(i, 0)] = link_ij
                    if link_ji is None or link_ji == "":
                        out[i][(j, 0)] = reverse_link(link_ij)
        return out
