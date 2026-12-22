"""Tigramite causal inference for time series."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

import numpy as np
from tigramite._link_utils import reverse_link, links_to_graph
from tigramite.time_series_graph_projection import (
    _ts_dag_from_graph_array, _ts_mixed_from_graph_array,
    check_stationary_mag, project_to_tsg_admg_array,
    tsg_mag_from_tsg_admg_array)
import itertools
from copy import deepcopy
from collections import defaultdict

class Graphs():
    r"""Graph class.

    Methods for dealing with causal graphs. Various graph types are 
    supported, also including hidden variables.
    

    Parameters
    ----------
    graph : array of either shape [N, N], [N, N, tau_max+1], or [N, N, tau_max+1, tau_max+1]
        Different graph types are supported, see tutorial.
    graph_type : str
        Type of graph.
    tau_max : int, optional (default: 0)
        Maximum time lag of graph.
    hidden_variables : list of tuples
        Hidden variables in format [(i, -tau), ...]. The internal graph is 
        constructed by a latent projection.
    verbosity : int, optional (default: 0)
        Level of verbosity.
    """

    def __init__(self,
                 graph,
                 graph_type,
                 tau_max=0,
                 hidden_variables=None,
                 verbosity=0):
        
        self.verbosity = verbosity
        self.N = graph.shape[0]
        self.tau_max = tau_max

        # 
        # Checks regarding graph type
        #
        supported_graphs = ['dag', 
                            'admg',
                            'tsg_dag',
                            'tsg_admg',
                            'stationary_dag',
                            'stationary_admg',

                            'mag',
                            'tsg_mag',
                            'stationary_mag',
                            # 'pag',
                            # 'tsg_pag',
                            # 'stationary_pag',
                            ]
        if graph_type not in supported_graphs:
            raise ValueError("Only graph types %s supported!" %supported_graphs)

        if hidden_variables is None:
            hidden_variables = []
        # Used by the latent projection in _construct_graph. CausalEffects sets
        # this before calling Graphs.__init__; set it here as well so that
        # Graphs can be used on its own with hidden variables.
        self.hidden_variables = set(hidden_variables)

        # Only needed for later extension to MAG/PAGs
        if 'pag' in graph_type:
            self.possible = True 
            self.definite_status = True
        else:
            self.possible = False
            self.definite_status = False


        # Construct internal graph from input graph depending on graph type
        # and hidden variables
        self._construct_graph(graph=graph, graph_type=graph_type,
                              hidden_variables=hidden_variables)

        self._check_graph(self.graph)


    def _construct_graph(self, graph, graph_type, hidden_variables):
        """Construct internal graph object based on input graph and hidden variables.

           Uses the latent projection operation.
        """

        if graph_type in ['dag', 'admg']: 
            if graph.ndim != 2:
                raise ValueError("graph_type in ['dag', 'admg'] assumes graph.shape=(N, N).")

            allowed_edges = ["-->", "<--", "<->", "<-+", "+->", ""] 
            if np.any(np.isin(graph, allowed_edges) == False):
                raise ValueError("Graph contains invalid graph edge. " +
                                 "For graph_type = %s only %s are allowed." %(graph_type, str(allowed_edges)))

            # Convert to shape [N, N, 1, 1] with dummy dimension
            # to process as tsg_dag or tsg_admg with potential hidden variables
            self.graph = np.expand_dims(graph, axis=(2, 3))

            if len(hidden_variables) > 0:
                self.graph = self._get_latent_projection_graph()
                self.graph_type = "tsg_admg"
            else:
                self.graph_type = 'tsg_' + graph_type


        elif graph_type in ['tsg_mag', 'mag']:
            allowed_edges = ["-->", "<--", "<->", ""]
            if np.any(np.isin(graph, allowed_edges) == False):
                raise ValueError("Graph contains invalid graph edge. " +
                                 "For graph_type = %s only %s are allowed." % (graph_type, str(allowed_edges)))
            
            if len(hidden_variables) > 0:
                raise ValueError(f"Hidden variables cannot be combined with {graph_type}.")

            if graph_type == 'mag':
                if graph.ndim != 2:
                    raise ValueError("graph_type 'mag' assumes graph.shape=(N, N).")
                self.graph = np.expand_dims(graph, axis=(2, 3))
                self.graph_type = 'tsg_' + graph_type
            else:
                if graph.ndim != 4:
                    raise ValueError("tsg-graph_type assumes graph.shape=(N, N, tau_max+1, tau_max+1).")
                # tau_max is implicitly given by the dimensions
                self.graph = graph
                self.tau_max = graph.shape[2] - 1
                self.graph_type = graph_type

        elif graph_type in ['tsg_dag', 'tsg_admg']:
            if graph.ndim != 4:
                raise ValueError("tsg-graph_type assumes graph.shape=(N, N, tau_max+1, tau_max+1).")

            allowed_edges = ["-->", "<--", "<->", "<-+", "+->", ""] 
            if np.any(np.isin(graph, allowed_edges) == False):
                raise ValueError("Graph contains invalid graph edge. " +
                                 "For graph_type = %s only %s are allowed." %(graph_type, str(allowed_edges)))

            # tau_max is implicitly given by the dimensions
            self.graph = graph
            self.tau_max = graph.shape[2] - 1

            if len(hidden_variables) > 0:
                self.graph = self._get_latent_projection_graph()
                self.graph_type = "tsg_admg"
            else:
                self.graph_type = graph_type   

        elif graph_type in ['stationary_dag', 'stationary_admg', 'stationary_mag']:
            # Stationary DAG/ADMG/MAG, with optional hidden_variables, via the
            # exact finite projection below (time_series_graph_projection)
            if graph.ndim != 3:
                raise ValueError("stationary graph_type assumes graph.shape=(N, N, tau_max+1).")
            
            allowed_edges = ["-->", "<--", "<->", "<-+", "+->", ""] 
            if np.any(np.isin(graph, allowed_edges) == False):
                raise ValueError("Graph contains invalid graph edge. " +
                                 "For graph_type = %s only %s are allowed." %(graph_type, str(allowed_edges)))

            # graph[i,j,tau] is the link between (i, t-tau) and (j, t). For
            # tau > 0 it cannot point from (j, t) back in time: '<--' is only
            # accepted as the mirrored copy of graph[j,i,tau] = '-->'. The
            # two entries of a contemporaneous pair must not contradict each
            # other.
            for i, j, tau in zip(*np.where(np.isin(graph, ["<--", "<-+"]))):
                if tau > 0 and graph[j, i, tau] != self._reverse_link(graph[i, j, tau]):
                    raise ValueError(
                        "graph[%d,%d,%d]='%s': graph[i,j,tau] with tau > 0 "
                        "is the link from (i, t-tau) to (j, t) and cannot "
                        "point back in time. Set graph[%d,%d,%d]='%s' for a "
                        "link from (%d, t-%d) to (%d, t)." % (
                            i, j, tau, graph[i, j, tau], j, i, tau,
                            self._reverse_link(graph[i, j, tau]), j, tau, i))
            for i, j in zip(*np.where(graph[:, :, 0] != "")):
                if (i != j and graph[j, i, 0] != ""
                        and graph[j, i, 0] != self._reverse_link(graph[i, j, 0])):
                    raise ValueError(
                        "graph needs to have consistent contemporaneous "
                        "edges: graph[%d,%d,0]='%s' requires "
                        "graph[%d,%d,0]='%s'." % (
                            i, j, graph[i, j, 0], j, i,
                            self._reverse_link(graph[i, j, 0])))

            stat_graph = deepcopy(graph)

            # Construct the finite marginal ts-ADMG on the window [t-tau_max, t]
            # EXACTLY: the construction of Gerhardus et al. (arXiv:2310.05526,
            # Algorithms 1 and 2), with the common-ancestor queries decided by
            # boolean VAR reachability (time_series_graph_projection.
            # VARReachability) instead of the number-theoretic method of that
            # paper. The previous construction searched for common ancestors
            # before the window only up to max_lag = 10*tau_max and could miss
            # bidirected edges (Examples B.1/B.2 of arXiv:2310.05526; see the
            # tutorial causal_effect_estimation/
            # stationary_graph_projection.ipynb for an example with a
            # confounder 42 steps back).
            self.graph = graph
            if graph_type == 'stationary_mag':
                # A stationary ts-MAG (no selection bias) must be ancestral;
                # this is decidable on the infinite graph via the Psi matrices
                # of the directed part (check_stationary_mag). The projection
                # then runs on the canonical ts-DAG, and the finite window is
                # MAG-ified so that edge visibility / amenability can be
                # evaluated on an actual MAG.
                check_stationary_mag(_ts_mixed_from_graph_array(stat_graph))
            self.graph = self.construct_graph_from_stationary_tsg(
                stat_graph, self.tau_max, self.hidden_variables)
            if graph_type == 'stationary_mag':
                self.graph = tsg_mag_from_tsg_admg_array(self.graph)
                self.graph_type = "tsg_mag"
            else:
                self.graph_type = "tsg_admg"

            # Also create stationary graph extended to tau_max (a user-given
            # tau_max may be smaller than the lag dimension of the graph)
            stat_tau = max(self.tau_max, stat_graph.shape[2] - 1)
            self.stationary_graph = np.zeros((self.N, self.N, stat_tau + 1), dtype='<U3')
            self.stationary_graph[:, :, :stat_graph.shape[2]] = stat_graph

    def _check_graph(self, graph):
        """Checks that graph contains no invalid entries/structure.

        Assumes graph.shape = (N, N, tau_max+1, tau_max+1)
        """

        allowed_edges = ["-->", "<--"]
        if 'admg' in self.graph_type:
            allowed_edges += ["<->", "<-+", "+->"]
        elif 'mag' in self.graph_type:
            allowed_edges += ["<->"]
        elif 'pag' in self.graph_type:
            allowed_edges += ["<->", "o-o", "o->", "<-o"]                         # "o--",
                        # "--o",
                        # "x-o",
                        # "o-x",
                        # "x--",
                        # "--x",
                        # "x->",
                        # "<-x",
                        # "x-x",
                    # ]

        graph_dict = defaultdict(list)
        for i, j, taui, tauj in zip(*np.where(graph)):
            edge = graph[i, j, taui, tauj]
            if edge != self._reverse_link(graph[j, i, tauj, taui]):
                raise ValueError(
                    "graph needs to have consistent edges (eg"
                    " graph[i,j,taui,tauj]='-->' requires graph[j,i,tauj,taui]='<--')"
                )

            if edge not in allowed_edges:
                raise ValueError("Invalid graph edge %s. " %(edge) +
                                 "For graph_type = %s only %s are allowed." %(self.graph_type, str(allowed_edges)))

            if edge == "-->" or edge == "+->":
                # Map to (i,-taui, j, tauj) graph
                indexi = i * (self.tau_max + 1) + taui
                indexj = j * (self.tau_max + 1) + tauj
                #dictionary containing all links
                graph_dict[indexj].append(indexi)

        # Check for cycles
        if self._check_cyclic(graph_dict):
            raise ValueError("graph is cyclic.")

        if 'mag' in self.graph_type:
            self._check_almost_cyclic(graph_dict)
        # if PAG???

    def _check_cyclic(self, graph_dict):
        """Return True if the graph_dict has a cycle.

        graph_dict must be represented as a dictionary mapping vertices to
        iterables of neighbouring vertices. For example:

        >> self._check_cyclic({1: (2,), 2: (3,), 3: (1,)})
        True
        >> self._check_cyclic({1: (2,), 2: (3,), 3: (4,)})
        False
        """

        path = set()
        visited = set()

        def visit(vertex):
            if vertex in visited:
                return False
            visited.add(vertex)
            path.add(vertex)
            for neighbour in graph_dict.get(vertex, ()):
                if neighbour in path or visit(neighbour):
                    return True
            path.remove(vertex)
            return False

        return any(visit(v) for v in graph_dict)

    def _check_almost_cyclic(self, parents_dict):
        """Check for almost-cycles in MAG.

        An almost-cycle is a directed cycle with one edge replaced by a bidirected edge. To check
        that no almost-cycles are present in the MAG, we can check for each bidirected edge that
        no endpoint is an ancestor of the other endpoint.
        Since there are no cycles in the graph containing only the directed edges, we first calculate
        a (reversed) topological ordering of the nodes considering only the directed edges, and then it is sufficient
        to check for each bidirected edge that the endpoint with the lower order is not an ancestor
        of the other endpoint using DFS on the nodes in between in the topological ordering.
        """
        # Count incoming edges
        child_count = { i: 0 for i in range(self.N * (self.tau_max + 1))}
        for indexi, parents in parents_dict.items():
            for par in parents:
                child_count[par] +=1
        # Get topological ordering of nodes considering only directed edges
        ordering = []
        while child_count:
            for index, count in child_count.items():
                if count == 0:
                    for par in parents_dict[index]:
                        child_count[par] -= 1
                    del child_count[index]
                    ordering.append(index)
                    break
        order_index = {node: index for index, node in enumerate(ordering)}
        # Check for almost-cycles
        for i, j, taui, tauj in zip(*np.where(self.graph)):
            edge = self.graph[i, j, taui, tauj]
            if edge == "<->" and (i * (self.tau_max + 1) + taui < j * (self.tau_max + 1) + tauj):
                indexi = i * (self.tau_max + 1) + taui
                indexj = j * (self.tau_max + 1) + tauj

                if order_index[indexi] < order_index[indexj]:
                    higher = indexj
                    lower = indexi
                else:
                    higher = indexi
                    lower = indexj
                # DFS from higher to check if lower is reachable
                stack = [lower]
                visited_dfs = set()
                while stack:
                    current = stack.pop()
                    for par in parents_dict[current]:
                        if par == higher:
                            raise ValueError("Graph contains an almost-cycle.")
                        elif par not in visited_dfs and order_index[lower] < order_index[par] < order_index[higher]:
                            stack.append(par)

    def get_mediators(self, start, end):
        """Returns mediator variables on proper causal paths.

        Parameters
        ----------
        start : set
            Set of start nodes.
        end : set
            Set of end nodes.

        Returns
        -------
        mediators : set
            Mediators on causal paths from start to end.
        """

        des_X = self._get_descendants(start)

        mediators = set()

        # Walk along proper causal paths backwards from Y to X
        # potential_mediators = set()
        for y in end:
            j, tau = y 
            this_level = [y]
            while len(this_level) > 0:
                next_level = []
                for varlag in this_level:
                    for parent in self._get_parents(varlag):
                        i, tau = parent
                        if (parent in des_X
                            and parent not in mediators
                            # and parent not in potential_mediators
                            and parent not in start
                            and parent not in end
                            and (-self.tau_max <= tau <= 0)): # or self.ignore_time_bounds)):
                            mediators = mediators.union(set([parent]))
                            next_level.append(parent)
                            
                this_level = next_level  

        return mediators

    def _reverse_link(self, link):
        """Reverse a given link, taking care to replace > with < and vice versa."""
        return reverse_link(link)

    def _match_link(self, pattern, link):
        """Matches pattern including wildcards with link.
           
           In an ADMG we have edge types ["-->", "<--", "<->", "+->", "<-+"].
           Here +-> corresponds to having both "-->" and "<->".

           In a MAG we have edge types   ["-->", "<--", "<->"].
        """
        
        if pattern == '' or link == '':
            return True if pattern == link else False
        else:
            left_mark, middle_mark, right_mark = pattern
            if left_mark != '*':
                if link[0] != left_mark: return False

            if right_mark != '*':
                if link[2] != right_mark: return False
            
            if middle_mark != '*' and link[1] != middle_mark: return False    
                       
            return True

    def _find_adj(self, node, patterns, exclude=None, return_link=False):
        """Find adjacencies of node that match given patterns."""
        
        graph = self.graph

        if exclude is None:
            exclude = []

        # Setup
        i, lag_i = node
        lag_i = abs(lag_i)

        if exclude is None: exclude = []
        if type(patterns) == str:
            patterns = [patterns]

        # Init
        adj = []
        # Find adjacencies going forward/contemp
        for k, lag_ik in zip(*np.where(graph[i,:,lag_i,:])):
            for patt in patterns:
                if self._match_link(patt, graph[i,k,lag_i,lag_ik]):
                    match = (int(k), -int(lag_ik))
                    if match not in exclude:
                        if return_link:
                            adj.append((graph[i,k,lag_i,lag_ik], match))
                        else:
                            adj.append(match)
                    break

        
        # Find adjacencies going backward/contemp
        for k, lag_ki in zip(*np.where(graph[:,i,:,lag_i])):  
            for patt in patterns:
                if self._match_link(self._reverse_link(patt), graph[k,i,lag_ki,lag_i]):
                    match = (int(k), -int(lag_ki))
                    if match not in exclude:
                        if return_link:
                            adj.append((self._reverse_link(graph[k,i,lag_ki,lag_i]), match))
                        else:
                            adj.append(match)
                    break
     
        adj = list(set(adj))
        return adj

    def _is_match(self, nodei, nodej, pattern_ij):
        """Check whether the link between X and Y agrees with pattern."""

        graph = self.graph

        (i, lag_i) = nodei
        (j, lag_j) = nodej
        tauij = lag_j - lag_i
        if abs(tauij) >= graph.shape[2]:
            return False
        return ((tauij >= 0 and self._match_link(pattern_ij, graph[i, j, tauij])) or
               (tauij < 0 and self._match_link(self._reverse_link(pattern_ij), graph[j, i, abs(tauij)])))

    def _get_children(self, varlag):
        """Returns set of children (varlag --> ...) for (lagged) varlag."""
        if self.possible:
            patterns=['-*>', 'o*o', 'o*>']
        else:
            patterns=['-*>', '+*>']
        return self._find_adj(node=varlag, patterns=patterns)

    def _get_parents(self, varlag):
        """Returns set of parents (varlag <-- ...) for (lagged) varlag."""
        if self.possible:
            patterns=['<*-', 'o*o', '<*o']
        else:
            patterns=['<*-', '<*+']
        return self._find_adj(node=varlag, patterns=patterns)

    def _get_spouses(self, varlag):
        """Returns set of spouses (varlag <-> ...)  for (lagged) varlag."""
        return self._find_adj(node=varlag, patterns=['<*>', '+*>', '<*+'])

    def _get_neighbors(self, varlag):
        """Returns set of neighbors (varlag --- ...) for (lagged) varlag."""
        return self._find_adj(node=varlag, patterns=['-*-'])

    def _get_ancestors(self, W):
        """Get ancestors of nodes in W up to time tau_max.
        
        Includes the nodes themselves.
        """

        ancestors = set(W)

        for w in W:
            j, tau = w 
            this_level = [w]
            while len(this_level) > 0:
                next_level = []
                for varlag in this_level:

                    for par in self._get_parents(varlag):
                        i, tau = par
                        if par not in ancestors and -self.tau_max <= tau <= 0:
                            ancestors = ancestors.union(set([par]))
                            next_level.append(par)

                this_level = next_level       

        return ancestors

    def _get_all_parents(self, W):
        """Get parents of nodes in W up to time tau_max.
        
        Includes the nodes themselves.
        """

        parents = set(W)

        for w in W:
            j, tau = w 
            for par in self._get_parents(w):
                i, tau = par
                if par not in parents and -self.tau_max <= tau <= 0:
                    parents = parents.union(set([par]))

        return parents

    def _get_all_spouses(self, W):
        """Get spouses of nodes in W up to time tau_max.
        
        Includes the nodes themselves.
        """

        spouses = set(W)

        for w in W:
            j, tau = w 
            for spouse in self._get_spouses(w):
                i, tau = spouse
                if spouse not in spouses and -self.tau_max <= tau <= 0:
                    spouses = spouses.union(set([spouse]))

        return spouses

    def _get_descendants(self, W):
        """Get descendants of nodes in W up to time t.
        
        Includes the nodes themselves.
        """

        descendants = set(W)

        for w in W:
            j, tau = w 
            this_level = [w]
            while len(this_level) > 0:
                next_level = []
                for varlag in this_level:
                    for child in self._get_children(varlag):
                        i, tau = child
                        if (child not in descendants 
                            and (-self.tau_max <= tau <= 0)): # or self.ignore_time_bounds)):
                            descendants = descendants.union(set([child]))
                            next_level.append(child)

                this_level = next_level       

        return descendants

    def _get_collider_path_nodes(self, start_nodes, mediators, with_parents = True):
        """Returns the set of all nodes from collider path i.e. paths consisting of bidirected edges only
        a node in start_nodes that only contains nodes in mediators and their parents up to maximum time lag.

        The function recognizes only collider paths of at least length 1.

        Parameters
        ----------
        start_nodes : set or list of nodes
            The set of nodes that a collider path may start in.
        mediators : set or list of nodes
            All nodes on the Path that are not start_nodes have to be contained in this set.
        with_parents : bool
            If set to false it will only return the collider path nodes, without its parents.
        """

        collider_path_nodes = set([])
        for w in start_nodes:
            this_level = [w]
            while len(this_level) > 0:
                next_level = []
                for varlag in this_level:
                    for spouse in self._get_spouses(varlag):
                        _, tau = spouse
                        if (spouse not in collider_path_nodes
                            and spouse in mediators
                            and (-self.tau_max <= tau <= 0)): # or self.ignore_time_bounds)):
                            collider_path_nodes.add(spouse)
                            next_level.append(spouse)

                this_level = next_level       

        # Add parents
        if with_parents:
            for par in self._get_all_parents(collider_path_nodes):
                _, tau = par
                if (par not in collider_path_nodes
                    and par in mediators
                    and (-self.tau_max <= tau <= 0)): # or self.ignore_time_bounds)):
                    collider_path_nodes = collider_path_nodes.union(set([par]))

        return collider_path_nodes

    def _get_canonical_dag_from_graph(self, graph):
        """Constructs canonical DAG as links_coeffs dictionary from graph.

        For every <-> link further latent variables are added.
        This corresponds to a canonical DAG (Richardson Spirtes 2002).

        Can be used to evaluate d-separation.
        """

        N, N, tau_maxplusone = graph.shape

        links = {j: [] for j in range(N)}

        # Add further latent variables to accommodate <-> links
        latent_index = N
        for i, j, tau in zip(*np.where(graph)):

            edge_type = graph[i, j, tau]

            # Consider contemporaneous links only once
            if tau == 0 and j > i:
                continue

            if edge_type == "-->":
                links[j].append((i, -tau))
            elif edge_type == "<--":
                links[i].append((j, -tau))
            elif edge_type == "<->":
                links[latent_index] = []
                links[i].append((latent_index, 0))
                links[j].append((latent_index, -tau))
                latent_index += 1
            #     latent_index += 1
            elif edge_type == "+->":
                links[j].append((i, -tau))
                links[latent_index] = []
                links[i].append((latent_index, 0))
                links[j].append((latent_index, -tau))
                latent_index += 1
            elif edge_type == "<-+":
                links[i].append((j, -tau))
                links[latent_index] = []
                links[j].append((latent_index, 0))
                links[i].append((latent_index, -tau))
                latent_index += 1

        return links


    def construct_graph_from_stationary_tsg(self, stat_graph, tau_max,
                                            hidden_variables=None):
        """Exact finite marginal ts-ADMG on the window [t-tau_max, t] of an
        infinite stationary graph, via the projection of Gerhardus et al.
        (arXiv:2310.05526) with an exact VAR-reachability common-ancestor
        engine (see tigramite.time_series_graph_projection).

        This is a provably correct replacement for the earlier stationary branch of
        ``_get_latent_projection_graph``: the only nontrivial question in that
        construction is whether two in-window vertices share a common ancestor
        lying before t-tau_max (the bidirected-edge condition cond_ii), which
        the projection answers exactly and in finite time (Theorems 1+2),
        rather than by a bounded _check_path search with an unsound
        max_lag = 10*tau_max heuristic.

        Parameters
        ----------
        stat_graph : array
            The stationary graph array, shape (N, N, graph_tau+1).
        tau_max : int
            Observed window length.
        hidden_variables : list of (var, lag) tuples, optional
            Hidden time-steps with lag <= 0, matching Tigramite's per-(var, lag)
            ``hidden_variables`` semantics.
        """
        ts = _ts_dag_from_graph_array(stat_graph)
        if hidden_variables:
            hidden_cells = {(v, abs(lag)) for (v, lag) in hidden_variables}
        else:
            hidden_cells = None
        return project_to_tsg_admg_array(ts, p=int(tau_max),
                                         hidden_cells=hidden_cells)

    def _get_latent_projection_graph(self):
        """Latent projection (Pearl 2009) of a finite graph onto its observed
        vertices.

        Used for the finite graph types ('dag', 'admg', 'tsg_dag',
        'tsg_admg'): self.graph, of shape (N, N, tau_max+1, tau_max+1), is
        taken as the complete graph, so no vertices outside the array (e.g.
        before t-tau_max) are considered. The vertices in
        self.hidden_variables, which can be individual time steps (i, -tau),
        are marginalised. The stationary graph types are not projected here:
        they are projected exactly at construction, including confounding
        from before the window, by construct_graph_from_stationary_tsg.

        For observed vertices u = (i, -taui) and v = (j, -tauj), the result
        contains
          (i)  u --> v iff the graph has a directed path u --> ... --> v whose
               non-endpoint vertices are all hidden;
          (ii) u <-> v iff the graph has a path u <-* ... *-> v whose
               non-endpoint vertices are all hidden non-colliders (a hidden
               common cause, or a bidirected edge);
        '+->' if both (i) and (ii) hold. A directed path in both directions
        raises ValueError (cycle).

        Returns
        -------
        aux_graph : array of shape (N, N, tau_max+1, tau_max+1)
            The projected graph.
        """
        hidden_variables_here = self.hidden_variables

        aux_graph = np.zeros((self.N, self.N, self.tau_max + 1, self.tau_max + 1), dtype='<U3')
        aux_graph[:] = ""
        for (i, j) in itertools.product(range(self.N), range(self.N)):
            for jt, tauj in enumerate(range(0, self.tau_max + 1)):
                for it, taui in enumerate(range(0, self.tau_max + 1)):
                    tau = abs(taui - tauj)
                    if tau == 0 and j == i:
                        continue
                    if (i, -taui) in hidden_variables_here or (j, -tauj) in hidden_variables_here:
                        continue

                    cond_i_xy = self._check_path(
                        start=[(i, -taui)],
                        end=[(j, -tauj)],
                        conditions=None,
                        starts_with=['-*>', '+*>'],
                        ends_with=['-*>', '+*>'],
                        path_type='causal',
                        hidden_variables=hidden_variables_here,
                        )
                    cond_i_yx = self._check_path(
                        start=[(j, -tauj)],
                        end=[(i, -taui)],
                        conditions=None,
                        starts_with=['-*>', '+*>'],
                        ends_with=['-*>', '+*>'],
                        path_type='causal',
                        hidden_variables=hidden_variables_here,
                        )
                    cond_ii = self._check_path(
                        start=[(i, -taui)],
                        end=[(j, -tauj)],
                        conditions=None,
                        starts_with=['<**', '+**'],
                        ends_with=['**>', '**+'],
                        path_type='any',
                        hidden_variables=hidden_variables_here,
                        )

                    if cond_i_xy and not cond_i_yx and not cond_ii:
                        aux_graph[i, j, taui, tauj] = "-->"
                        aux_graph[j, i, tauj, taui] = "<--"
                    elif not cond_i_xy and cond_i_yx and not cond_ii:
                        aux_graph[i, j, taui, tauj] = "<--"
                        aux_graph[j, i, tauj, taui] = "-->"
                    elif not cond_i_xy and not cond_i_yx and cond_ii:
                        aux_graph[i, j, taui, tauj] = '<->'
                        aux_graph[j, i, tauj, taui] = '<->'
                    elif cond_i_xy and not cond_i_yx and cond_ii:
                        aux_graph[i, j, taui, tauj] = '+->'
                        aux_graph[j, i, tauj, taui] = '<-+'
                    elif not cond_i_xy and cond_i_yx and cond_ii:
                        aux_graph[i, j, taui, tauj] = '<-+'
                        aux_graph[j, i, tauj, taui] = '+->'
                    elif cond_i_xy and cond_i_yx:
                        raise ValueError("Cycle between %s and %s!"
                                         % (str((i, -taui)), str((j, -tauj))))

        return aux_graph

    def _check_path(self, 
        # graph, 
        start, end,
        conditions=None, 
        starts_with=None,
        ends_with=None,
        path_type='any',
        # causal_children=None,
        hidden_variables=None,
        ):
        """Check whether an open/active path between start and end given conditions exists.
        
        Also allows to restrict start and end patterns and to consider causal/non-causal paths

        hidden_variables is relevant for the latent projection operation.
        """


        if conditions is None:
            conditions = set([])

        start = set(start)
        end = set(end)
        conditions = set(conditions)
        
        # Stationary graphs are projected to a finite tsg_admg at construction
        # (construct_graph_from_stationary_tsg, the exact projection of
        # arXiv:2310.05526), so paths are always checked on a finite graph.
        # Mediators are only needed to restrict to (non-)causal paths.
        if path_type != 'any':
            causal_children = list(self.get_mediators(start, end).union(end))
       


        if starts_with is None:
            starts_with = ['***']
        elif type(starts_with) == str:
            starts_with = [starts_with]

        if ends_with is None:
            ends_with = ['***']
        elif type(ends_with) == str:
            ends_with = [ends_with]
        #
        # Breadth-first search to find connection
        #
        start_from = set()
        for x in start:
            link_neighbors = self._find_adj(node=x, patterns=starts_with, exclude=list(start), return_link=True)
            
            for link_neighbor in link_neighbors:
                link, neighbor = link_neighbor


                if (hidden_variables is not None and neighbor not in end
                                    and neighbor not in hidden_variables):
                    continue

                if path_type == 'non_causal':
                    if (neighbor in causal_children and self._match_link('-*>', link) 
                        and not self._match_link('+*>', link)):
                        continue
                elif path_type == 'causal':
                    if (neighbor not in causal_children): # or self._match_link('<**', link)):
                        continue                    
                start_from.add((x, link, neighbor))


        visited = set()
        for (varlag_i, link_ik, varlag_k) in start_from:
            visited.add((link_ik, varlag_k))

        # Traversing through motifs i *-* k *-* j
        while start_from:

            removables = []
            for (varlag_i, link_ik, varlag_k) in start_from:

                if varlag_k in end:
                    if np.any([self._match_link(patt, link_ik) for patt in ends_with]):
                        return True
                    else:
                        removables.append((varlag_i, link_ik, varlag_k))

            for removable in removables:
                start_from.remove(removable)
            if len(start_from)==0:
                return False

            # Get any neighbor from starting nodes
            # link_ik, varlag_k = start_from.pop()
            varlag_i, link_ik, varlag_k = start_from.pop()


            link_neighbors = self._find_adj(node=varlag_k, patterns='***', exclude=list(start), return_link=True)
            
            for link_neighbor in link_neighbors:
                link_kj, varlag_j = link_neighbor

                if (link_kj, varlag_j) in visited:
                    continue

                if path_type == 'causal':
                    if not (self._match_link('-*>', link_kj) or self._match_link('+*>', link_kj)):
                        continue 

                # If motif  i *-* k *-* j is open, 
                # then add link_kj, varlag_j to visited and start_from
                left_mark = link_ik[2]
                right_mark = link_kj[0]

                if self.definite_status:
                    # Exclude paths that are not definite_status implying that any of the following
                    # motifs occurs:
                    # i *-> k o-* j
                    if (left_mark == '>' and right_mark == 'o'):
                        continue
                    # i *-o k <-* j
                    if (left_mark == 'o' and right_mark == '<'):
                        continue
                    # i *-o k o-* j and i and j are adjacent
                    if (left_mark == 'o' and right_mark == 'o'
                        and self._is_match(varlag_i, varlag_j, "***")):
                        continue

                    # If k is in conditions and motif is *-o k o-*, then motif is blocked since
                    # i and j are non-adjacent due to the check above
                    if varlag_k in conditions and (left_mark == 'o' and right_mark == 'o'):
                        continue  # [('>', '<'), ('>', '+'), ('+', '<'), ('+', '+')]

                # If k is in conditions and left or right mark is tail '-', then motif is blocked
                if varlag_k in conditions and (left_mark == '-' or right_mark == '-'):
                    continue  # [('>', '<'), ('>', '+'), ('+', '<'), ('+', '+')]

                # If k is not in conditions and left and right mark are heads '><', then motif is blocked
                if varlag_k not in conditions and (left_mark == '>' and right_mark == '<'):
                    continue  # [('>', '<'), ('>', '+'), ('+', '<'), ('+', '+')]

                # if (before_taumax and varlag_j not in end 
                #     and varlag_j[1] >= -self.tau_max):
                #     # print("before_taumax ", varlag_j)

                if (hidden_variables is not None and varlag_j not in end
                                    and varlag_j not in hidden_variables):
                    continue

                # Motif is open
                # start_from.add((link_kj, varlag_j))
                visited.add((link_kj, varlag_j))
                start_from.add((varlag_k, link_kj, varlag_j))
                # visited.add((varlag_k, link_kj, varlag_j))


        return False


    def _get_causal_paths(self, source_nodes, target_nodes,
        mediators=None,
        mediated_through=None,
        proper_paths=True,
        ):
        """Returns causal paths via depth-first search.

        Allows to restrict paths through mediated_through.

        """

        source_nodes = set(source_nodes)
        target_nodes = set(target_nodes)

        if mediators is None:
            mediators = set()
        else:
            mediators = set(mediators)

        if mediated_through is None:
            mediated_through = []
        mediated_through = set(mediated_through)

        if proper_paths:
             inside_set = mediators.union(target_nodes) - source_nodes
        else:
             inside_set = mediators.union(target_nodes).union(source_nodes)

        all_causal_paths = {}         
        for w in source_nodes:
            all_causal_paths[w] = {}
            for z in target_nodes:
                all_causal_paths[w][z] = []

        for w in source_nodes:
            
            causal_path = []
            queue = [(w, causal_path)]

            while queue:

                varlag, causal_path = queue.pop()
                causal_path = causal_path + [varlag]
                suitable_nodes = set(self._get_children(varlag)
                    ).intersection(inside_set)
                for node in suitable_nodes:
                    i, tau = node
                    if ((-self.tau_max <= tau <= 0) # or self.ignore_time_bounds)
                        and node not in causal_path):

                        queue.append((node, causal_path)) 
 
                        if node in target_nodes:  
                            if len(mediated_through) > 0 and len(set(causal_path).intersection(mediated_through)) == 0:
                                continue
                            else:
                                all_causal_paths[w][node].append(causal_path + [node]) 

        return all_causal_paths


    def _get_adjacency(self, varleg):
        """
        Get all the nodes that are connected to varleg by any sort of edge. No pattern matching needed.
        """
        var, leg = varleg
        adjacency_matrix = self.graph[var][:, abs(leg)]
        adjacency = [(i, -j) for i, j in zip(*np.where(adjacency_matrix != ''))]
        return adjacency


    def _edge_is_visible(self, edge):
        """
        This function returns true if the edge is visible. In a DAG or CPDAG all directed edges are visible. In a MAG
        or PAG an edge X-->Y is visible if there exists a node V not adjacent to Y such that there is a collider path from
        V into X where all (possibly zero) mediators are parents of Y.

        Parameters
        ----------
        edge : an ordered pair of nodes X and Y, each consisting of their variable index and time lag
        """
        (x, xlag), (y, ylag) = edge
        # only directed edges can be visible
        if self.graph[x][y][abs(xlag)][abs(ylag)] != '-->':
            return False
        # currently not used condition for cpdags
        if 'dag' in self.graph_type:
            return True
        # get all nodes on collider paths in the parents of Y and going into X
        y_parents = set(self._get_parents(edge[1]))
        collider_path_nodes = self._get_collider_path_nodes([edge[0]], y_parents, with_parents=False)
        if collider_path_nodes == set():
            #make sure that the lag of x is given as a negative number
            collider_path_nodes.add((x,- abs(xlag)))
        # check if non-adjacent exists with edge into X or the collider path
        for node in collider_path_nodes:
            if not (set(self._get_spouses(node)).union(set(self._get_parents(node))) - set(self._get_adjacency(edge[1]))
                    == set()):
                return True
        #check if such a node is not a parent of Y
        return False


    def is_amenable(self, source_nodes, target_nodes) -> bool:
        """
        A function that returns whether the Graph is amenable with respect to source_nodes and target_nodes.

        The graph is amenable with respect to source_nodes and target_nodes if every first edge on every
        proper possibly directed path from a source to a target node is visible (Perković et al. 2018).
        Only for an amenable graph can a valid adjustment set exist.

        Parameters
        ----------
        source_nodes : list of nodes (tuples containing a variable index in [0,self.N) and a time lag in [-self.tau_max, 0])
        target_nodes : list of nodes (tuples containing a variable index in [0,self.N) and a time lag in [-self.tau_max, 0])

        Returns
        -------
        amenable : bool

        References
        ----------
        E. Perković, J. Textor, M. Kalisch, M. H. Maathuis: Complete graphical
        characterization and construction of adjustment sets in Markov
        equivalence classes of ancestral graphs. Journal of Machine Learning
        Research 18(220):1-62, 2018.
        """
        if self.graph_type in ['dag', 'tsg_dag', 'stationary_dag']:
            return True
        all_nodes = [(i, -tau) for i in range(self.N) for tau in range(self.tau_max + 1)]
        paths = self._get_causal_paths(source_nodes, target_nodes, mediators=all_nodes)
        first_edges = set()
        for source in source_nodes:
            for target in target_nodes:
                for path in paths[source][target]:
                    first_edges.add((path[0], path[1]))
        for edge in first_edges:
            if not self._edge_is_visible(edge):
                return False
        return True


    @staticmethod
    def get_dict_from_graph(graph, parents_only=False):
        """Helper function to convert graph to dictionary of links.

        Parameters
        ----------
        graph : array of shape (N, N, tau_max+1)
            Matrix format of graph in string format.

        parents_only : bool
            Whether to only return parents ('-->' in graph)

        Returns
        -------
        links : dict
            Dictionary of form {0:{(0, -1): o-o, ...}, 1:{...}, ...}.
        """
        N = graph.shape[0]

        links = dict([(j, {}) for j in range(N)])

        if parents_only:
            for (i, j, tau) in zip(*np.where(graph=='-->')):
                links[int(j)][(int(i), -int(tau))] = str(graph[i,j,tau])
        else:
            for (i, j, tau) in zip(*np.where(graph!='')):
                links[int(j)][(int(i), -int(tau))] = str(graph[i,j,tau])

        return links

    @staticmethod
    def get_graph_from_dict(links, tau_max=None):
        """Helper function to convert dictionary of links to graph array format.

        Parameters
        ----------
        links : dict
            Dictionary of form {0:[((0, -1), coeff, func), ...], 1:[...], ...}.
            Also format {0:[(0, -1), ...], 1:[...], ...} is allowed.
        tau_max : int or None
            Maximum lag. If None, the maximum lag in links is used.

        Returns
        -------
        graph : array of shape (N, N, tau_max+1)
            Graph with '-->' for links (and '<--' in the mirrored lag-0 entry).
        """
        return links_to_graph(links, tau_max=tau_max)
