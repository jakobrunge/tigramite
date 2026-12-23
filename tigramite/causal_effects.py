"""Tigramite causal inference for time series."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

import warnings
import numpy as np
import itertools
from copy import deepcopy
from tigramite.models import Models, _node_components, _check_component_overlaps
from tigramite.graphs import Graphs

class CausalEffects(Graphs):
    r"""Causal effect estimation.

    Methods for the estimation of linear or non-parametric causal effects 
    between (potentially multivariate) X and Y (potentially conditional 
    on S) by (generalized) backdoor adjustment. Various graph types are 
    supported, also including hidden variables.
    
    Linear and non-parametric estimators are based on sklearn. For the 
    linear case without hidden variables also an efficient estimation 
    based on Wright's path coefficients is available. This estimator 
    also allows to estimate mediation effects.

    See the corresponding paper [6]_ and tigramite tutorial for an 
    in-depth introduction. 

    References
    ----------

    .. [6] J. Runge, Necessary and sufficient graphical conditions for
           optimal adjustment sets in causal graphical models with 
           hidden variables, Advances in Neural Information Processing
           Systems, 2021, 34 
           https://proceedings.neurips.cc/paper/2021/hash/8485ae387a981d783f8764e508151cd9-Abstract.html


    Parameters
    ----------
    graph : array of either shape [N, N], [N, N, tau_max+1], or [N, N, tau_max+1, tau_max+1]
        Different graph types are supported, see tutorial.
    X : list of tuples
        List of tuples [(i, -tau), ...] containing cause variables.
    Y : list of tuples
        List of tuples [(j, 0), ...] containing effect variables. Nodes that
        are not descendants of X are removed from Y with a warning (X has no
        causal effect on them, and with such nodes in Y the optimal
        adjustment set can be invalid for the other nodes of Y), unless no
        node of Y is a descendant of X.
    S : list of tuples
        List of tuples [(i, -tau), ...] containing conditioned variables.  
    graph_type : str
        Type of graph.
    hidden_variables : list of tuples
        Hidden variables in format [(i, -tau), ...]. The internal graph is 
        constructed by a latent projection.
    check_SM_overlap : bool
        Whether to check whether S overlaps with M.
    verbosity : int, optional (default: 0)
        Level of verbosity.
    tau_max : int, optional (default: None)
        Time window used for stationary graph types ('stationary_dag',
        'stationary_admg', 'stationary_mag'): the stationary graph is
        projected exactly to a finite tsg graph on [t-tau_max, t]. If None,
        the heuristic default max-lag(X, Y, S) + lag-dimension of the
        stationary graph is used, which is not provably sufficient in
        general; pass a larger value if no valid adjustment set is found.
        Ignored for non-stationary graph types.

    Notes
    -----
    For 'stationary_admg' and 'stationary_mag', the bidirected edges of the
    stationary graph are the complete specification of latent confounding:
    each instance of a bidirected edge stands for its own latent, independent
    across time. A persistent (autocorrelated) latent confounds the series at
    every lag, which no finite set of bidirected edges expresses. Model such
    a latent as a variable of a 'stationary_dag', including its
    autodependency, and list its cells (i, -tau), 0 <= tau <= tau_max, in
    hidden_variables; cells before the window are marginalised
    automatically. Likewise, using a graph estimated on a finite window (for
    example by LPCMCI up to tau_max) as a 'stationary_admg' or
    'stationary_mag' asserts that no confounding acts beyond that window.
    """

    def __init__(self,
                 graph,
                 graph_type,
                 X,
                 Y,
                 S=None,
                 hidden_variables=None,
                 check_SM_overlap=True,
                 verbosity=0,
                 tau_max=None):
        
        self.verbosity = verbosity
        self.N = graph.shape[0]

        if S is None:
            S = []

        self.listX = list(X)
        self.listY = list(Y)
        self.listS = list(S)

        self.X = set(X)
        self.Y = set(Y)
        self.S = set(S)    

        if hidden_variables is None:
            hidden_variables = []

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

        # Determine tau_max
        if graph_type in ['dag', 'admg', 'mag']: 
            self.tau_max = 0

        elif graph_type in ['tsg_dag', 'tsg_admg', 'tsg_mag']:
            # tau_max is implicitly derived from
            # the dimensions 
            self.tau_max = graph.shape[2] - 1

        elif graph_type in ['stationary_dag', 'stationary_admg', 'stationary_mag']:
            # For a stationary DAG without hidden variables it's sufficient to consider
            # a tau_max that includes the parents of X, Y, M, and S. A conservative
            # estimate thereof is simply the lag-dimension of the stationary DAG plus
            # the maximum lag of XYS.
            statgraph_tau_max = graph.shape[2] - 1
            maxlag_XYS = 0
            for varlag in self.X.union(self.Y).union(self.S):
                maxlag_XYS = max(maxlag_XYS, abs(varlag[1]))
            if tau_max is not None:
                # User-specified time window. There is in general no finite
                # tau_max that is provably sufficient for stationary adjustment
                # (the optimal adjustment set can recede infinitely far into the
                # past, e.g. along a collider chain), so the window is left to
                # the user; if get_optimal_set() finds no valid set within it,
                # a diagnostic suggests increasing tau_max.
                if tau_max < maxlag_XYS:
                    raise ValueError(
                        "tau_max=%d is smaller than the maximal lag %d of X, Y, "
                        "and S; choose tau_max >= %d."
                        % (tau_max, maxlag_XYS, maxlag_XYS))
                self.tau_max = tau_max
            else:
                # Default heuristic (NOT provably sufficient in general): the
                # lag-dimension of the stationary graph plus the maximal lag of
                # X, Y, S. Pass tau_max explicitly to widen the window.
                self.tau_max = maxlag_XYS + statgraph_tau_max
        else:
            raise ValueError("graph_type invalid.")

        self.hidden_variables = set(hidden_variables)
        if len(self.hidden_variables.intersection(self.X.union(self.Y).union(self.S))) > 0:
            raise ValueError("XYS overlaps with hidden_variables!")

        # self.tau_max is needed in the Graphs class
        Graphs.__init__(self, 
                        graph=graph,
                        graph_type=graph_type,
                        tau_max=self.tau_max,
                        hidden_variables=self.hidden_variables,
                        verbosity=verbosity)

        self._check_XYS()

        # X has no causal effect on nodes of Y that are not descendants of X.
        # They are removed from Y: with such nodes in Y their descendants
        # would be forbidden nodes although they do not lie on causal paths
        # from X, and the optimal adjustment set can then be invalid for the
        # other nodes of Y. If no node of Y is a descendant of X, Y is kept
        # (no causal path, see below).
        desX = self._get_descendants(self.X)
        non_descendants = [y for y in self.listY if y not in desX]
        if 0 < len(non_descendants) < len(self.listY):
            warnings.warn(
                "The nodes %s of Y are not descendants of X and are removed "
                "from Y: X has no causal effect on them. The effect is "
                "estimated for Y = %s."
                % (non_descendants,
                   [y for y in self.listY if y in desX]))
            self.listY = [y for y in self.listY if y in desX]
            self.Y = set(self.listY)
            Y = self.listY

        # Amenability gate for MAG graph types (Perkovic et al., JMLR 2018):
        # adjustment sets exist only if every proper possibly-directed path
        # from X to Y starts with a VISIBLE edge. For DAGs/ADMGs the graph is
        # the causal model itself and no visibility condition applies.
        if 'mag' in self.graph_type:
            self._amenable = self.is_amenable(list(self.X), list(self.Y))
            if not self._amenable and self.verbosity > 0:
                print("Graph is NOT amenable w.r.t. (X, Y): some proper "
                      "possibly-directed path from X to Y starts with an "
                      "invisible edge; no valid adjustment set exists.")
        else:
            self._amenable = True

        self.ancX = self._get_ancestors(X)
        self.ancY = self._get_ancestors(Y)
        self.ancS = self._get_ancestors(S)

        # If X is not in anc(Y), then no causal link exists
        if self.ancY.intersection(set(X)) == set():
            self.no_causal_path = True
            if self.verbosity > 0:
                print("No causal path from X to Y exists.")
        else:
            self.no_causal_path = False

        # Get mediators
        mediators = self.get_mediators(start=self.X, end=self.Y) 

        M = set(mediators)
        self.M = M

        self.listM = list(self.M)

        for varlag in self.X.union(self.Y).union(self.S):
            if abs(varlag[1]) > self.tau_max:
                raise ValueError("X, Y, S must have time lags inside graph.")

        if len(self.X.intersection(self.Y)) > 0:
            raise ValueError("Overlap between X and Y.")

        if len(self.S.intersection(self.Y.union(self.X))) > 0:
            raise ValueError("Conditions S overlap with X or Y.")

        # No explicit check for X overlapping des(M) (or des(Y)): then no valid
        # adjustment set exists, since a path X' <- ... <- W -> ... -> Y with W
        # a mediator (or Y itself) consists of forbidden nodes only, and
        # get_optimal_set() returns False. The effect can still be identified
        # by other means (e.g. Wright's method in linear models), so this is
        # not an error here.

        if check_SM_overlap and len(self.S.intersection(self.M)) > 0:
            raise ValueError("Conditions S overlap with mediators M.")

        self.desX = self._get_descendants(self.X)
        self.desY = self._get_descendants(self.Y)
        self.desM = self._get_descendants(self.M)
        self.descendants = self.desY.union(self.desM)

        # Define forb as X and descendants of YM
        self.forbidden_nodes = self.descendants.union(self.X)  #.union(S)

        # Define valid ancestors
        self.vancs = self.ancX.union(self.ancY).union(self.ancS) - self.forbidden_nodes

        if self.verbosity > 0:
            if len(self.S.intersection(self.desX)) > 0:
                print("Warning: Potentially outside assumptions: Conditions S overlap with des(X)")

        # Here only check if S overlaps with des(Y), leave the option that S
        # contains variables in des(M) to the user
        if len(self.S.intersection(self.desY)) > 0:
            raise ValueError("Not identifiable: Conditions S overlap with des(Y).")

        if self.verbosity > 0:
            print("\n##\n## Initializing CausalEffects class\n##"
                  "\n\nInput:")
            print("\ngraph_type = %s" % graph_type
                  + "\nX = %s" % self.listX
                  + "\nY = %s" % self.listY
                  + "\nS = %s" % self.listS
                  + "\nM = %s" % self.listM
                  )
            if len(self.hidden_variables) > 0:
                print("\nhidden_variables = %s" % self.hidden_variables
                      ) 
            print("\n\n")
            if self.no_causal_path:
                print("No causal path from X to Y exists!")


    def _check_XYS(self):
        """Check whether XYS are sober.
        """

        XYS = self.X.union(self.Y).union(self.S)
        for xys in XYS:
            var, lag = xys 
            if var < 0 or var >= self.N:
                raise ValueError("XYS vars must be in [0...N-1]")
            if lag < -self.tau_max or lag > 0:
                raise ValueError("XYS lags must be in [-taumax...0]")


    def _layout_nodes(self, nodes):
        if nodes == 'X':
            return self.listX
        if nodes == 'S':
            return self.listS
        if nodes == 'Y':
            return self.listY
        raise ValueError("nodes must be 'X', 'S' or 'Y'.")

    def get_intervention_layout(self, dataframe=None, nodes='X'):
        """Returns the columns of intervention_data (or conditions_data, or
        of the predicted effect).

        Each node of X is one block of columns, in the order of X. With
        vector_vars in the dataframe, a block has one column per component,
        in the order of dataframe.vector_vars, shifted by the lag of the
        node. Without vector_vars, every node is one column.

        Parameters
        ----------
        dataframe : data object, optional (default: None)
            Tigramite dataframe object. If None, the dataframe of the last
            fit is used.
        nodes : {'X', 'S', 'Y'}
            Layout of intervention_data ('X'), conditions_data ('S') or the
            predicted effect ('Y').

        Returns
        -------
        layout : list of tuples
            One entry (node, (component_var, component_lag)) per column.
        """
        if dataframe is None:
            dataframe = getattr(self, 'dataframe', None)
        if dataframe is None:
            raise ValueError("Pass the dataframe or fit the model first.")
        return _node_components(dataframe, self._layout_nodes(nodes))

    def build_intervention_data(self, values, dataframe=None, nodes='X'):
        """Builds intervention_data (or conditions_data) from a dictionary.

        Parameters
        ----------
        values : dict
            {node: values} for every node of X (or S). For a node with d
            components, values is a number (d = 1), an array of shape (d,)
            for one intervention, or of shape (n_interventions, d). For a
            scalar node, an array of shape (n_interventions,) is also
            possible. Nodes with a single intervention are repeated to the
            number of interventions of the other nodes.
        dataframe : data object, optional (default: None)
            Tigramite dataframe object. If None, the dataframe of the last
            fit is used.
        nodes : {'X', 'S'}
            Build intervention_data ('X') or conditions_data ('S').

        Returns
        -------
        data : numpy array of shape (n_interventions, number of columns)
            Columns as in get_intervention_layout.
        """
        if nodes not in ('X', 'S'):
            raise ValueError("nodes must be 'X' or 'S'.")
        layout = self.get_intervention_layout(dataframe=dataframe,
                                              nodes=nodes)
        node_list = self._layout_nodes(nodes)
        if set(values) != set(node_list):
            raise ValueError("values must have exactly the nodes %s as keys, "
                             "got %s." % (str(node_list), str(list(values))))
        blocks = []
        for node in node_list:
            dim = sum(1 for n, _ in layout if n == node)
            block = np.asarray(values[node], dtype=float)
            if block.ndim == 0:
                block = block.reshape(1, 1)
            elif block.ndim == 1:
                block = block.reshape(-1, 1) if dim == 1 else block.reshape(1, -1)
            if block.ndim != 2 or block.shape[1] != dim:
                raise ValueError("Node %s has %d component(s); its values "
                                 "have shape %s." % (str(node), dim,
                                 str(np.shape(values[node]))))
            blocks.append(block)
        n_interventions = max(len(block) for block in blocks)
        for node, block in zip(node_list, blocks):
            if len(block) not in (1, n_interventions):
                raise ValueError("Node %s has %d interventions, other nodes "
                                 "have %d." % (str(node), len(block),
                                               n_interventions))
        return np.hstack([np.repeat(block, n_interventions // len(block),
                                    axis=0) for block in blocks])

    def check_XYS_paths(self):
        """Check whether one can remove nodes from X and Y with no proper causal paths.

        Returns
        -------
        X, Y : cleaned lists of X and Y with irrelevant nodes removed.
        """

        # S is not pruned: the conditions define the estimand. __init__
        # checks their overlap with X, Y and M and raises an error if S
        # contains descendants of Y; an overlap with the descendants of X
        # only gives a note (verbosity > 0).
        oldX = self.X.copy()
        oldY = self.Y.copy()

        # anc_Y = self._get_ancestors(self.Y)
        # anc_S = self._get_ancestors(self.S)

        # Remove first from X those nodes with no causal path to Y or S
        X = set([x for x in self.X if x in self.ancY.union(self.ancS)])
        
        # Remove from Y those nodes with no causal path from X
        # des_X = self._get_descendants(X)

        Y = set([y for y in self.Y if y in self.desX])

        # Also require that all x in X have a proper path to Y or S,
        # that is, the first link goes out of x 
        # and into path nodes
        mediators_S = self.get_mediators(start=self.X, end=self.S)
        path_nodes = list(self.M.union(Y).union(mediators_S)) 
        X = X.intersection(self._get_all_parents(path_nodes))

        if set(oldX) != set(X) and self.verbosity > 0:
            print("Consider pruning X = %s to X = %s " %(oldX, X) +
                  "since only these have a causal path to Y")

        if set(oldY) != set(Y) and self.verbosity > 0:
            print("Consider pruning Y = %s to Y = %s " %(oldY, Y) +
                  "since only these have a causal path from X")

        return (list(X), list(Y))


    def get_optimal_set(self, 
        alternative_conditions=None,
        minimize=False,
        return_separate_sets=False,
        ):
        """Returns optimal adjustment set.
        
        See Runge NeurIPS 2021.

        Parameters
        ----------
        alternative_conditions : set of tuples
            Used only internally in optimality theorem. If None, self.S is used.
        minimize : {False, True, 'colliders_only'} 
            Minimize optimal set. If True, minimize such that no subset 
            can be removed without making it invalid. If 'colliders_only',
            only colliders are minimized.
        return_separate_sets : bool
            Whether to return tuple of parents, colliders, collider_parents, and S.
        
        Returns
        -------
        Oset_S : False or list or tuple of sets
            Returns optimal adjustment set if a valid set exists, otherwise False.
        """
        # In a non-amenable MAG no valid adjustment set exists (some proper
        # possibly-directed path from X to Y starts with an invisible edge).
        if not getattr(self, "_amenable", True):
            return False



        # Needed for optimality theorem where Osets for alternative S are tested
        if alternative_conditions is None:
            S = self.S.copy()
            vancs = self.vancs.copy()
        else:
            S = alternative_conditions
            newancS = self._get_ancestors(S)
            vancs = self.ancX.union(self.ancY).union(newancS) - self.forbidden_nodes

            # vancs = self._get_ancestors(list(self.X.union(self.Y).union(S))) - self.forbidden_nodes

        # descendants = self._get_descendants(self.Y.union(self.M))

        # Sufficient condition for non-identifiability
        if len(self.X.intersection(self.descendants)) > 0:
            return False  # raise ValueError("Not identifiable: Overlap between X and des(M)")

        ##
        ## Construct O-set
        ##

        # Start with parents 
        parents = self._get_all_parents(self.Y.union(self.M)) # set([])

        # Remove forbidden nodes
        parents = parents - self.forbidden_nodes

        # Construct valid collider path nodes
        colliders = set([])
        for w in self.Y.union(self.M):
            j, tau = w 
            this_level = [w]
            non_suitable_nodes = []
            while len(this_level) > 0:
                next_level = []
                for varlag in this_level:
                    suitable_spouses = set(self._get_spouses(varlag)) - set(non_suitable_nodes)
                    for spouse in suitable_spouses:
                        i, tau = spouse
                        if spouse in self.X:
                            return False

                        if (# Node not already in set
                            spouse not in colliders  #.union(parents)
                            # not forbidden
                            and spouse not in self.forbidden_nodes 
                            # in time bounds
                            and (-self.tau_max <= tau <= 0) # or self.ignore_time_bounds)
                            and (spouse in vancs
                                or not self._check_path(#graph=self.graph, 
                                    start=self.X, end=[spouse], 
                                                    conditions=list(parents.union(vancs)) + list(S),
                                                    ))
                                ):
                                colliders = colliders.union(set([spouse]))
                                next_level.append(spouse)
                        else:
                            if spouse not in colliders:
                                non_suitable_nodes.append(spouse)


                this_level = set(next_level) - set(non_suitable_nodes)  

        # Add parents and raise Error if not identifiable
        collider_parents = self._get_all_parents(colliders)
        if len(self.X.intersection(collider_parents)) > 0:
            return False

        colliders_and_their_parents = colliders.union(collider_parents)

        # Add valid collider path nodes and their parents
        Oset = parents.union(colliders_and_their_parents)


        if minimize: 
            removable = []
            # First remove all those that have no path from X
            sorted_Oset =  Oset
            if minimize == 'colliders_only':
                sorted_Oset = [node for node in sorted_Oset if node not in parents]

            for node in sorted_Oset:
                if (not self._check_path(#graph=self.graph, 
                    start=self.X, end=[node], 
                                conditions=list(Oset - set([node])) + list(S))):
                    removable.append(node) 

            Oset = Oset - set(removable)
            if minimize == 'colliders_only':
                sorted_Oset = [node for node in Oset if node not in parents]

            removable = []
            # Next remove all those with no direct connection to Y
            for node in sorted_Oset:
                if (not self._check_path(#graph=self.graph, 
                    start=[node], end=self.Y, 
                            conditions=list(Oset - set([node])) + list(S) + list(self.X),
                            ends_with=['**>', '**+'])): 
                    removable.append(node) 

            Oset = Oset - set(removable)

        Oset_S = Oset.union(S)

        if return_separate_sets:
            return parents, colliders, collider_parents, S
        else:
            return list(Oset_S)


    def _get_collider_paths_optimality(self, source_nodes, target_nodes,
        condition, 
        inside_set=None, 
        start_with_tail_or_head=False, 
        ):
        """Returns relevant collider paths to check optimality.

        Iterates over collider paths within O-set via depth-first search

        """

        for w in source_nodes:
            # Only used to return *all* collider paths 
            # (needed in optimality theorem)
            
            coll_path = []

            queue = [(w, coll_path)]

            non_valid_subsets = []

            while queue:

                varlag, coll_path = queue.pop()

                coll_path = coll_path + [varlag]

                suitable_nodes = set(self._get_spouses(varlag))

                if start_with_tail_or_head and coll_path == [w]:
                    children = set(self._get_children(varlag))
                    suitable_nodes = suitable_nodes.union(children)
 
                for node in suitable_nodes:
                    i, tau = node
                    if ((-self.tau_max <= tau <= 0) # or self.ignore_time_bounds)
                        and node not in coll_path):

                        if condition == 'II' and node not in target_nodes and node not in self.vancs:
                            continue

                        if node in inside_set:
                            if condition == 'I':
                                non_valid = False
                                for pathset in non_valid_subsets[::-1]:
                                    if set(pathset).issubset(set(coll_path + [node])):
                                        non_valid = True
                                        break
                                if non_valid is False:
                                    queue.append((node, coll_path)) 
                                else:
                                    continue
                            elif condition == 'II':
                                queue.append((node, coll_path))

                        if node in target_nodes:  
                            # yield coll_path
                            # collider_paths[node].append(coll_path) 
                            if condition == 'I':         
                                # Construct OπiN
                                Sprime = self.S.union(coll_path)
                                OpiN = self.get_optimal_set(alternative_conditions=Sprime)
                                if OpiN is False:
                                    queue = [(q_node, q_path) for (q_node, q_path) in queue if set(coll_path).issubset(set(q_path + [q_node])) is False]
                                    non_valid_subsets.append(coll_path)
                                else:
                                    return False

                            elif condition == 'II':
                                return True
                                # yield coll_path
 
        if condition == 'I':
            return True
        elif condition == 'II':
            return False
        # return collider_paths


    def check_optimality(self):
        """Check whether optimal adjustment set exists according to Thm. 3 in Runge NeurIPS 2021.

        Returns
        -------
        optimality : bool
            Returns True if an optimal adjustment set exists, otherwise False.
        """

        # Cond. 0: Exactly one valid adjustment set exists
        cond_0 = (self._get_all_valid_adjustment_sets(check_one_set_exists=True))

        #
        # Cond. I
        #
        separate_sets = self.get_optimal_set(return_separate_sets=True)
        if separate_sets is False:
            # No valid adjustment set exists
            return False
        parents, colliders, collider_parents, _ = separate_sets
        Oset = parents.union(colliders).union(collider_parents)
        n_nodes = self._get_all_spouses(self.Y.union(self.M).union(colliders)) - self.forbidden_nodes - Oset - self.S - self.Y - self.M - colliders

        if (len(n_nodes) == 0):
            # # (1) There are no spouses N ∈ sp(YMC) \ (forbOS)
            cond_I = True
        else:
            
            # (2) For all N ∈ N and all its collider paths i it holds that 
            # OπiN does not block all non-causal paths from X to Y
            # cond_I = True
            cond_I = self._get_collider_paths_optimality(
                source_nodes=list(n_nodes), target_nodes=list(self.Y.union(self.M)),
                condition='I', 
                inside_set=Oset.union(self.S), start_with_tail_or_head=False,
                )

        #
        # Cond. II
        #
        e_nodes = Oset.difference(parents)
        cond_II = True
        for E in e_nodes:
            Oset_minusE = Oset.difference(set([E]))
            if self._check_path(#graph=self.graph, 
                start=list(self.X), end=[E], 
                                conditions=list(self.S) + list(Oset_minusE)):
                   
                cond_II = self._get_collider_paths_optimality(
                    target_nodes=self.Y.union(self.M), 
                    source_nodes=list(set([E])),
                    condition='II', 
                    inside_set=list(Oset.union(self.S)),
                    start_with_tail_or_head = True)
               
                if cond_II is False:
                    if self.verbosity > 1:
                        print("Non-optimal due to E = ", E)
                    break

        optimality = (cond_0 or (cond_I and cond_II))
        if self.verbosity > 0:
            print("Optimality = %s with cond_0 = %s, cond_I = %s, cond_II = %s"
                    %  (optimality, cond_0, cond_I, cond_II))
        return optimality

    def _check_validity(self, Z):
        """Checks whether Z is a valid adjustment set.

        Z is valid (generalized adjustment criterion) if it contains no
        forbidden node, i.e., no node of X and no descendant of a node on a
        causal path from X to Y (Y and the mediators), and if Z together
        with the conditions S blocks all non-causal paths from X to Y. Nodes
        of S are not counted as forbidden here (S may contain descendants of
        mediators, see the constructor).
        """

        # A False/None Z means no adjustment set was found (e.g. none exists
        # within the current tau_max). It is not a valid adjustment set.
        if Z is False or Z is None:
            return False

        # In a non-amenable MAG no set is a valid adjustment set: some causal
        # path starts with an invisible edge, i.e. a represented member of the
        # equivalence class carries confounding that no covariate set removes.
        if not getattr(self, "_amenable", True):
            return False

        Z = set(Z)

        # Adjusting for a forbidden node blocks a causal path or opens a
        # path through a descendant of Y or of a mediator. (Without a causal
        # path from X to Y there are no nodes on causal paths and hence no
        # forbidden nodes in the sense of the criterion.)
        if (not self.no_causal_path
                and len((Z - self.S).intersection(self.forbidden_nodes)) > 0):
            return False

        # The effect is estimated given the conditions S, so the non-causal
        # paths have to be blocked by Z and S together
        # causal_children = list(self.M.union(self.Y))
        backdoor_path = self._check_path(#graph=self.graph, 
            start=list(self.X), end=list(self.Y), 
                            conditions=list(Z.union(self.S)), 
                            # causal_children=causal_children,
                            path_type = 'non_causal')

        if backdoor_path:
            return False
        else:
            return True
    
    def _get_adjust_set(self, 
        minimize=False,
        ):
        """Returns Adjust-set.
        
        See van der Zander, B.; Liśkiewicz, M. & Textor, J.
        Separators and adjustment sets in causal graphs: Complete 
        criteria and an algorithmic framework 
        Artificial Intelligence, Elsevier, 2019, 270, 1-40

        """
        # In a non-amenable MAG no valid adjustment set exists (some proper
        # possibly-directed path from X to Y starts with an invisible edge).
        if not getattr(self, "_amenable", True):
            return False


        vancs = self.vancs.copy()

        if minimize:
            # Get removable nodes by computing minimal valid set from Z
            if minimize == 'keep_parentsYM':
                minimize_nodes = vancs - self._get_all_parents(list(self.Y.union(self.M)))

            else:
                minimize_nodes = vancs

            # Zprime2 = Zprime
            # First remove all nodes that have no unique path to X given Oset
            for node in minimize_nodes:
                # path = self.oracle.check_shortest_path(X=X, Y=[node], 
                #     Z=list(vancs - set([node])), 
                #     max_lag=None, 
                #     starts_with=None, #'arrowhead', 
                #     forbidden_nodes=None, #list(Zprime - set([node])), 
                #     return_path=False)
                path = self._check_path(#graph=self.graph, 
                    start=self.X, end=[node], 
                    conditions=list(vancs - set([node])), 
                     )
  
                if path is False:
                    vancs = vancs - set([node])

            if minimize == 'keep_parentsYM':
                minimize_nodes = vancs - self._get_all_parents(list(self.Y.union(self.M)))
            else:
                minimize_nodes = vancs

            # print(Zprime2) 
            # Next remove all nodes that have no unique path to Y given Oset_min
            # Z = Zprime2
            for node in minimize_nodes:

                path = self._check_path(#graph=self.graph, 
                    start=[node], end=self.Y, 
                    conditions=list(vancs - set([node])) + list(self.X),
                    )

                if path is False:
                   vancs = vancs - set([node])  

        if self._check_validity(list(vancs)) is False:
            return False
        else:
            return list(vancs)


    def _get_all_valid_adjustment_sets(self, 
        check_one_set_exists=False, yield_index=None):
        """Constructs all valid adjustment sets or just checks whether one exists.
        
        See van der Zander, B.; Liśkiewicz, M. & Textor, J.
        Separators and adjustment sets in causal graphs: Complete 
        criteria and an algorithmic framework 
        Artificial Intelligence, Elsevier, 2019, 270, 1-40

        """

        cond_set = set(self.S)
        all_vars = [(i, -tau) for i in range(self.N)
                    for tau in range(0, self.tau_max + 1)]

        all_vars_set = set(all_vars) - self.forbidden_nodes


        def find_sep(I, R):
            Rprime = R - self.X - self.Y
            # Ancestors suffice: the supported graphs have no undirected
            # ('---') links, for which anteriors would be needed.
            # print(I)
            XYI = list(self.X.union(self.Y).union(I))
            # print(XYI)
            ancs = self._get_ancestors(list(XYI))
            Z = ancs.intersection(Rprime)
            if self._check_validity(Z) is False:
                return False
            else:
                return Z


        def list_sep(I, R):
            # print(find_sep(X, Y, I, R))
            if find_sep(I, R) is not False:
                # print(I,R)
                if I == R: 
                    # print('--->', I)
                    yield I
                else:
                    # Pick arbitrary node from R-I
                    RminusI = list(R - I)
                    # print(R, I, RminusI)
                    v = RminusI[0]
                    # print("here ", X, Y, I.union(set([v])), R)
                    yield from list_sep(I.union(set([v])), R)
                    yield from list_sep(I, R - set([v]))

        # print("all ", X, Y, cond_set, all_vars_set)
        all_sets = []
        I = cond_set
        R = all_vars_set
        for index, valid_set in enumerate(list_sep(I, R)):
            # print(valid_set)
            all_sets.append(list(valid_set))
            if check_one_set_exists and index > 0:
                break

            if yield_index is not None and index == yield_index:
                return valid_set

        if yield_index is not None:
            return None

        if check_one_set_exists:
            if len(all_sets) == 1:
                return True
            else:
                return False

        return all_sets


    def fit_total_effect(self,
        dataframe, 
        estimator,
        adjustment_set='optimal',
        conditional_estimator=None,  
        data_transform=None,
        mask_type=None,
        ignore_identifiability=False,
        ):
        """Returns a fitted model for the total causal effect of X on Y 
           conditional on S.

        Parameters
        ----------
        dataframe : data object
            Tigramite dataframe object. It must have the attributes dataframe.values
            yielding a numpy array of shape (observations T, variables N) and
            optionally a mask of the same shape and a missing values flag.
        estimator : sklearn model object
            For example, sklearn.linear_model.LinearRegression() for a linear
            regression model.
        adjustment_set : str or list of tuples
            If 'optimal' the Oset is used, if 'minimized_optimal' the minimized Oset,
            and if 'colliders_minimized_optimal', the colliders-minimized Oset.
            If a list of tuples is passed, this set is used.
        conditional_estimator : sklearn model object, optional (default: None)
            Used to fit conditional causal effects in nested regression. 
            If None, the same model as for estimator is used.
        data_transform : sklearn preprocessing object, optional (default: None)
            Used to transform data prior to fitting. For example,
            sklearn.preprocessing.StandardScaler for simple standardization. The
            fitted parameters are stored.
        mask_type : {None, 'y','x','z','xy','xz','yz','xyz'}
            Masking mode: Indicators for which variables in the dependence
            measure I(X; Y | Z) the samples should be masked. If None, the mask
            is not used. Explained in the tutorial on masking and missing values.
        ignore_identifiability : bool
            Only applies to adjustment sets supplied by user. Ignores if that 
            set leads to a non-identifiable effect.
        """

        # Stored also without a causal path: predict_total_effect needs it
        # for the (vectorized) dimensions of X, Y and S
        self.dataframe = dataframe
        _check_component_overlaps(dataframe, self.listX, self.listY,
                                  conditions=self.listS)

        if self.no_causal_path:
            if self.verbosity > 0:
                print("No causal path from X to Y exists.")
            # E[Y | do(X=x)] does not depend on x: it is E[Y], or E[Y | S=s]
            # with conditions S, estimated on the samples of a fit
            self._fit_no_causal_path(dataframe, estimator,
                                     conditional_estimator, data_transform,
                                     mask_type)
            return self

        self.conditional_estimator = conditional_estimator

        # if self.dataframe.has_vector_data:
        #     raise ValueError("vector_vars in DataFrame cannot be used together with CausalEffects!"
        #                      " You can estimate vector-valued effects by using multivariate X, Y, S."
        #                      " Note, however, that this requires assuming a graph at the level "
        #                      "of the components of X, Y, S, ...")

        if self.N != self.dataframe.N:
            raise ValueError("Dataset dimensions inconsistent with number of variables in graph.")

        if adjustment_set == 'optimal':
            # Check optimality and use either optimal or colliders_only set
            adjustment_set = self.get_optimal_set()
        elif adjustment_set == 'colliders_minimized_optimal':
            adjustment_set = self.get_optimal_set(minimize='colliders_only')
        elif adjustment_set == 'minimized_optimal':
            adjustment_set = self.get_optimal_set(minimize=True)
        else:
            if ignore_identifiability is False and self._check_validity(adjustment_set) is False:
                raise ValueError("Chosen adjustment_set is not valid.")

        if adjustment_set is False:
            raise ValueError("Causal effect not identifiable via adjustment.")

        self.adjustment_set = adjustment_set

        # Fit model of Y on X and Z (and conditions)
        # Build the model
        self.model = Models(
                        dataframe=dataframe,
                        model=estimator,
                        conditional_model=conditional_estimator,
                        data_transform=data_transform,
                        mask_type=mask_type,
                        verbosity=self.verbosity)      

        self.model.get_general_fitted_model(
                Y=self.listY, X=self.listX, Z=list(self.adjustment_set),
                conditions=self.listS,
                tau_max=self.tau_max,
                cut_off='tau_max',
                return_data=False)

        return self

    def predict_total_effect(self, 
        intervention_data, 
        conditions_data=None,
        pred_params=None,
        return_further_pred_results=False,
        aggregation_func=np.mean,
        transform_interventions_and_prediction=False,
        intervention_type='hard',
        ):
        """Predict effect of intervention with fitted model.

        Uses the model.predict() function of the sklearn model.

        Parameters
        ----------
        intervention_data : numpy array
            Numpy array of shape (n_interventions, len(X)) that contains the
            do(X) values. With vector_vars in the dataframe, len(X) counts the
            components: one column per component, nodes in the order of X and
            components in the order of dataframe.vector_vars. A vector-valued
            X and several nodes in X can be combined. get_intervention_layout
            lists the columns; build_intervention_data builds the array from
            a dictionary {node: values}.
        conditions_data : numpy array, optional
            Numpy array of shape (n_interventions, len(S)) that contains the
            S=s values. With vector_vars, len(S) counts the components as for
            X (get_intervention_layout and build_intervention_data with
            nodes='S').
        pred_params : dict, optional
            Optional parameters passed on to sklearn prediction function.
        return_further_pred_results : bool, optional (default: False)
            In case the predictor class returns more than just the expected value,
            the entire results can be returned.
        aggregation_func : callable
            Callable applied to output of 'predict'. Default is 'np.mean'.
        transform_interventions_and_prediction : bool (default: False)
            Whether to perform the inverse data_transform on prediction results.
        intervention_type : {'hard', 'soft'}
            Specify whether intervention is 'hard' (set value) or 'soft' 
            (add value to observed data).
        
        Returns
        -------
        Results from prediction: an array of shape (n_interventions,) if Y
        has a single component, else (n_interventions, len(Y)), with len(Y)
        the number of components of Y.
        If return_further_pred_results = True, then a tuple is returned.
        """

        def get_vectorized_length(W):
            return sum([len(self.dataframe.vector_vars[w[0]]) for w in W])

        # lenX = len(self.listX)
        # lenS = len(self.listS)

        lenX = get_vectorized_length(self.listX)
        lenS = get_vectorized_length(self.listS)

        if intervention_data.shape[1] != lenX:
            raise ValueError("intervention_data.shape[1] must be len(X).")

        if intervention_type not in {'hard', 'soft'}:
            raise ValueError("intervention_type must be 'hard' or 'soft'.")

        if conditions_data is not None and lenS > 0:
            if conditions_data.shape[1] != lenS:
                raise ValueError("conditions_data.shape[1] must be len(S).")
            if conditions_data.shape[0] != intervention_data.shape[0]:
                raise ValueError("conditions_data.shape[0] must match intervention_data.shape[0].")
        elif conditions_data is not None and lenS == 0:
            raise ValueError("conditions_data specified, but S=None or empty.")
        elif conditions_data is None and lenS > 0:
            raise ValueError("S specified, but conditions_data is None.")


        if self.no_causal_path:
            if self.verbosity > 0:
                print("No causal path from X to Y exists.")
            # Same shape as the fitted prediction: 1-D for a single target
            pred = self._predict_no_causal_path(
                len(intervention_data), conditions_data,
                transform_interventions_and_prediction)
            return pred.ravel() if pred.shape[1] == 1 else pred

        effect = self.model.get_general_prediction(
            intervention_data=intervention_data,
            conditions_data=conditions_data,
            pred_params=pred_params,
            return_further_pred_results=return_further_pred_results,
            transform_interventions_and_prediction=transform_interventions_and_prediction,
            aggregation_func=aggregation_func,
            intervention_type=intervention_type,) 

        return effect

    def _observed_xys(self, dataframe, mask_type):
        """Arrays of shape (samples, components) of X, Y and S on the samples
        of a fit (cut_off 'tau_max', as the fitted models)."""
        array, xyz, _ = dataframe.construct_array(
            X=self.listX, Y=self.listY, Z=self.listS, tau_max=self.tau_max,
            mask_type=mask_type, cut_off='tau_max', remove_overlaps=True,
            verbosity=self.verbosity)
        return array[xyz == 0].T, array[xyz == 1].T, array[xyz == 2].T

    def _fit_no_causal_path(self, dataframe, estimator, conditional_estimator,
                            data_transform, mask_type, use_conditions=True):
        """Fit E[Y] (or E[Y | S=s]) for predictions without a causal path from
        X to Y. A data_transform is applied as in Models: predictions are in
        transformed units unless transform_interventions_and_prediction."""
        _, y_arr, s_arr = self._observed_xys(dataframe, mask_type)
        if not use_conditions:
            s_arr = s_arr[:, :0]
        fit = {'y_transform': None, 's_transform': None}
        if data_transform is not None:
            fit['y_transform'] = deepcopy(data_transform).fit(y_arr)
            y_arr = fit['y_transform'].transform(y_arr)
            if s_arr.shape[1] > 0:
                fit['s_transform'] = deepcopy(data_transform).fit(s_arr)
                s_arr = fit['s_transform'].transform(s_arr)
        if s_arr.shape[1] > 0:
            model = deepcopy(conditional_estimator if conditional_estimator
                             is not None else estimator)
            model.fit(s_arr, y_arr if y_arr.shape[1] > 1 else y_arr.ravel())
            fit['model'] = model
        else:
            fit['mean'] = y_arr.mean(axis=0)
        self._no_path_fit = fit

    def _predict_no_causal_path(self, n_interventions, conditions_data=None,
                                transform=False):
        """Predictions of shape (n_interventions, len(Y)) without a causal
        path: E[Y], or E[Y | S=s] for the rows of conditions_data."""
        fit = getattr(self, '_no_path_fit', None)
        if fit is None:
            raise ValueError("Model not yet fitted.")
        if 'model' in fit:
            cond = np.asarray(conditions_data, dtype=float)
            if transform and fit['s_transform'] is not None:
                cond = fit['s_transform'].transform(cond)
            pred = np.asarray(fit['model'].predict(cond), dtype=float)
            pred = pred.reshape(n_interventions, -1)
        else:
            pred = np.tile(fit['mean'], (n_interventions, 1))
        if transform and fit['y_transform'] is not None:
            pred = fit['y_transform'].inverse_transform(pred)
        return pred

    def fit_wright_effect(self,
        dataframe, 
        mediation=None,
        method='parents',
        links_coeffs=None,  
        data_transform=None,
        mask_type=None,
        ):
        """Returns a fitted model for the total or mediated causal effect of X on Y 
           potentially through mediator variables.

        X can be multivariate in two ways, also together: a node of X can be
        a vector-valued variable (vector_vars in the dataframe), and X can
        have several nodes. The effect is linear, so conditions S do not
        change it and are not used.

        Parameters
        ----------
        dataframe : data object
            Tigramite dataframe object. It must have the attributes dataframe.values
            yielding a numpy array of shape (observations T, variables N) and
            optionally a mask of the same shape and a missing values flag.
        mediation : None, 'direct', or list of tuples
            If None, total effect is estimated, if 'direct' then only the direct effect is estimated,
            else only those causal paths are considered that pass at least through one of these mediator nodes.
        method : {'parents', 'links_coeffs', 'optimal'}
            Method to use for estimating Wright's path coefficients. If 'optimal', 
            the Oset is used, if 'links_coeffs', the coefficients in links_coeffs are used,
            if 'parents', the parents are used (only valid for DAGs).
        links_coeffs : dict
            Only used if method = 'links_coeffs'.
            Dictionary of format: {0:[((i, -tau), coeff, func),...], 1:[...],
            ...} for all variables where i must be in [0..N-1] and tau >= 0 with
            number of variables N, as in the links of
            toymodels.structural_causal_processes (func is ignored). coeff must
            be a float, or for vector_vars an array of shape (d_j, d_i) with
            the numbers of components d_j of variable j and d_i of variable i
            (also a float times the identity must be given as an array).
            Other shapes raise a ValueError.
        data_transform : None
            Not implemented for Wright estimator. Complicated for missing samples.
        mask_type : {None, 'y','x','z','xy','xz','yz','xyz'}
            Masking mode: Indicators for which variables in the dependence
            measure I(X; Y | Z) the samples should be masked. If None, the mask
            is not used. Explained in the tutorial on masking and missing values.

        Notes
        -----
        Wright's method multiplies the coefficients of the directed links
        along the causal paths, so a link must be a direct causal mechanism:
        the graph must be a DAG or an ADMG. In a MAG a link X --> Y only
        means that X is an ancestor of Y, and MAG graph types raise a
        ValueError; use ``fit_total_effect`` (adjustment) instead.
        """
        if 'mag' in self.graph_type:
            raise ValueError(
                "Wright's method needs a DAG or ADMG, in which a link is a "
                "direct causal mechanism; graph_type=%r is a MAG, in which a "
                "link only says that X is an ancestor of Y. Use "
                "fit_total_effect (adjustment) instead." % self.graph_type)

        # Stored also without a causal path: predict_wright_effect needs it
        # for the (vectorized) dimensions of X and Y
        self.dataframe = dataframe
        _check_component_overlaps(dataframe, self.listX, self.listY,
                                  conditions=self.listS)

        if data_transform is not None:
            raise ValueError("data_transform not implemented for Wright estimator."
                             " You can preprocess data yourself beforehand.")

        if self.no_causal_path:
            if self.verbosity > 0:
                print("No causal path from X to Y exists.")
            # E[Y | do(X=x)] = E[Y] for every x
            self._fit_no_causal_path(self.dataframe, None, None, None,
                                     mask_type, use_conditions=False)
            return self

        import sklearn.linear_model

        # Wright's method now supports vector-valued variables (vector_vars).
        # Each macro node (j, tau) expands to a contiguous block of micro
        # components self.dataframe.vector_vars[j] (each a (component_var,
        # component_lag) pair). A "path coefficient" coeffs[(j,tauj)][(i,taui)]
        # then becomes a Jacobian *block* of shape (d_j, d_i) rather than a
        # scalar, and the per-path product becomes a chain of matrix products.
        # The within-block dynamics are NOT identified by the macro path graph;
        # they are absorbed into the linear regression of each macro node on its
        # macro parents. The macro graph must be a DAG for method='parents'.
        self._wright_vector = self.dataframe.has_vector_data

        def _block_dim(node):
            # Number of micro components of a macro node (j, tau).
            return len(self.dataframe.vector_vars[node[0]])

        def _vectorize_nodes(nodes):
            # Mirror DataFrame.construct_array's vectorize()+dedup so we can map
            # predictor columns back to the macro parent that produced them.
            from collections import OrderedDict
            out = []
            for (var, lag) in nodes:
                for (cvar, clag) in self.dataframe.vector_vars[var]:
                    out.append((cvar, clag + lag))
            return list(OrderedDict.fromkeys(out))

        def _parent_column_blocks(parents):
            # Returns {parent: list_of_column_indices} into the predictor array
            # that get_general_fitted_model builds for X=parents, Z=[]/extraZ=[].
            # Components are laid out in vectorized(parents) order after dedup,
            # which is exactly the predictor (xyz==0) column order.
            vectorized = _vectorize_nodes(parents)
            col_of = {comp: k for k, comp in enumerate(vectorized)}
            blocks = {}
            for (var, lag) in parents:
                cols = []
                for (cvar, clag) in self.dataframe.vector_vars[var]:
                    cols.append(col_of[(cvar, clag + lag)])
                blocks[(var, lag)] = cols
            return blocks

        estimator = sklearn.linear_model.LinearRegression()

        # Fit model of Y on X and Z (and conditions)
        # Build the model
        self.model = Models(
                        dataframe=dataframe,
                        model=estimator,
                        data_transform=None, #data_transform,
                        mask_type=mask_type,
                        verbosity=self.verbosity)

        mediators = self.M  # self.get_mediators(start=self.X, end=self.Y)

        if mediation == 'direct':
            causal_paths = {}         
            for w in self.X:
                causal_paths[w] = {}
                for z in self.Y:
                    if w in self._get_parents(z):
                        causal_paths[w][z] = [[w, z]]
                    else:
                        causal_paths[w][z] = []
        else:
            causal_paths = self._get_causal_paths(source_nodes=self.X, 
                target_nodes=self.Y, mediators=mediators, 
                mediated_through=mediation, proper_paths=True)

        if method == 'links_coeffs':
            coeffs = {}
            max_lag = 0
            for medy in [med for med in mediators] + [y for y in self.listY]:
                coeffs[medy] = {}
                j, tauj = medy
                for ipar, par_coeff in enumerate(links_coeffs[medy[0]]):
                    par, coeff, _ = par_coeff
                    i, taui = par
                    taui_shifted = taui + tauj
                    max_lag = max(abs(par[1]), max_lag)
                    # For vector_vars, coeff must be a (d_medy, d_par) array;
                    # for scalar variables a float, coerced to a 1x1 block so
                    # the downstream matrix-chain product is uniform. Other
                    # shapes would be broadcast silently, so they are refused.
                    coeff = np.asarray(coeff, dtype=float)
                    shape = (len(dataframe.vector_vars[j]),
                             len(dataframe.vector_vars[i]))
                    if coeff.shape != shape and not (
                            coeff.size == 1 and shape == (1, 1)):
                        raise ValueError(
                            "links_coeffs: the coefficient of the link "
                            "(%d, %d) --> %d must be %s, got shape %s."
                            % (i, taui, j,
                               'a float' if shape == (1, 1) else
                               'an array of shape (d_%d, d_%d) = %s (the '
                               'numbers of components of the variables)'
                               % (j, i, shape), coeff.shape))
                    coeffs[medy][(i, taui_shifted)] = np.atleast_2d(coeff)

            self.model.tau_max = max_lag
            # print(coeffs)

        elif method == 'optimal':
            # all_parents = {}
            coeffs = {}
            for medy in [med for med in mediators] + [y for y in self.listY]:
                coeffs[medy] = {}
                mediator_parents = self._get_all_parents([medy]).intersection(mediators.union(self.X).union(self.Y)) - set([medy])
                all_parents = self._get_all_parents([medy]) - set([medy])
                for par in mediator_parents:
                    Sprime = set(all_parents) - set([par, medy])
                    causal_effects = CausalEffects(graph=self.graph, 
                                        X=[par], Y=[medy], S=Sprime,
                                        graph_type=self.graph_type,
                                        check_SM_overlap=False,
                                        )
                    oset = causal_effects.get_optimal_set()
                    # print(medy, par, list(set(all_parents)), oset)
                    if oset is False:
                        raise ValueError("Not identifiable via Wright's method.")
                    fit_res = self.model.get_general_fitted_model(
                        Y=[medy], X=[par], Z=oset,
                        tau_max=self.tau_max,
                        cut_off='tau_max',
                        return_data=False)
                    # Predictor columns are vectorize([par]) followed by
                    # vectorize(oset); the par block is the leading d_par columns.
                    coef = np.atleast_2d(fit_res['model'].coef_)  # (d_medy, d_pred)
                    d_par = _block_dim(par)
                    coeffs[medy][par] = coef[:, :d_par]

        elif method == 'parents':
            coeffs = {}
            for medy in [med for med in mediators] + [y for y in self.listY]:
                coeffs[medy] = {}
                # mediator_parents = self._get_all_parents([medy]).intersection(mediators.union(self.X)) - set([medy])
                all_parents = self._get_all_parents([medy]) - set([medy])
                if 'dag' not in self.graph_type:
                    spouses = self._get_all_spouses([medy]) - set([medy])
                    if len(spouses) != 0:
                        raise ValueError("method == 'parents' only possible for "
                                         "causal paths without adjacent bi-directed links!")

                # print(j, all_parents[j])
                # if len(all_parents[j]) > 0:
                # print(medy, list(all_parents))
                fit_res = self.model.get_general_fitted_model(
                    Y=[medy], X=list(all_parents), Z=[],
                    conditions=None,
                    tau_max=self.tau_max,
                    cut_off='tau_max',
                    return_data=False)

                coef = np.atleast_2d(fit_res['model'].coef_)  # (d_medy, total_pred)
                col_blocks = _parent_column_blocks(list(all_parents))
                for par in list(all_parents):
                    cols = col_blocks[par]
                    coeffs[medy][par] = coef[:, cols]  # (d_medy, d_par)

        else:
            raise ValueError("method must be 'optimal', 'links_coeffs', or 'parents'.")
        
        # Effect is sum over products over all path coefficients
        # from x in X to y in Y. With vector_vars each factor coeffs[(j,tauj)][(i,taui)]
        # is a (d_j, d_i) = (downstream, upstream) block; composing along the path
        # x -> ... -> y yields a (d_y, d_x) block via left-multiplication, since the
        # path is walked upstream->downstream. Scalars are 1x1 blocks, so the same
        # code reproduces the original scalar behaviour exactly.
        effect = {}
        for (x, y) in itertools.product(self.listX, self.listY):
            d_x = _block_dim(x)
            d_y = _block_dim(y)
            effect[(x, y)] = np.zeros((d_y, d_x))
            for causal_path in causal_paths[x][y]:
                effect_here = None
                for index, node in enumerate(causal_path[:-1]):
                    i, taui = node
                    j, tauj = causal_path[index + 1]
                    M = np.atleast_2d(coeffs[(j, tauj)][(i, taui)])  # (d_j, d_i)
                    effect_here = M if effect_here is None else M @ effect_here

                effect[(x, y)] = effect[(x, y)] + effect_here
               
        # Make fitted coefficients available as attribute
        self.coeffs = coeffs

        # Modify and overwrite variables in self.model
        self.model.Y = self.listY
        self.model.X = self.listX  
        self.model.Z = []
        self.model.conditions = [] 
        self.model.cut_off = 'tau_max' # 'max_lag_or_tau_max'

        class dummy_fit_class():
            def __init__(self, y_here, listX_here, effect_here, mean_x,
                         mean_y):
                # coeff_array maps stacked micro-X (sum_x d_x) to micro-Y (d_y).
                # effect_here[(x, y)] is a (d_y, d_x) block; we stack its
                # transpose (d_x, d_y) over x so that X_micro @ coeff_array
                # gives the d_y-dimensional prediction. For scalar variables
                # every d == 1 and this reduces to the original (len(X), 1) array.
                blocks = [np.atleast_2d(effect_here[(x, y_here)]).T
                          for x in listX_here]  # each (d_x, d_y)
                self.coeff_array = np.vstack(blocks)  # (sum_x d_x, d_y)
                # Intercept as for adjustment: the prediction at the mean of
                # X is the mean of Y, i.e. E[Y | do(x)] = E[Y] + B (x - E[X])
                self.intercept = mean_y - mean_x @ self.coeff_array
            def predict(self, X):
                return (np.dot(X, self.coeff_array) + self.intercept).squeeze()

        # Means of X and Y on the samples of a fit, for the intercept
        x_obs, y_obs, _ = self._observed_xys(self.dataframe, mask_type)
        mean_x = x_obs.mean(axis=0)
        mean_y_all = y_obs.mean(axis=0)
        y_offsets = np.cumsum([0] + [_block_dim(y) for y in self.listY])

        fit_results = {}
        for iy, y in enumerate(self.listY):
            fit_results[y] = {}
            fit_results[y]['model'] = dummy_fit_class(
                y, self.listX, effect, mean_x,
                mean_y_all[y_offsets[iy]:y_offsets[iy + 1]])
            fit_results[y]['data_transform'] = deepcopy(data_transform)

        # self.effect = effect
        self.model.fit_results = fit_results
        return self
 
    def predict_wright_effect(self, 
        intervention_data, 
        pred_params=None,
        ):
        """Predict the effect of an intervention with the fitted Wright model.

        Returns E[Y | do(X=x)] = E[Y] + B (x - E[X]), with B the effect
        estimated from the path coefficients and the means estimated on the
        samples of the fit, as for adjustment (intercept). The effect of a
        change of x is the difference of two predictions. Without a causal
        path from X to Y the prediction is E[Y].

        Parameters
        ----------
        intervention_data : numpy array
            Numpy array of shape (n_interventions, len(X)) that contains the
            do(X) values. With vector_vars in the dataframe, len(X) counts the
            components: one column per component, nodes in the order of X and
            components in the order of dataframe.vector_vars.
            get_intervention_layout lists the columns; build_intervention_data
            builds the array from a dictionary {node: values}.
        pred_params : dict, optional
            Optional parameters passed on to sklearn prediction function.

        Returns
        -------
        Results from prediction: an array of shape (n_interventions, len(Y))
            for scalar variables. If vector_vars are used, the shape is
            (n_interventions, sum_y d_y), with the micro components of each
            macro target Y concatenated in self.listY order (and within each
            target in dataframe.vector_vars order).
        """

        def _block_dim(node):
            return len(self.dataframe.vector_vars[node[0]])

        # Micro (component) dimensions; for scalar variables these all equal 1
        # and the logic below reduces exactly to the original implementation.
        x_dims = [_block_dim(x) for x in self.listX]
        y_dims = [_block_dim(y) for y in self.listY]
        lenX = sum(x_dims)
        lenY = sum(y_dims)
        y_offsets = np.cumsum([0] + y_dims)

        if intervention_data.shape[1] != lenX:
            raise ValueError("intervention_data.shape[1] must be the total "
                             "(vectorized) dimension of X, i.e. %d." % lenX)

        if self.no_causal_path:
            if self.verbosity > 0:
                print("No causal path from X to Y exists.")
            return self._predict_no_causal_path(len(intervention_data))

        n_interventions, _ = intervention_data.shape

        predicted_array = np.zeros((n_interventions, lenY))
        for iy, y in enumerate(self.listY):
            # Print message
            if self.verbosity > 1:
                print("\n## Predicting target %s" % str(y))
                if pred_params is not None:
                    for key in list(pred_params):
                        print("%s = %s" % (key, pred_params[key]))
            # Default value for pred_params
            if pred_params is None:
                pred_params = {}
            # Check this is a valid target
            if y not in self.model.fit_results:
                raise ValueError("y = %s not yet fitted" % str(y))

            y0, y1 = y_offsets[iy], y_offsets[iy + 1]

            # Now iterate through interventions (and potentially S)
            for index, dox_vals in enumerate(intervention_data):
                # Construct XZS-array over the full (vectorized) X dimension
                predictor_array = dox_vals.reshape(1, lenX)

                predicted_vals = self.model.fit_results[y]['model'].predict(
                    X=predictor_array, **pred_params)
                predicted_vals = np.atleast_1d(np.asarray(predicted_vals))
                # predicted_vals has the d_y micro components of this target;
                # write them into the corresponding output columns.
                predicted_array[index, y0:y1] = predicted_vals.reshape(-1)[:y1 - y0]

        return predicted_array


    def fit_bootstrap_of(self, method, method_args, 
                        boot_samples=100,
                        boot_blocklength=1,
                        seed=None):
        """Runs chosen method on bootstrap samples drawn from DataFrame.
        
        Bootstraps for tau=0 are drawn from [max_lag, ..., T] and all lagged
        variables constructed in DataFrame.construct_array are consistently
        shifted with respect to this bootstrap sample to ensure that lagged
        relations in the bootstrap sample are preserved.

        This function fits the models, predict_bootstrap_of can then be used
        to get confidence intervals for the effect of interventions.

        Parameters
        ----------
        method : str
            Chosen method among valid functions in this class.
        method_args : dict
            Arguments passed to method.
        boot_samples : int
            Number of bootstrap samples to draw.
        boot_blocklength : int, optional (default: 1)
            Block length for block-bootstrap.
        seed : int, optional(default = None)
            Seed for RandomState (default_rng)
        """

        # if dataframe.analysis_mode != 'single':
        #     raise ValueError("CausalEffects class currently only supports single "
        #                      "datasets.")

        valid_methods = ['fit_total_effect',
                         'fit_wright_effect',
                          ]

        if method not in valid_methods:
            raise ValueError("method must be one of %s" % str(valid_methods))

        # First call the method on the original dataframe 
        # to make available adjustment set etc
        getattr(self, method)(**method_args)

        # There is no fitted model if no causal path from X to Y exists
        self.original_model = deepcopy(getattr(self, 'model', None))

        if self.verbosity > 0:
            print("\n##\n## Running Bootstrap of %s " % method +
                  "\n##\n" +
                  "\nboot_samples = %s \n" % boot_samples +
                  "\nboot_blocklength = %s \n" % boot_blocklength
                  )

        method_args_bootstrap = deepcopy(method_args)
        self.bootstrap_results = {}

        for b in range(boot_samples):
            # # Replace dataframe in method args by bootstrapped dataframe
            # method_args_bootstrap['dataframe'].bootstrap = boot_draw
            if seed is None:
                random_state = np.random.default_rng(None)
            else:
                random_state = np.random.default_rng(seed*boot_samples + b)

            method_args_bootstrap['dataframe'].bootstrap = {'boot_blocklength':boot_blocklength,
                                                            'random_state':random_state}

            # Call method and save fitted model
            getattr(self, method)(**method_args_bootstrap)
            self.bootstrap_results[b] = deepcopy(getattr(self, 'model', None))

        # Reset model
        self.model = self.original_model

        return self


    def predict_bootstrap_of(self, method, method_args, 
                        conf_lev=0.9,
                        return_individual_bootstrap_results=False):
        """Predicts with fitted bootstraps.

        To be used after fitting with fit_bootstrap_of. Only uses the 
        expected values of the predict function, not potential other output.

        Parameters
        ----------
        method : str
            Chosen method among valid functions in this class.
        method_args : dict
            Arguments passed to method.
        conf_lev : float, optional (default: 0.9)
            Two-sided confidence interval.
        return_individual_bootstrap_results : bool
            Returns the individual bootstrap predictions.

        Returns
        -------
        confidence_intervals : numpy array
        """

        valid_methods = ['predict_total_effect',
                         'predict_wright_effect',
                          ]

        if method not in valid_methods:
            raise ValueError("method must be one of %s" % str(valid_methods))

        # def get_vectorized_length(W):
        #     return sum([len(self.dataframe.vector_vars[w[0]]) for w in W])


        n_interventions, _ = method_args['intervention_data'].shape

        boot_samples = len(self.bootstrap_results)
        # bootstrap_predicted_array = np.zeros((boot_samples, n_interventions, lenY))
        
        for b in range(boot_samples): #self.bootstrap_results.keys():
            self.model = self.bootstrap_results[b]
            boot_effect = getattr(self, method)(**method_args)

            if isinstance(boot_effect, tuple):
                boot_effect = boot_effect[0]
            
            if b == 0:
                bootstrap_predicted_array = np.zeros((boot_samples, ) + boot_effect.shape, 
                                            dtype=boot_effect.dtype)
            bootstrap_predicted_array[b] = boot_effect

        # Reset model
        self.model = self.original_model

        # Confidence intervals for val_matrix; interval is two-sided
        c_int = (1. - (1. - conf_lev)/2.)
        confidence_interval = np.percentile(
                bootstrap_predicted_array, axis=0,
                q = [100*(1. - c_int), 100*c_int])   #[:,:,0]

        if return_individual_bootstrap_results:
            return bootstrap_predicted_array, confidence_interval

        return confidence_interval
