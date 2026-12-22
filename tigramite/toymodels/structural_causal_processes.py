"""Tigramite toymodels."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0
from __future__ import print_function
from collections import defaultdict
import copy
import math
import numpy as np
# Re-exported here, where they have always been importable from
from tigramite._link_utils import (  # noqa: F401
    get_minmax_lag as _get_minmax_lag, links_to_graph)
import scipy.sparse
import scipy.sparse.linalg
import itertools

def _generate_noise(covar_matrix, time=1000, use_inverse=False):
    """
    Generate a multivariate normal distribution using correlated innovations.

    Parameters
    ----------
    covar_matrix : array
        Covariance matrix of the random variables
    time : int
        Sample size
    use_inverse : bool, optional
        Negate the off-diagonal elements and invert the covariance matrix
        before use

    Returns
    -------
    noise : array
        Random noise generated according to covar_matrix
    """
    # Pull out the number of nodes from the shape of the covar_matrix
    n_nodes = covar_matrix.shape[0]
    # Make a deep copy for use in the inverse case
    this_covar = covar_matrix
    # Take the negative inverse if needed
    if use_inverse:
        this_covar = copy.deepcopy(covar_matrix)
        this_covar *= -1
        this_covar[np.diag_indices_from(this_covar)] *= -1
        this_covar = np.linalg.inv(this_covar)
    # Return the noise distribution
    return np.random.multivariate_normal(mean=np.zeros(n_nodes),
                                            cov=this_covar,
                                            size=time)

def _check_stability(graph):
    """
    Raises an AssertionError if the input graph corresponds to a non-stationary
    process.

    Parameters
    ----------
    graph : array
        Lagged connectivity matrices. Shape is (n_nodes, n_nodes, max_delay+1)
    """
    # Get the shape from the input graph
    n_nodes, _, period = graph.shape
    # Set the top section as the horizontally stacked matrix of
    # shape (n_nodes, n_nodes * period)
    stability_matrix = \
        scipy.sparse.hstack([scipy.sparse.lil_matrix(graph[:, :, t_slice])
                             for t_slice in range(period)])
    # Extend an identity matrix of shape
    # (n_nodes * (period - 1), n_nodes * (period - 1)) to shape
    # (n_nodes * (period - 1), n_nodes * period) and stack the top section on
    # top to make the stability matrix of shape
    # (n_nodes * period, n_nodes * period)
    stability_matrix = \
        scipy.sparse.vstack([stability_matrix,
                             scipy.sparse.eye(n_nodes * (period - 1),
                                              n_nodes * period)])
    # Check the number of dimensions to see if we can afford to use a dense
    # matrix
    n_eigs = stability_matrix.shape[0]
    if n_eigs <= 25:
        # If it is relatively low in dimensionality, use a dense array
        stability_matrix = stability_matrix.todense()
        eigen_values, _ = scipy.linalg.eig(stability_matrix)
    else:
        # If it is a large dimensionality, convert to a compressed row sorted
        # matrix, as it may be easier for the linear algebra package
        stability_matrix = stability_matrix.tocsr()
        # Get the eigen values of the stability matrix
        eigen_values = scipy.sparse.linalg.eigs(stability_matrix,
                                                k=(n_eigs - 2),
                                                return_eigenvectors=False)
    # Ensure they all have less than one magnitude
    assert np.all(np.abs(eigen_values) < 1.), \
        "Values given by time lagged connectivity matrix corresponds to a "+\
        " non-stationary process!"

def _check_initial_values(initial_values, shape):
    """
    Raises an AssertionError if the input initial values:
        * Are not a numpy array OR
        * Do not have the shape (n_nodes, max_delay+1)

    Parameters
    ----------
    initial_values : array
        Initial values of the process.
    shape : tuple
        Required shape, (n_nodes, max_delay+1).
    """
    # Ensure it is a numpy array
    assert isinstance(initial_values, np.ndarray),\
        "User must provide initial_values as a numpy.ndarray"
    # Check the shape is correct
    assert initial_values.shape == shape,\
        "Initial values must be of shape (n_nodes, max_delay+1)"+\
        "\n current shape : " + str(initial_values.shape)+\
        "\n desired shape : " + str(shape)

def _var_network(graph,
                 add_noise=True,
                 inno_cov=None,
                 invert_inno=False,
                 T=100,
                 initial_values=None):
    """
    Returns a vector-autoregressive process with correlated innovations.

    Useful for testing.

    Example:
        graph=numpy.array([[[0.2,0.,0.],[0.5,0.,0.]],
                           [[0.,0.1,0. ],[0.3,0.,0.]]])

        represents a process

        X_1(t) = 0.2 X_1(t-1) + 0.5 X_2(t-1) + eps_1(t)
        X_2(t) = 0.3 X_2(t-1) + 0.1 X_1(t-2) + eps_2(t)

        with inv_inno_cov being the negative (except for diagonal) inverse
        covariance matrix of (eps_1(t), eps_2(t)) OR inno_cov being
        the covariance. Initial values can also be provided.


    Parameters
    ----------
    graph : array
        Lagged connectivity matrices. Shape is (n_nodes, n_nodes, max_delay+1)
    add_noise : bool, optional (default: True)
        Flag to add random noise or not
    inno_cov : array, optional (default: None)
        Covariance matrix of innovations.
    invert_inno : bool, optional (default : False)
        Flag to negate off-diagonal elements of inno_cov and invert it before
        using it as the covariance matrix of innovations
    T : int, optional (default: 100)
        Sample size.

    initial_values : array, optional (default: None)
        Initial values for each node. Shape is (n_nodes, max_delay+1), i.e. must
        be of shape (graph.shape[1], graph.shape[2]).

    Returns
    -------
    X : array
        Array of realization.
    """

    n_nodes, _, period = graph.shape

    time = T
    # Test stability
    _check_stability(graph)

    # Generate the returned data
    data = np.random.randn(n_nodes, time)
    # Load the initial values
    if initial_values is not None:
        # Check the shape of the initial values
        _check_initial_values(initial_values, data[:, :period].shape)
        # Input the initial values
        data[:, :period] = initial_values

    # Check if we are adding noise
    noise = None
    if add_noise:
        # Use inno_cov if it was provided
        if inno_cov is not None:
            noise = _generate_noise(inno_cov,
                                    time=time,
                                    use_inverse=invert_inno)
        # Otherwise just use uncorrelated random noise
        else:
            noise = np.random.randn(time, n_nodes)

    for a_time in range(period, time):
        data_past = np.repeat(
            data[:, a_time-period:a_time][:, ::-1].reshape(1, n_nodes, period),
            n_nodes, axis=0)
        data[:, a_time] = (data_past*graph).sum(axis=2).sum(axis=1)
        if add_noise:
            data[:, a_time] += noise[a_time]

    return data.transpose()

def _iter_coeffs(parents_neighbors_coeffs):
    """
    Iterator through the current parents_neighbors_coeffs structure.  Mainly to
    save repeated code and make it easier to change this structure.

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format:
        {..., j:[((var1, lag1), coef1), ((var2, lag2), coef2), ...], ...} for
        all variables where vars must be in [0..N-1] and lags <= 0 with number
        of variables N.

    Yields
    -------
    (node_id, parent_id, time_lag, coeff) : tuple
        Tuple defining the relationship between nodes across time
    """
    # Iterate through all defined nodes
    for node_id in list(parents_neighbors_coeffs):
        # Iterate over parent nodes and unpack node and coeff
        for (parent_id, time_lag), coeff in parents_neighbors_coeffs[node_id]:
            # Yield the entry
            yield node_id, parent_id, time_lag, coeff

def _check_parent_neighbor(parents_neighbors_coeffs):
    """
    Checks to ensure input parent-neighbor connectivity input is sane.  This
    means that:
        * all time lags are non-positive
        * all parent nodes are included as nodes themselves
        * all node indexing is contiguous
        * all node indexing starts from zero
    Raises a ValueError if any one of these conditions is not met.

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format:
        {..., j:[((var1, lag1), coef1), ((var2, lag2), coef2), ...], ...} for
        all variables where vars must be in [0..N-1] and lags <= 0 with number
        of variables N.
    """
    # Initialize some lists for checking later
    all_nodes = set()
    all_parents = set()
    # Iterate through variables
    for j in list(parents_neighbors_coeffs):
        # Cache all node ids to ensure they are contiguous
        all_nodes.add(j)
    # Iterate through all nodes
    for j, i, tau, _ in _iter_coeffs(parents_neighbors_coeffs):
        # Check all time lags are equal to or less than zero
        if tau > 0:
            raise ValueError("Lag between parent {} and node {}".format(i, j)+\
                             " is {} > 0, must be <= 0!".format(tau))
        # Cache all parent ids to ensure they are mentioned as node ids
        all_parents.add(i)
    # Check that all nodes are contiguous from zero
    all_nodes_list = sorted(list(all_nodes))
    if all_nodes_list != list(range(len(all_nodes_list))):
        raise ValueError("Node IDs in input dictionary must be contiguous"+\
                         " and start from zero!\n"+\
                         " Found IDs : [" +\
                         ",".join(map(str, all_nodes_list))+ "]")
    # Check that all parent nodes are mentioned as a node ID
    if not all_parents.issubset(all_nodes):
        missing_nodes = sorted(list(all_parents - all_nodes))
        all_parents_list = sorted(list(all_parents))
        raise ValueError("Parent IDs in input dictionary must also be in set"+\
                         " of node IDs."+\
                         "\n Parent IDs "+" ".join(map(str, all_parents_list))+\
                         "\n Node IDs "+" ".join(map(str, all_nodes_list)) +\
                         "\n Missing IDs " + " ".join(map(str, missing_nodes)))

def _check_symmetric_relations(a_matrix):
    """
    Check if the argument matrix is symmetric.  Raise a value error with details
    about the offending elements if it is not.  This is useful for checking the
    instantaneously linked nodes have the same link strength.

    Parameters
    ----------
    a_matrix : 2D numpy array
        Relationships between nodes at tau = 0. Indexed such that first index is
        node and second is parent, i.e. node j with parent i has strength
        a_matrix[j,i]
    """
    # Check it is symmetric
    if not np.allclose(a_matrix, a_matrix.T, rtol=1e-10, atol=1e-10):
        # Store the disagreement elements
        bad_elems = ~np.isclose(a_matrix, a_matrix.T, rtol=1e-10, atol=1e-10)
        bad_idxs = np.argwhere(bad_elems)
        error_message = ""
        for node, parent in bad_idxs:
            # Check that we haven't already printed about this pair
            if bad_elems[node, parent]:
                error_message += \
                    "Parent {:d} of node {:d}".format(parent, node)+\
                    " has coefficient {:f}.\n".format(a_matrix[node, parent])+\
                    "Parent {:d} of node {:d}".format(node, parent)+\
                    " has coefficient {:f}.\n".format(a_matrix[parent, node])
            # Check if we already printed about this one
            bad_elems[node, parent] = False
            bad_elems[parent, node] = False
        raise ValueError("Relationships between nodes at tau=0 are not"+\
                         " symmetric!\n"+error_message)

def _find_max_time_lag_and_node_id(parents_neighbors_coeffs):
    """
    Function to find the maximum time lag in the parent-neighbors-coefficients
    object, as well as the largest node ID

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format:
        {..., j:[((var1, lag1), coef1), ((var2, lag2), coef2), ...], ...} for
        all variables where vars must be in [0..N-1] and lags <= 0 with number
        of variables N.

    Returns
    -------
    (max_time_lag, max_node_id) : tuple
        Tuple of the maximum time lag and maximum node ID
    """
    # Default maximum lag and node ID
    max_time_lag = 0
    max_node_id = len(parents_neighbors_coeffs.keys()) - 1
    # Iterate through the keys in parents_neighbors_coeffs
    for j, _, tau, _ in _iter_coeffs(parents_neighbors_coeffs):
        # Find max lag time
        max_time_lag = max(max_time_lag, abs(tau))
        # Find the max node ID
        # max_node_id = max(max_node_id, j)
    # Return these values
    return max_time_lag, max_node_id

def _get_true_parent_neighbor_dict(parents_neighbors_coeffs):
    """
    Function to return the dictionary of true parent neighbor causal
    connections in time.

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format:
        {..., j:[((var1, lag1), coef1), ((var2, lag2), coef2), ...], ...} for
        all variables where vars must be in [0..N-1] and lags <= 0 with number
        of variables N.

    Returns
    -------
    true_parent_neighbor : dict
        Dictionary of lists of tuples.  The dictionary is keyed by node ID, the
        list stores the tuple values (parent_node_id, time_lag)
    """
    # Initialize the returned dictionary of lists
    true_parents_neighbors = defaultdict(list)
    for j in parents_neighbors_coeffs:
        for link_props in parents_neighbors_coeffs[j]:
            i, tau = link_props[0]
            coeff = link_props[1]
            # Add parent node id and lag if non-zero coeff
            if coeff != 0.:
                true_parents_neighbors[j].append((i, tau))
    # Return the true relations
    return true_parents_neighbors

def _get_covariance_matrix(parents_neighbors_coeffs):
    """
    Determines the covariance matrix for correlated innovations

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format:
        {..., j:[((var1, lag1), coef1), ((var2, lag2), coef2), ...], ...} for
        all variables where vars must be in [0..N-1] and lags <= 0 with number
        of variables N.

    Returns
    -------
    covar_matrix : numpy array
        Covariance matrix implied by the parents_neighbors_coeffs.  Used to
        generate correlated innovations.
    """
    # Get the total number of nodes
    _, max_node_id = \
            _find_max_time_lag_and_node_id(parents_neighbors_coeffs)
    n_nodes = max_node_id + 1
    # Initialize the covariance matrix
    covar_matrix = np.identity(n_nodes)
    # Iterate through all the node connections
    for j, i, tau, coeff in _iter_coeffs(parents_neighbors_coeffs):
        # Add to covar_matrix if node connection is instantaneous
        if tau == 0:
            covar_matrix[j, i] = coeff
    return covar_matrix

def _get_lag_connect_matrix(parents_neighbors_coeffs):
    """
    Generates the lagged connectivity matrix from a parent-neighbor
    connectivity dictionary.  Used to generate the input for _var_network

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format:
        {..., j:[((var1, lag1), coef1), ((var2, lag2), coef2), ...], ...} for
        all variables where vars must be in [0..N-1] and lags <= 0 with number
        of variables N.

    Returns
    -------
    connect_matrix : numpy array
        Lagged connectivity matrix. Shape is (n_nodes, n_nodes, max_delay+1)
    """
    # Get the total number of nodes and time lag
    max_time_lag, max_node_id = \
            _find_max_time_lag_and_node_id(parents_neighbors_coeffs)
    n_nodes = max_node_id + 1
    n_times = max_time_lag + 1
    # Initialize full time graph
    connect_matrix = np.zeros((n_nodes, n_nodes, n_times))
    for j, i, tau, coeff in _iter_coeffs(parents_neighbors_coeffs):
        # If there is a non-zero time lag, add the connection to the matrix
        if tau != 0:
            connect_matrix[j, i, -(tau+1)] = coeff
    # Return the connectivity matrix
    return connect_matrix

def var_process(parents_neighbors_coeffs, T=1000, use='inv_inno_cov',
                verbosity=0, initial_values=None):
    """Returns a vector-autoregressive process with correlated innovations.

    Wrapper around var_network with possibly more user-friendly input options.

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format: {..., j:[((var1, lag1), coef1), ((var2, lag2),
        coef2), ...], ...} for all variables where vars must be in [0..N-1]
        and lags <= 0 with number of variables N. If lag=0, a nonzero value
        in the covariance matrix (or its inverse) is implied. These should be
        the same for (i, j) and (j, i).
    use : str, optional (default: 'inv_inno_cov')
        Specifier, either 'inno_cov' or 'inv_inno_cov'.
        Any other specifier will result in non-correlated noise.
        For debugging, 'no_noise' can also be specified, in which case random
        noise will be disabled.
    T : int, optional (default: 1000)
        Sample size.
    verbosity : int, optional (default: 0)
        Level of verbosity.
    initial_values : array, optional (default: None)
        Initial values for each node. Shape must be (N, max_delay+1)

    Returns
    -------
    data : array-like
        Data generated from this process
    true_parent_neighbor : dict
        Dictionary of lists of tuples.  The dictionary is keyed by node ID, the
        list stores the tuple values (parent_node_id, time_lag)
    """
    # Check the input parents_neighbors_coeffs dictionary for sanity
    _check_parent_neighbor(parents_neighbors_coeffs)
    # Generate the true parent neighbors graph
    true_parents_neighbors = \
        _get_true_parent_neighbor_dict(parents_neighbors_coeffs)
    # Generate the correlated innovations
    innos = _get_covariance_matrix(parents_neighbors_coeffs)
    # Generate the lagged connectivity matrix for _var_network
    connect_matrix = _get_lag_connect_matrix(parents_neighbors_coeffs)
    # Default values as per 'inno_cov'
    add_noise = True
    invert_inno = False
    # Use the correlated innovations
    if use == 'inno_cov':
        if verbosity > 0:
            print("\nInnovation Cov =\n%s" % str(innos))
    # Use the inverted correlated innovations
    elif use == 'inv_inno_cov':
        invert_inno = True
        if verbosity > 0:
            print("\nInverse Innovation Cov =\n%s" % str(innos))
    # Do not use any noise
    elif use == 'no_noise':
        add_noise = False
        if verbosity > 0:
            print("\nInverse Innovation Cov =\n%s" % str(innos))
    # Use decorrelated noise
    else:
        innos = None
    # Ensure the innovation matrix is symmetric if it is used
    if (innos is not None) and add_noise:
        _check_symmetric_relations(innos)
    # Generate the data using _var_network
    data = _var_network(graph=connect_matrix,
                        add_noise=add_noise,
                        inno_cov=innos,
                        invert_inno=invert_inno,
                        T=T,
                        initial_values=initial_values)
    # Return the data
    return data, true_parents_neighbors

class _Graph():
    r"""Helper class to handle graph properties.

    Parameters
    ----------
    vertices : list
        List of nodes.
    """
    def __init__(self,vertices): 
        self.graph = defaultdict(list) 
        self.V = vertices 
  
    def addEdge(self,u,v):
        """Adding edge to graph.

        Parameters
        ----------
        u : int
            Source vertex.
        v : int
            Target vertex.
        """
        self.graph[u].append(v) 
  
    def isCyclicUtil(self, v, visited, recStack): 
        """Utility function to return whether graph is cyclic.

        Parameters
        ----------
        v : int
            Current vertex.
        visited : list of bool
            Visited flags per vertex.
        recStack : list of bool
            Flags of the vertices in the current recursion stack.
        """
        # Mark current node as visited and
        # add to recursion stack 
        visited[v] = True
        recStack[v] = True
  
        # Recur for all neighbours 
        # if any neighbour is visited and in  
        # recStack then graph is cyclic 
        for neighbour in self.graph[v]: 
            if visited[neighbour] == False: 
                if self.isCyclicUtil(neighbour, visited, recStack) == True: 
                    return True
            elif recStack[neighbour] == True: 
                return True
  
        # The node needs to be popped from  
        # recursion stack before function ends 
        recStack[v] = False
        return False
  
    def isCyclic(self):
        """Returns whether graph is cyclic."""
        visited = [False] * self.V 
        recStack = [False] * self.V 
        for node in range(self.V): 
            if visited[node] == False: 
                if self.isCyclicUtil(node,visited,recStack) == True: 
                    return True
        return False
  
    def topologicalSortUtil(self,v,visited,stack):
        """A recursive function used by topologicalSort.

        Parameters
        ----------
        v : int
            Current vertex.
        visited : list of bool
            Visited flags per vertex.
        stack : list
            Stack collecting the vertices in topological order.
        """
        # Mark the current node as visited.
        visited[v] = True

        # Recur for all the vertices adjacent to this vertex
        for i in self.graph[v]:
            if visited[i] == False:
                self.topologicalSortUtil(i,visited,stack)

        # Push current vertex to stack which stores result
        stack.insert(0,v)

    def topologicalSort(self):
        """A sorting function. """
        # Mark all the vertices as not visited 
        visited = [False]*self.V 
        stack =[] 

        # Call the recursive helper function to store Topological 
        # Sort starting from all vertices one by one 
        for i in range(self.V): 
          if visited[i] == False: 
              self.topologicalSortUtil(i, visited,stack) 

        return stack

def structural_causal_process_ensemble(realizations=10, ensemble_seed=None,
                                       node_classification=None, **kwargs):
    """Returns an ensemble of time series generated from a structural causal process.

    This adds an ensemble dimension to the output of structural_causal_process.
    The realizations can share context variables: with ``node_classification``,
    temporal context variables have the same time series in all realizations
    (datasets) and spatial context variables are constant in time but differ
    between realizations, as in the multiple datasets with latent contexts
    of J-PCMCI+ (Günther et al., 2023).

    See docstring of structural_causal_process for details.

    Parameters
    ----------
    realizations : int, optional (default: 10)
        Number of ensemble members (realizations, datasets) to generate.
    ensemble_seed : int, optional (default: None)
        Random seed for entire ensemble.
    node_classification : dict, optional (default: None)
        Dictionary of form {j: node_type} for all variables, with node_type
        one of 'system', 'time_context', 'space_context'. Temporal context
        variables are generated once, from their links among themselves, and
        are the same in all realizations. Spatial context variables are drawn
        once per realization, from their contemporaneous links among
        themselves, and are constant in time. System variables are generated
        in each realization with the context variables as hard interventions.
        Temporal context variables may only have temporal context parents,
        spatial context variables only contemporaneous spatial context
        parents. Noises must then be None or a list of callables; the noise
        of a spatial context variable is called with the number of
        realizations. If None, all variables are system variables.
    ** kwargs :
        Arguments of structural_causal_process.

    Returns
    -------
    data : array-like
        Data generated from this process, shape (M, T, N).
    nonvalid : bool
        Indicates whether data has NaNs or infinities. False does not prove
        that the process is stationary: a process with a unit root or a
        slowly growing one does not overflow within T time steps. For
        stationarity use ``check_stationarity`` (see there for when it
        applies).

    """

    if node_classification is not None:
        return _context_process_ensemble(realizations, ensemble_seed,
                                         node_classification, **kwargs)

    nonvalid = False
    for m in range(realizations):

        # Set ensemble seed
        if ensemble_seed is None:
            seed_here = None
        else:
            seed_here = realizations * ensemble_seed + m

        # Get data
        data, nonvalid_here = structural_causal_process(seed=seed_here, **kwargs)

        # Update non-validity
        if nonvalid_here:
            nonvalid = True

        if m == 0:
            data_ensemble = np.zeros((realizations,) + data.shape, dtype='float32')

        data_ensemble[m] = data

    return data_ensemble, nonvalid


def _sub_links(links, nodes):
    """Links among the given nodes, renumbered to 0, ..., len(nodes)-1."""
    new = {j: k for k, j in enumerate(nodes)}
    return {new[j]: [((new[i], lag), coeff, func)
                     for ((i, lag), coeff, func) in links[j]]
            for j in nodes}


def _context_process_ensemble(realizations, ensemble_seed, node_classification,
                              links, T, noises=None, intervention=None,
                              intervention_type='hard', transient_fraction=0.2):
    """Ensemble with temporal and spatial context variables, see
    structural_causal_process_ensemble."""

    node_types = ('system', 'time_context', 'space_context')
    if set(node_classification) != set(links):
        raise ValueError("node_classification must have the same keys as "
                         "links.")
    if any(t not in node_types for t in node_classification.values()):
        raise ValueError("node_classification values must be in %s."
                         % str(node_types))
    nodes = {t: sorted(j for j in links if node_classification[j] == t)
             for t in node_types}
    for j in nodes['time_context']:
        for ((i, lag), _, _) in links[j]:
            if node_classification[i] != 'time_context':
                raise ValueError("Temporal context variable %d can only have "
                                 "temporal context parents." % j)
    for j in nodes['space_context']:
        for ((i, lag), _, _) in links[j]:
            if node_classification[i] != 'space_context' or lag != 0:
                raise ValueError("Spatial context variable %d can only have "
                                 "contemporaneous spatial context parents."
                                 % j)
    if noises is not None and (isinstance(noises, np.ndarray)
                               or not all(callable(n) for n in noises)):
        raise ValueError("With node_classification, noises must be None or a "
                         "list of callables.")
    if intervention is not None:
        if any(node_classification[j] != 'system' for j in intervention):
            raise ValueError("Only system variables can be intervened on.")
        if isinstance(intervention_type, str):
            intervention_type = {j: intervention_type for j in intervention}

    # Independent seeds for the temporal context, the spatial context and
    # the system variables of every realization
    if isinstance(ensemble_seed, np.random.SeedSequence):
        seed_sequence = ensemble_seed
    else:
        seed_sequence = np.random.SeedSequence(ensemble_seed)
    seeds = [int(child.generate_state(1)[0])
             for child in seed_sequence.spawn(realizations + 2)]

    def _noises(sub_nodes):
        return None if noises is None else [noises[j] for j in sub_nodes]

    nonvalid = False

    # The context variables also act during the transient, so that the
    # returned system variables are in the state that belongs to their
    # contexts from the first time step on. The system is therefore generated
    # for transient + T time steps without a further transient.
    transient = int(math.floor(transient_fraction * T))
    T_total = T + transient

    # Temporal context: one time series for all realizations
    data_time = None
    if len(nodes['time_context']) > 0:
        data_time, nonvalid_here = structural_causal_process(
            _sub_links(links, nodes['time_context']), T=T_total,
            noises=_noises(nodes['time_context']),
            transient_fraction=transient_fraction, seed=seeds[0])
        nonvalid |= nonvalid_here

    # Spatial context: one value per realization
    data_space = None
    if len(nodes['space_context']) > 0:
        data_space, nonvalid_here = structural_causal_process(
            _sub_links(links, nodes['space_context']), T=realizations,
            noises=_noises(nodes['space_context']),
            transient_fraction=0., seed=seeds[1])
        nonvalid |= nonvalid_here

    # Interventions on system variables act on the returned T time steps only
    intervention_here = {}
    types_here = {}
    if intervention is not None:
        for j in intervention:
            values = np.atleast_1d(intervention[j]).astype('float64')
            if len(values) != T:
                raise ValueError("intervention array for j=%s must be of "
                                 "length T = %d" % (j, T))
            intervention_here[j] = np.concatenate(
                [np.full(transient, np.nan), values])
            types_here[j] = intervention_type[j]

    data_ensemble = np.zeros((realizations, T, len(links)), dtype='float32')
    for m in range(realizations):
        # The context variables enter as hard interventions
        for k, j in enumerate(nodes['time_context']):
            intervention_here[j] = data_time[:, k]
            types_here[j] = 'hard'
        for k, j in enumerate(nodes['space_context']):
            intervention_here[j] = np.repeat(data_space[m, k], T_total)
            types_here[j] = 'hard'

        data, nonvalid_here = structural_causal_process(
            links, T=T_total, noises=noises,
            intervention=intervention_here if intervention_here else None,
            intervention_type=types_here,
            transient_fraction=0., seed=seeds[2 + m])
        nonvalid |= nonvalid_here
        data = data[transient:]
        # Without transient the first max_lag time steps are not generated
        # from the links; the contexts are set there, too
        for k, j in enumerate(nodes['time_context']):
            data[:, j] = data_time[transient:, k]
        for k, j in enumerate(nodes['space_context']):
            data[:, j] = data_space[m, k]
        data_ensemble[m] = data

    return data_ensemble, bool(nonvalid)

def structural_causal_process(links, T, noises=None, 
                        intervention=None, intervention_type='hard',
                        transient_fraction=0.2,
                        seed=None):
    """Returns a time series generated from a structural causal process.

    Allows lagged and contemporaneous dependencies and includes the option
    to have intervened variables or particular samples.

    The interventional data is in particular useful for generating ground
    truth for the CausalEffects class.

    In more detail, the method implements a generalized additive noise model process of the form

    .. math:: X^j_t = \\eta^j_t + \\sum_{X^i_{t-\\tau}\\in \\mathcal{P}(X^j_t)}
              c^i_{\\tau} f^i_{\\tau}(X^i_{t-\\tau})

    Links have the format ``{0:[((i, -tau), coeff, func),...], 1:[...],
    ...}`` where ``func`` can be an arbitrary (nonlinear) function provided
    as a python callable with one argument and coeff is the multiplication
    factor. The noise distributions of :math:`\\eta^j` can be specified in
    ``noises``.

    Through the parameters ``intervention`` and ``intervention_type`` the model
    can also be generated with intervened variables.

    Parameters
    ----------
    links : dict
        Dictionary of format: {0:[((i, -tau), coeff, func),...], 1:[...],
        ...} for all variables where i must be in [0..N-1] and tau >= 0 with
        number of variables N. coeff must be a float and func a python
        callable of one argument.
    T : int
        Sample size.
    noises : list of callables or array, optional (default: 'np.random.randn')
        Random distribution function that is called with noises[j](T). If an array,
        it must be of shape ((transient_fraction + 1)*T, N).
    intervention : dict
        Dictionary of format: {1:np.array, ...} containing only keys of intervened
        variables with the value being the array of length T with interventional values.
        Set values to np.nan to leave specific time points of a variable un-intervened.
    intervention_type : str or dict
        Dictionary of format: {1:'hard',  3:'soft', ...} to specify whether intervention is 
        hard (set value) or soft (add value) for variable j. If str, all interventions have 
        the same type.
    transient_fraction : float
        Added percentage of T used as a transient. In total a realization of length
        (transient_fraction + 1)*T will be generated, but then transient_fraction*T will be
        cut off.
    seed : int, optional (default: None)
        Random seed.

    Returns
    -------
    data : array-like
        Data generated from this process, shape (T, N).
    nonvalid : bool
        Indicates whether data has NaNs or infinities. False does not prove
        that the process is stationary: a process with a unit root or a
        slowly growing one does not overflow within T time steps. For
        stationarity use ``check_stationarity`` (see there for when it
        applies).

    """
    random_state = np.random.RandomState(seed)

    N = len(links.keys())
    if noises is None:
        noises = [random_state.randn for j in range(N)]

    if N != max(links.keys())+1:
        raise ValueError("links keys must match N.")

    if isinstance(noises, np.ndarray):
        if noises.shape != (T + int(math.floor(transient_fraction*T)), N):
            raise ValueError("noises.shape must match ((transient_fraction + 1)*T, N).")            
    else:
        if N != len(noises):
            raise ValueError("noises keys must match N.")

    # Check parameters
    max_lag = 0
    contemp_dag = _Graph(N)
    for j in range(N):
        for link_props in links[j]:
            var, lag = link_props[0]
            coeff = link_props[1]
            func = link_props[2]
            if var not in range(N):
                raise ValueError("var must be in 0..{}.".format(N-1))
            if 'float' not in str(type(coeff)):
                raise ValueError("coeff must be float.")
            if lag > 0 or type(lag) != int:
                raise ValueError("lag must be non-positive int.")
            max_lag = max(max_lag, abs(lag))

            # Create contemp DAG
            if var != j and lag == 0:
                contemp_dag.addEdge(var, j)

    if contemp_dag.isCyclic() == 1: 
        raise ValueError("Contemporaneous links must not contain a cycle.")

    causal_order = contemp_dag.topologicalSort() 

    if intervention is not None:
        if intervention_type is None:
            intervention_type = {j:'hard' for j in intervention}
        elif isinstance(intervention_type, str):
            intervention_type = {j:intervention_type for j in intervention}
        for j in intervention.keys():
            if len(np.atleast_1d(intervention[j])) != T:
                raise ValueError("intervention array for j=%s must be of length T = %d" %(j, T))
            if j not in intervention_type.keys():        
                raise ValueError("intervention_type dictionary must contain entry for %s" %(j))

    transient = int(math.floor(transient_fraction*T))

    data = np.zeros((T+transient, N), dtype='float32')
    for j in range(N):
        if isinstance(noises, np.ndarray):
            data[:, j] = noises[:, j]
        else:
            data[:, j] = noises[j](T+transient)

    for t in range(max_lag, T+transient):
        for j in causal_order:

            if (intervention is not None and j in intervention and t >= transient
                and np.isnan(intervention[j][t - transient]) == False):
                if intervention_type[j] == 'hard':
                    data[t, j] = intervention[j][t - transient]
                    # Move to next j and skip link_props-loop from parents below 
                    continue
                else:
                    data[t, j] += intervention[j][t - transient]

            # This loop is only entered if intervention_type != 'hard'
            for link_props in links[j]:
                var, lag = link_props[0]
                coeff = link_props[1]
                func = link_props[2]
                data[t, j] += coeff * func(data[t + lag, var])

    data = data[transient:]

    nonvalid = (np.any(np.isnan(data)) or np.any(np.isinf(data)))

    return data, nonvalid

def _get_parents(links, exclude_contemp=False):
    """Helper function to get parents from links
    """

    N = len(links)

    # Get maximum time lag
    parents = {}
    for j in range(N):
        parents[j] = []
        for link_props in links[j]:
            var, lag = link_props[0]
            coeff = link_props[1]
            # func = link_props[2]
            if coeff != 0.:
                if not (exclude_contemp and lag == 0):
                    parents[j].append((var, lag))

    return parents

def _get_children(parents):
    """Helper function to get children from parents
    """

    N = len(parents)
    children = dict([(j, []) for j in range(N)])

    for j in range(N):
        for par in parents[j]:
            i, tau = par
            children[i].append((j, abs(tau)))

    return children

def dag_to_links(dag):
    """Helper function to convert DAG graph to dictionary of parents.

    Parameters
    ---------
    dag : array of shape (N, N, tau_max+1)
        Matrix format of graph in string format. Must be DAG.

    Returns
    -------
    parents : dict
        Dictionary of form {0:[(0, -1), ...], 1:[...], ...}.
    """
    N = dag.shape[0]

    parents = dict([(j, []) for j in range(N)])

    allowed_edges = ["-->", "<--", ""] 
    if np.any(np.isin(dag, allowed_edges) == False):
        raise ValueError("graph must be a DAG.")

    for (i, j, tau) in zip(*np.where(dag=='-->')):
        parents[int(j)].append((int(i), -int(tau)))

    return parents

def generate_structural_causal_process(
                N=2, 
                L=1, 
                dependency_funcs=['linear'], 
                dependency_coeffs=[-0.5, 0.5], 
                auto_coeffs=[0.5, 0.7], 
                contemp_fraction=0.,
                max_lag=1, 
                noise_dists=['gaussian'],
                noise_means=[0.],
                noise_sigmas=[0.5, 2.],
                noise_seed=None,
                seed=None,
                linear_tail_threshold=None,
                ensure_stationarity=False,
                max_stationarity_attempts=1000,
                dispersed_lags=False):
    """Randomly generates a structural causal process based on input characteristics.

    The process has the form 

    .. math:: X^j_t = \\eta^j_t + a^j X^j_{t-1} + \\sum_{X^i_{t-\\tau}\\in pa(X^j_t)}
              c^i_{\\tau} f^i_{\\tau}(X^i_{t-\\tau})

    where ``j = 1, ..., N``. Here the properties of :math:`\\eta^j_t` are
    randomly drawn from the noise parameters (see below), :math:`pa
    (X^j_t)` are the causal parents drawn randomly such that in total ``L``
    links occur out of which ``contemp_fraction`` are contemporaneous and
    their time lags are drawn from ``[0 or 1..max_lag]``, the
    coefficients :math:`c^i_{\\tau}` are drawn from
    ``dependency_coeffs``, :math:`a^j` are drawn from ``auto_coeffs``,
    and :math:`f^i_{\\tau}` are drawn from ``dependency_funcs``.

    The returned dictionary links has the format 
    ``{0:[((i, -tau), coeff, func),...], 1:[...], ...}`` 
    where ``func`` can be an arbitrary (nonlinear) function provided
    as a python callable with one argument and coeff is the multiplication
    factor. The noise distributions of :math:`\\eta^j` are returned in
    ``noises``, see specifics below.

    The process might be non-stationary. If every dependency function
    behaves like the identity for large ``|x|`` (slope 1), this can be checked
    with ``check_stationarity(...)``, also with contemporaneous links. This
    holds for 'linear', for 'nonlinear', and for any function if
    ``linear_tail_threshold`` is set. Otherwise check by generating a large
    sample and testing for np.inf, which does not detect a process that
    grows only slowly.

    Parameters
    ---------
    N : int
        Number of variables.
    L : int
        Number of cross-links between two different variables. Each directed
        pair (i, j) carries at most one link, so at most ``N*(N-1)`` links
        are generated; of these, ``int(contemp_fraction*min(L, N*(N-1)))``
        are contemporaneous, capped at ``N*(N-1)/2`` to keep the
        contemporaneous graph acyclic (excess contemporaneous links are
        dropped, not converted to lagged ones). Lagged links may form
        feedback cycles, e.g., ``i -> j`` and ``j -> i`` for ``N=2, L=2``.
    dependency_funcs : list
        List of callables or strings 'linear' or 'nonlinear' for a linear and a specific nonlinear function
        that is asymptotically linear.
    dependency_coeffs : list
        List of floats from which the coupling coefficients are randomly drawn.
    auto_coeffs : list
        List of floats from which the lag-1 autodependencies are randomly drawn.
    contemp_fraction : float [0., 1]
        Fraction of the L links that are contemporaneous (lag zero).
    max_lag : int
        Maximum lag from which the time lags of links are drawn.
    noise_dists : list
        List of noise functions. Either in
        {'gaussian', 'weibull', 'uniform'} or user-specified, in which case
        it must be parametrized just by the size parameter. E.g. def beta
        (T): return np.random.beta(a=1, b=0.5, size=T)
    noise_means : list
        Noise mean. Only used for noise in {'gaussian', 'weibull', 'uniform'}.
    noise_sigmas : list
        Noise standard deviation. Only used for noise in {'gaussian', 'weibull', 'uniform'}.   
    linear_tail_threshold : float, optional (default: None)
        If not None, every dependency function ``f`` is blended toward the
        identity for ``|x| > linear_tail_threshold``: the output ramps from
        ``f(x)`` at ``|x| = threshold`` to exactly ``x`` at
        ``|x| = 2*threshold`` and beyond. Hence ``f(x) -> x`` with unit
        asymptotic slope and no offset, so a link's asymptotic gain is exactly
        its coefficient. Within ``[-threshold, threshold]`` the function is
        unchanged. This both bounds the process and makes the linear-VAR
        ``check_stationarity`` test rigorous.
    ensure_stationarity : bool, optional (default: False)
        If True, models are repeatedly regenerated (the first attempt with
        ``seed``, further ones with seeds derived from ``seed`` and the
        attempt number)
        until ``check_stationarity`` reports a stationary process, up to
        ``max_stationarity_attempts`` times. The stationarity test treats
        each dependency function as the identity for large ``|x|``, so it is
        only rigorous when ``linear_tail_threshold`` is set or all dependency
        functions have this property (as 'linear' and 'nonlinear'); see
        Notes.
    max_stationarity_attempts : int, optional (default: 1000)
        Maximum number of regeneration attempts when ``ensure_stationarity``
        is True. A RuntimeError is raised if no stationary model is found.
    seed : int
        Random seed to draw the above random functions from.
    noise_seed : int
        Random seed for noise function random generator.
    dispersed_lags : bool, optional (default: False)
        If True, each cross-link is spread over all its lags instead of one
        drawn lag: a lagged link over the lags ``1..max_lag``, a
        contemporaneous link over ``0..max_lag``. Each lag gets the drawn
        coefficient divided by the number of lags, so that the summed effect
        equals the coefficient. Not available with ``'nonlinear'``
        dependency functions. The default draws one lag per link.

    Returns
    -------
    links : dict
        Dictionary of form {0:[((0, -1), coeff, func), ...], 1:[...], ...}.
    noises : list
        List of N noise functions to call by noise(T) where T is the time series length.

    Notes
    -----
    ``check_stationarity`` decides stationarity from the linear (structural)
    VAR companion matrix, i.e. it uses the coupling coefficients and ignores
    the shape of the dependency functions. It thus assumes that each function
    behaves like the identity for large ``|x|`` (slope 1), so that the
    asymptotic gain of a link is its coefficient. This holds for 'linear' and
    'nonlinear'. With ``linear_tail_threshold`` set, every function is the
    identity beyond ``2*linear_tail_threshold``, so the test is rigorous.
    For other functions it is only a heuristic: with an asymptotic slope
    other than 1 the gain of a link is misjudged, and for bounded functions
    (e.g. tanh) a stationary process can be reported as non-stationary. In
    that case verify by simulating a long sample and testing for np.inf,
    which does not detect a process that grows only slowly.
    """

    def linear(x): return x
    def nonlinear(x): return (x + 5. * x**2 * np.exp(-x**2 / 20.))

    def _make_asymptotically_linear(func, threshold):
        # Blend func toward the identity for |x| > threshold: the output is a
        # convex combination of func(x) and x with a weight that ramps from 0
        # at |x| = threshold to 1 at |x| = 2*threshold, and equals the identity
        # beyond. Thus f(x) -> x exactly as x -> +/- infty, with NO constant
        # offset and unit asymptotic slope. Normalizing the tail to the
        # identity (rather than func's local slope/value) is what makes the
        # linear (structural) VAR companion-matrix test in check_stationarity
        # rigorous for the generated process: a link's asymptotic gain is then
        # exactly its coefficient. Within [-threshold, threshold] the function
        # is unchanged, preserving the intended nonlinearity.
        t = float(threshold)

        def wrapped(x):
            x = np.asarray(x, dtype=float)
            scalar = (x.ndim == 0)
            f = np.asarray(func(x), dtype=float)
            weight = np.clip((np.abs(x) - t) / t, 0., 1.)
            out = (1. - weight) * f + weight * x
            return float(out) if scalar else out
        return wrapped

    if dispersed_lags and any(isinstance(f, str) and f == 'nonlinear'
                              for f in dependency_funcs):
        raise ValueError("dispersed_lags=True is not available with "
                         "'nonlinear' dependency functions.")

    def _generate_model(model_seed):
        # Init random states
        random_state = np.random.RandomState(model_seed)
        random_state_noise = np.random.RandomState(noise_seed)

        local_contemp_fraction = contemp_fraction
        if max_lag == 0:
            local_contemp_fraction = 1.

        # Link budget. Each directed pair (i, j), i != j, carries at most one
        # cross-link, so at most N(N-1) links exist in total. Contemporaneous
        # links must form a DAG, i.e., at most one contemporaneous link per
        # unordered pair {i, j}: at most N(N-1)/2 of them. Lagged links are
        # unconstrained and may close feedback loops, including i -> j and
        # j -> i (both lagged, or one contemporaneous and one lagged).
        # Hence only the contemporaneous count is capped at N(N-1)/2; the
        # total is capped at N(N-1). Requested contemporaneous links beyond
        # the acyclicity cap are dropped, not converted into lagged links.
        n_directed_pairs = N*(N - 1)
        n_undirected_pairs = n_directed_pairs // 2
        max_poss_links = min(L, n_directed_pairs)
        L_contemp_requested = int(local_contemp_fraction*max_poss_links)
        L_contemp = min(L_contemp_requested, n_undirected_pairs)
        L_lagged = max_poss_links - L_contemp_requested

        # Random order
        causal_order = list(random_state.permutation(N))

        # Init link dict
        links = dict([(i, []) for i in range(N)])

        # Generate auto-dependencies at lag 1
        if max_lag > 0:
            for i in causal_order:
                a = random_state.choice(auto_coeffs)
                if a != 0.:
                    links[i].append(((int(i), -1), float(a), linear))

        # Acyclic contemporaneous links: pairs (a, b) with a < b in the
        # random causal order, so at most one per unordered pair.
        dag_pairs = list(itertools.combinations(range(N), 2))
        random_state.shuffle(dag_pairs)
        contemp_pairs = dag_pairs[:L_contemp]
        contemp_links = [(causal_order[pair[0]], causal_order[pair[1]])
                        for pair in contemp_pairs]

        # Possibly cyclic lagged links over all directed pairs, excluding
        # only the exact directed pairs already used contemporaneously.
        # The reverse direction of a contemporaneous link stays available.
        # (Set difference kept as is for seed-reproducibility.)
        directed_pairs = list(itertools.permutations(range(N), 2))
        directed_pairs = list(set(directed_pairs) - set(contemp_pairs))
        random_state.shuffle(directed_pairs)
        lagged_links = [(causal_order[pair[0]], causal_order[pair[1]])
                        for pair in directed_pairs[:L_lagged]]

        chosen_links = lagged_links + contemp_links

        # Populate links
        for (i, j) in chosen_links:

            if dispersed_lags:
                # Spread the link over all its lags (lagged links 1..max_lag,
                # contemporaneous links 0..max_lag) with the coefficient
                # split equally
                lags = range(0 if (i, j) in contemp_links else 1, max_lag + 1)
                c = float(random_state.choice(dependency_coeffs))
                if c != 0:
                    func = random_state.choice(dependency_funcs)
                    if func == 'linear':
                        func = linear
                    if linear_tail_threshold is not None:
                        func = _make_asymptotically_linear(func, linear_tail_threshold)
                    links[j] += [((int(i), -tau), c / len(lags), func)
                                 for tau in lags]
                continue

            # Choose lag
            if (i, j) in contemp_links:
                tau = 0
            else:
                tau = int(random_state.randint(1, max_lag+1))

            # Choose dependency
            c = float(random_state.choice(dependency_coeffs))
            if c != 0:
                func = random_state.choice(dependency_funcs)
                if func == 'linear':
                    func = linear
                elif func == 'nonlinear':
                    func = nonlinear

                if linear_tail_threshold is not None:
                    func = _make_asymptotically_linear(func, linear_tail_threshold)

                links[j].append(((int(i), -tau), c, func))

        # Now generate noise functions
        # Either choose among pre-defined noise types or supply your own
        class NoiseModel:
            def __init__(self, mean=0., sigma=1.):
                self.mean = mean
                self.sigma = sigma
            def gaussian(self, T):
                # Get zero-mean unit variance gaussian distribution
                return self.mean + self.sigma*random_state_noise.randn(T)
            def weibull(self, T):
                # Get zero-mean sigma variance weibull distribution
                a = 2
                mean = scipy.special.gamma(1./a + 1)
                variance = scipy.special.gamma(2./a + 1) - scipy.special.gamma(1./a + 1)**2
                return self.mean + self.sigma*(random_state_noise.weibull(a=a, size=T) - mean)/np.sqrt(variance)
            def uniform(self, T):
                # Get zero-mean sigma variance uniform distribution
                mean = 0.5
                variance = 1./12.
                return self.mean + self.sigma*(random_state_noise.uniform(size=T) - mean)/np.sqrt(variance)

        noises = []
        for j in links:
            noise_dist = random_state.choice(noise_dists)
            noise_mean = random_state.choice(noise_means)
            noise_sigma = random_state.choice(noise_sigmas)

            if noise_dist in ['gaussian', 'weibull', 'uniform']:
                noise = getattr(NoiseModel(mean = noise_mean, sigma = noise_sigma), noise_dist)
            else:
                noise = noise_dist

            noises.append(noise)

        return links, noises

    if not ensure_stationarity:
        return _generate_model(seed)

    # Repeatedly regenerate until the linear (structural) VAR stationarity
    # test passes. Note this test is rigorous only for asymptotically linear
    # dependency functions (see Notes); set linear_tail_threshold to
    # guarantee that property.
    # The first attempt uses seed itself, so a model that is stationary at the
    # first draw equals the one for ensure_stationarity=False. Further
    # attempts use model seeds derived from (seed, attempt): incremented
    # seeds (seed + attempt) would let neighbouring seeds end at the same
    # first stationary model, so that different seeds return the same
    # model. With seed=None every attempt is random.
    for attempt in range(max_stationarity_attempts):
        if seed is None:
            model_seed = None
        elif attempt == 0:
            model_seed = seed
        else:
            model_seed = int(np.random.SeedSequence(
                [int(seed), attempt]).generate_state(1)[0])
        links, noises = _generate_model(model_seed)
        if check_stationarity(links):
            return links, noises

    raise RuntimeError(
        "Could not generate a stationary model within "
        "max_stationarity_attempts=%d attempts. Try different coefficient "
        "ranges, fewer links, or a larger attempt budget." % max_stationarity_attempts)


def check_stationarity(links):
    """Returns stationarity according to a unit root test.

    Uses only the coefficients of the links and ignores their functions. It
    is thus valid for a linear (structural) vector autoregressive process and
    for functions that behave like the identity for large ``|x|`` (slope 1),
    such as those of ``generate_structural_causal_process`` with
    ``linear_tail_threshold``. For functions with another asymptotic slope it
    misjudges the gain of a link, and for bounded functions (e.g. tanh) it can
    report a stationary process as non-stationary. Contemporaneous links are
    supported and reduced
    out via the reduced form X_t = (I - A0)^{-1} (A1 X_{t-1} + ... ) + noise,
    where A0 is the contemporaneous coefficient matrix. Note that (I - A0) is
    guaranteed invertible whenever the contemporaneous links form a DAG (as
    required for a valid structural causal process), since A0 is then
    nilpotent.

    Parameters
    ---------
    links : dict
        Dictionary of form {0:[((0, -1), coeff, func), ...], 1:[...], ...}.

    Returns
    -------
    stationary : bool
        True if (structural) VAR process is stationary.
    """

    N = len(links)
    # Check parameters
    max_lag = 0

    for j in range(N):
        for link_props in links[j]:
            var, lag = link_props[0]
            # coeff = link_props[1]
            # coupling = link_props[2]

            max_lag = max(max_lag, abs(lag))

    # Contemporaneous coefficient matrix A0 (lag 0), indexed [effect, cause],
    # and lagged coefficient matrices stacked in graph[:, :, |lag| - 1].
    contemp_coeffs = np.zeros((N, N))
    graph = np.zeros((N, N, max_lag))
    couplings = []

    for j in range(N):
        for link_props in links[j]:
            var, lag = link_props[0]
            coeff    = link_props[1]
            coupling = link_props[2]
            if abs(lag) == 0:
                contemp_coeffs[j, var] = coeff
            else:
                graph[j, var, abs(lag) - 1] = coeff
            couplings.append(coupling)

    # Reduce the structural form to the reduced form by left-multiplying the
    # lagged coefficient matrices with (I - A0)^{-1}. (I - A0) is invertible
    # for any valid (acyclic) set of contemporaneous links.
    identity_minus_contemp = np.identity(N) - contemp_coeffs
    try:
        inv_identity_minus_contemp = np.linalg.inv(identity_minus_contemp)
    except np.linalg.LinAlgError:
        raise ValueError("(I - A0) is singular; contemporaneous links must "
                         "form a DAG (no contemporaneous cycles).")

    for index in range(max_lag):
        graph[:, :, index] = inv_identity_minus_contemp.dot(graph[:, :, index])

    # A purely contemporaneous process (no lagged links) is stationary by
    # construction, since the contemporaneous links form a DAG.
    if max_lag == 0:
        return True

    stabmat = np.zeros((N*max_lag,N*max_lag))
    index = 0

    for i in range(0,N*max_lag,N):
        stabmat[:N,i:i+N] = graph[:,:,index]
        if index < max_lag-1:
            stabmat[i+N:i+2*N,i:i+N] = np.identity(N)
        index += 1

    eig = np.linalg.eig(stabmat)[0]

    if np.all(np.abs(eig) < 1.):
        stationary = True
    else:
        stationary = False

    return stationary
    # if len(eig) == 0:
    #     return stationary, 0.
    # else:
    #     return stationary, np.abs(eig).max()


def _check_semi_stationary_links(links):
    """Checks the format of semi-stationary links and returns N, the
    periodicities and the maximum lag."""
    N = len(links)
    if sorted(links.keys()) != list(range(N)):
        raise ValueError("links must have the keys 0, ..., N-1.")
    omega = []
    max_lag = 1
    for j in range(N):
        phases = links[j]
        if not isinstance(phases, (list, tuple)) or len(phases) == 0 or \
                not all(isinstance(phase, (list, tuple)) for phase in phases):
            raise ValueError("links[%d] must be a non-empty list with one "
                             "list of links per phase." % j)
        omega.append(len(phases))
        for phase in phases:
            for link_props in phase:
                (var, lag), coeff, func = link_props
                if not (0 <= var < N):
                    raise ValueError("Parent %s of variable %d is not a "
                                     "variable." % (str((var, lag)), j))
                if lag >= 0:
                    raise ValueError("Only lagged links (lag < 0) are "
                                     "allowed, not %s for variable %d."
                                     % (str((var, lag)), j))
                if not callable(func):
                    raise ValueError("The function of link %s of variable %d "
                                     "is not callable." % (str((var, lag)), j))
                max_lag = max(max_lag, abs(lag))
    return N, omega, max_lag


def semi_stationary_process(links, T, noises=None, seed=None,
                            transient=0.2):
    """Returns a time series generated from a semi-stationary structural
    causal process.

    The mechanism of variable j changes periodically: at time step t it is
    the mechanism of phase t mod omega_j, where omega_j is the number of
    phases given for variable j (Gao et al., NeurIPS 2023). The returned time
    step 0 is in phase 0 of every variable. Only lagged links are allowed.

    Parameters
    ----------
    links : dict
        Dictionary of the form {j: [links_phase_0, links_phase_1, ...]} with
        one list of links per phase, each of the form
        [((i, -tau), coeff, func), ...] with tau >= 1 and a callable func.
        A variable with one phase has a time-invariant mechanism.
    T : int
        Length of the returned time series.
    noises : list of callables or None, optional (default: None)
        Noise functions noise(T) of every variable. If None, standard normal
        noise is drawn with the given seed.
    seed : int, optional (default: None)
        Seed of the noise if noises is None.
    transient : float, optional (default: 0.2)
        Fraction of T generated in addition and discarded; it is rounded up
        to a multiple of the joint period, so that the phases of the returned
        time steps are as stated above.

    Returns
    -------
    data : array of shape (T, N)
        The time series.
    nonvalid : bool
        Whether the data contain NaNs or infinities. False does not prove
        that the process is stationary; see check_semi_stationarity.
    """
    N, omega, max_lag = _check_semi_stationary_links(links)
    period = 1
    for w in omega:
        period = period * w // math.gcd(period, w)
    n_transient = int(math.ceil(transient * T))
    n_transient = max(n_transient, max_lag)
    n_transient = int(math.ceil(n_transient / period) * period)
    T_total = T + n_transient

    if noises is None:
        rng = np.random.default_rng(seed)
        data = rng.standard_normal((T_total, N))
    else:
        if len(noises) != N:
            raise ValueError("noises must contain one function per variable.")
        data = np.zeros((T_total, N))
        for j in range(N):
            data[:, j] = noises[j](T_total)

    for t in range(max_lag, T_total):
        # Time step t of the full series is returned time step
        # t - n_transient, whose phase equals t mod omega_j since
        # n_transient is a multiple of every omega_j.
        for j in range(N):
            for (var, lag), coeff, func in links[j][t % omega[j]]:
                data[t, j] += coeff * func(data[t + lag, var])

    data = data[n_transient:]
    nonvalid = bool(np.any(np.isnan(data)) or np.any(np.isinf(data)))
    return data, nonvalid


def check_semi_stationarity(links):
    """Returns whether a semi-stationary linear process is stable.

    The process is a periodic vector autoregression. It is (periodically)
    stationary if the spectral radius of the product of the companion
    matrices over one joint period is smaller than one. Only the coefficients
    of the links are used, as in check_stationarity: the test is valid for
    linear functions and for functions that behave like the identity for
    large ``|x|``.

    Parameters
    ----------
    links : dict
        Links in the format of semi_stationary_process.

    Returns
    -------
    stationary : bool
        True if the periodic process is stable.
    """
    N, omega, max_lag = _check_semi_stationary_links(links)
    period = 1
    for w in omega:
        period = period * w // math.gcd(period, w)

    dim = N * max_lag
    monodromy = np.identity(dim)
    for p in range(period):
        companion = np.zeros((dim, dim))
        for j in range(N):
            for (var, lag), coeff, func in links[j][p % omega[j]]:
                companion[j, (abs(lag) - 1) * N + var] += coeff
        if max_lag > 1:
            companion[N:, :N * (max_lag - 1)] = np.identity(N * (max_lag - 1))
        monodromy = companion @ monodromy
    return bool(np.all(np.abs(np.linalg.eigvals(monodromy)) < 1.))
