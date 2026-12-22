"""Helpers for links dictionaries and link strings, shared by several modules.

Links have the format {j: [((i, -tau), coeff, func), ...], ...} or
{j: [(i, -tau), ...], ...}. A link whose coefficient is a number equal to
zero is treated as absent.
"""

# License: GNU General Public License v3.0

import numbers

import numpy as np


def reverse_link(link):
    """Reverse a link string, e.g. '-->' to '<--' or 'o->' to '<-o'.

    Parameters
    ----------
    link : str
        Link of three characters (left mark, middle mark, right mark), or ''.

    Returns
    -------
    reversed : str
        The link seen from the other end.
    """
    if link == "":
        return ""
    left_mark = "<" if link[2] == ">" else link[2]
    right_mark = ">" if link[0] == "<" else link[0]
    return left_mark + link[1] + right_mark


def _link_entry(link_props):
    """((i, lag), coeff) of an entry ((i, lag), coeff, func) or (i, lag)."""
    if len(link_props) > 2:
        return link_props[0], link_props[1]
    return link_props, None


def _is_zero(coeff):
    return isinstance(coeff, numbers.Number) and coeff == 0


def get_minmax_lag(links):
    """Minimum and maximum absolute lag of the (non-zero) links.

    Parameters
    ----------
    links : dict
        Links dictionary, see module docstring.

    Returns
    -------
    min_lag, max_lag : int (min_lag is inf without links)
        Smallest and largest absolute lag.
    """
    min_lag = np.inf
    max_lag = 0
    for j in links:
        for link_props in links[j]:
            (_, lag), coeff = _link_entry(link_props)
            if _is_zero(coeff):
                continue
            min_lag = min(min_lag, abs(lag))
            max_lag = max(max_lag, abs(lag))
    return min_lag, max_lag


def links_to_graph(links, tau_max=None):
    """Convert a links dictionary to a graph array.

    Parameters
    ----------
    links : dict
        Links dictionary, see module docstring.
    tau_max : int or None
        Maximum lag. If None, the maximum lag in links is used.

    Returns
    -------
    graph : array of shape (N, N, tau_max+1)
        Graph with '-->' for links (and '<--' in the mirrored lag-0 entry).
    """
    N = len(links)
    _, max_lag = get_minmax_lag(links)
    if tau_max is None:
        tau_max = max_lag
    elif max_lag > tau_max:
        raise ValueError("tau_max is smaller than maximum lag = %d "
                         "found in links, use tau_max=None or a larger "
                         "value" % max_lag)

    graph = np.zeros((N, N, tau_max + 1), dtype='<U3')
    for j in links.keys():
        for link_props in links[j]:
            (var, lag), coeff = _link_entry(link_props)
            if _is_zero(coeff):
                continue
            graph[var, j, abs(lag)] = "-->"
            if lag == 0:
                graph[j, var, 0] = "<--"
    return graph
