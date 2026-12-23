# Tigramite causal discovery for time series: GLDF, non-homogeneous causal
# graph discovery (Rabel and Runge, 2025, https://arxiv.org/abs/2511.21537).
#
# Author: Martin Rabel
# Copyright (C) 2025-2026 Martin Rabel
#
# License: GNU General Public License v3.0
#
# Integrated into tigramite from the reference implementation
# https://github.com/martin-rabel/Causal_GLDF (GPL-3.0).

"""GLDF: causal graph discovery on non-homogeneous data.

Finds how a causal graph changes over time, space or other patterns of the
data (regimes or contexts that are not observed), following Rabel and Runge
(2025). The framework runs tigramite's discovery methods (PCMCI, PCMCI+,
LPCMCI, the PC algorithm and FCI) on modified conditional independence tests
that detect changes of dependencies between blocks of the data, and returns
a labeled union graph, the graphs of the states and the model indicators of
the changing links.

The contexts must persist: they change rarely compared with the length of a
block of the tests. See :func:`~tigramite.gldf.interface.run_gldf` and the GLDF tutorial.

Quick start::

    from tigramite import gldf
    results = gldf.run_gldf(data, method='pcmciplus')   # (T, N) or (T, H, W, N)
    gldf.plot_labeled_union_graph(results)
    for indicator in results['indicators']:
        indicator.plot_resolution()
    print(results['changing_links'], results['block_sizes'])

The configuration classes of the module ``frontend`` replace single parts of
the method (see the GLDF tutorial).

Reference: M. Rabel, J. Runge, Context-Specific Causal Graph Discovery with
Unobserved Contexts: Non-Stationarity, Regimes and Spatio-Temporal Patterns,
arXiv:2511.21537, 2025.
"""

from . import (data_management, data_processing, cit, hyperparams,
               independence_atoms, hccd, state_space_construction, frontend,
               bridges, interface)
from .bridges import tigramite as _tigramite_bridge  # noqa: F401
from .interface import (run_gldf, get_block_sizes, plot_labeled_union_graph,
                        BoxPattern, KeyPattern, hilbert_order)
from .frontend import (run_hccd_temporal_regimes, run_hccd_spatial_regimes,
                       configure_hccd_temporal_regimes,
                       configure_hccd_spatial_regimes, ConfigureHCCD,
                       ConfigureBackend, Result)

__all__ = ["run_gldf", "get_block_sizes", "plot_labeled_union_graph",
           "BoxPattern", "KeyPattern", "hilbert_order", "run_hccd_temporal_regimes", "run_hccd_spatial_regimes",
           "configure_hccd_temporal_regimes", "configure_hccd_spatial_regimes",
           "ConfigureHCCD", "ConfigureBackend", "Result", "data_management",
           "data_processing", "cit", "hyperparams", "independence_atoms",
           "hccd", "state_space_construction", "frontend", "bridges",
           "interface"]
