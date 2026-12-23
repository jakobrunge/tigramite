.. Tigramite documentation master file. Built from the package's NumPy-style
   docstrings via Sphinx autodoc + napoleon.

TIGRAMITE
=========

`Github repo <https://github.com/jakobrunge/tigramite/>`_ ·
`Graphical user interface <https://jakobrunge.github.io/tigramite/gui/>`_
(runs in the browser; locally: ``pip install "tigramite[gui]"`` and
``tigramite-gui``)

Tigramite is a causal time series analysis python package. It allows to efficiently estimate causal graphs from high-dimensional time series datasets (causal discovery) and to use these graphs for robust forecasting and the estimation and prediction of direct, total, and mediated effects. Causal discovery is based on linear as well as non-parametric conditional independence tests applicable to discrete or continuously-valued time series. It also includes functions to plot the results. Please cite the following papers depending on which method you use:

- Overview: Runge, J., Gerhardus, A., Varando, G. et al. Causal inference for time series. Nat Rev Earth Environ (2023). https://doi.org/10.1038/s43017-023-00431-y

- PCMCI: J. Runge, P. Nowack, M. Kretschmer, S. Flaxman, D. Sejdinovic, Detecting and quantifying causal associations in large nonlinear time series datasets. Sci. Adv. 5, eaau4996 (2019). https://advances.sciencemag.org/content/5/11/eaau4996

- PCMCI+: J. Runge (2020): Discovering contemporaneous and lagged causal relations in autocorrelated nonlinear time series datasets. Proceedings of the 36th Conference on Uncertainty in Artificial Intelligence (UAI 2020), PMLR 124, 2020. Corrected version: https://arxiv.org/abs/2003.03685v3

- LPCMCI: Gerhardus, A. & Runge, J. High-recall causal discovery for autocorrelated time series with latent confounders Advances in Neural Information Processing Systems, 2020, 33. https://proceedings.neurips.cc/paper/2020/hash/94e70705efae423efda1088614128d0b-Abstract.html

- RPCMCI: Elena Saggioro, Jana de Wiljes, Marlene Kretschmer, Jakob Runge; Reconstructing regime-dependent causal relationships from observational time series. Chaos 1 November 2020; 30 (11): 113115. https://doi.org/10.1063/5.0020538

- JPCMCIplus: W. Günther, U. Ninad, J. Runge, Causal Discovery for time series from multiple datasets with latent contexts. Proceedings of the Thirty-Ninth Conference on Uncertainty in Artificial Intelligence, PMLR 216:766-776, 2023.

- SVARFCI and SVARRFCI: D. Malinsky and P. Spirtes, Causal structure learning from multivariate time series in settings with unmeasured confounding. Proceedings of 2018 ACM SIGKDD Workshop on Causal Discovery, PMLR 92:23-47, 2018. As compared with LPCMCI in Gerhardus, A. & Runge, J. (2020), see above.

- TSBOSS: I. G. Castillo Mansilla, U. Ninad, Learning Causal Structure of Time Series using Best Order Score Search. Proceedings of Machine Learning Research 343 (Probabilistic Graphical Models, PGM 2026). https://proceedings.mlr.press/v343/castillo-mansilla26a.html; based on B. Andrews, J. Ramsey, R. Sanchez Romero, J. Camchong, E. Kummerfeld, Fast scalable and accurate discovery of DAGs using the best order score search and grow-shrink trees. Advances in Neural Information Processing Systems, 2023, 36. https://proceedings.neurips.cc/paper_files/paper/2023/hash/c9cde817d04811ba28e44071bd9f76a5-Abstract-Conference.html
- PCMCIOmega: S. Gao, R. Addanki, T. Yu, R. A. Rossi, M. Kocaoglu, Causal discovery in semi-stationary time series. Advances in Neural Information Processing Systems 36 (NeurIPS 2023). https://arxiv.org/abs/2407.07291

- EndogenousContextPCMCIplus (PAC-PCMCI+ and SAC-PCMCI+): O.-I. Popescu, W. Günther, M. Rabel, J. Runge, Causal discovery for time series with endogenous context variables. Proceedings of the 43rd International Conference on Machine Learning (ICML 2026), PMLR 306, 2026. Based on W. Günther, O.-I. Popescu, M. Rabel, U. Ninad, A. Gerhardus, J. Runge, Causal discovery with endogenous context variables. https://arxiv.org/abs/2412.04981

- GLDF (module ``tigramite.gldf``): M. Rabel, J. Runge, Context-Specific Causal Graph Discovery with Unobserved Contexts: Non-Stationarity, Regimes and Spatio-Temporal Patterns. arXiv:2511.21537, 2025. https://arxiv.org/abs/2511.21537

- Generally: J. Runge (2018): Causal Network Reconstruction from Time Series: From Theoretical Assumptions to Practical Estimation. Chaos: An Interdisciplinary Journal of Nonlinear Science 28 (7): 075310. https://aip.scitation.org/doi/10.1063/1.5025050

- Nature Communications Perspective paper: https://www.nature.com/articles/s41467-019-10105-3

- Causal effects: J. Runge, Necessary and sufficient graphical conditions for optimal adjustment sets in causal graphical models with hidden variables, Advances in Neural Information Processing Systems, 2021, 34

- Mediation class: J. Runge et al. (2015): Identifying causal gateways and mediators in complex spatio-temporal systems. Nature Communications, 6, 8502. http://doi.org/10.1038/ncomms9502

- Mediation class: J. Runge (2015): Quantifying information transfer and mediation along causal pathways in complex systems. Phys. Rev. E, 92(6), 62829. http://doi.org/10.1103/PhysRevE.92.062829

- CMIknn: J. Runge (2018): Conditional Independence Testing Based on a Nearest-Neighbor Estimator of Conditional Mutual Information. In Proceedings of the 21st International Conference on Artificial Intelligence and Statistics. http://proceedings.mlr.press/v84/runge18a.html

- CMIknnMixed: Oana-Iuliana Popescu, Andreas Gerhardus, Martin Rabel, Jakob Runge (2024), https://arxiv.org/abs/2310.11132

- Bootstrap aggregation (e.g. Bagged-PCMCI+, ``run_bootstrap_of``): K. Debeire, A. Gerhardus, J. Runge, V. Eyring, Bootstrap aggregation and confidence measures to improve time series causal discovery. Proceedings of the Third Conference on Causal Learning and Reasoning, PMLR 236:979-1007, 2024. https://proceedings.mlr.press/v236/debeire24a.html

- Projection of stationary graphs (CausalEffects / OracleCI with stationary graph types): A. Gerhardus, J. Wahl, S. Faltenbacher, U. Ninad, J. Runge, Projecting infinite time series graphs to finite marginal graphs using number theory (2023), https://arxiv.org/abs/2310.05526

- FrequencyDomainEffects: N.-D. Reiter, A. Gerhardus, J. Wahl, J. Runge, Causal inference on process graphs, Part I: The structural equation process representation, https://arxiv.org/abs/2305.11561; N.-D. Reiter, J. Wahl, G. C. Hegerl, J. Runge, Asymptotic uncertainty in the estimation of frequency domain causal effects for linear processes, https://arxiv.org/abs/2406.18191



.. toctree::
   :maxdepth: 2
   :caption: Contents:

   upgrading_to_6
   warning_codes

.. autosummary::

   tigramite.pcmci_base.PCMCIbase
   tigramite.pcmci.PCMCI
   tigramite.pcmci.FullCI
   tigramite.pcmci.BivCI
   tigramite.pcmciplus.PCMCIplus
   tigramite.pcalg.PCalg
   tigramite.pcalg_engine.PCalgEngine
   tigramite.lpcmci.LPCMCI
   tigramite.rpcmci.RPCMCI
   tigramite.jpcmciplus.JPCMCIplus
   tigramite.further_methods.svarfci.SVARFCI
   tigramite.further_methods.svarrfci.SVARRFCI
   tigramite.further_methods.tsboss.TSBOSS
   tigramite.further_methods.pcmci_omega.PCMCIOmega
   tigramite.endogenous_contexts.EndogenousContextPCMCIplus
   tigramite.gldf
   tigramite.independence_tests.independence_tests_base.CondIndTest
   tigramite.independence_tests.parcorr.ParCorr
   tigramite.independence_tests.robust_parcorr.RobustParCorr
   tigramite.independence_tests.gpdc.GPDC
   tigramite.independence_tests.gpdc_torch.GPDCtorch
   tigramite.independence_tests.cmiknn.CMIknn
   tigramite.independence_tests.cmiknn_mixed.CMIknnMixed
   tigramite.independence_tests.cmisymb.CMIsymb
   tigramite.independence_tests.pairwise_CI.PairwiseMultCI
   tigramite.independence_tests.oracle_conditional_independence.OracleCI
   tigramite.independence_tests.parcorr_mult.ParCorrMult
   tigramite.independence_tests.gsquared.Gsquared
   tigramite.independence_tests.parcorr_wls.ParCorrWLS
   tigramite.independence_tests.regressionCI.RegressionCI
   tigramite.autoconfig
   tigramite.graphs.Graphs
   tigramite.causal_effects.CausalEffects
   tigramite.time_series_graph_projection
   tigramite.causal_mediation.CausalMediation
   tigramite.frequency_domain_effects.FrequencyDomainEffects
   tigramite.models.Models
   tigramite.models.LinearMediation
   tigramite.models.Prediction
   tigramite.data_processing
   tigramite.toymodels.structural_causal_processes
   tigramite.plotting
   tigramite.results
   tigramite.warning_codes


:mod:`tigramite.pcmci_base`: Methods shared by all causal discovery classes
===========================================================================

``PCMCI``, ``FullCI``, ``BivCI``, ``PCMCIplus``, ``PCalg``, ``LPCMCI``,
``RPCMCI``, ``JPCMCIplus``, ``SVARFCI``, ``SVARRFCI``, ``TSBOSS``,
``PCMCIOmega`` and ``EndogenousContextPCMCIplus`` inherit
from ``PCMCIbase``. Its methods (bootstrap aggregation, sliding windows,
``pc_alpha`` optimisation, p-value correction, CPDAG construction, summary
results) are available on all of them.

.. autoclass:: tigramite.pcmci_base.PCMCIbase
   :members:

:mod:`tigramite.pcmci`: PCMCI, FullCI and BivCI
=====================================================

.. autoclass:: tigramite.pcmci.PCMCI
   :members:

.. autoclass:: tigramite.pcmci.FullCI
   :members: run_fullci

.. autoclass:: tigramite.pcmci.BivCI
   :members: run_bivci

:mod:`tigramite.pcmciplus`: PCMCIplus
===========================================

.. autoclass:: tigramite.pcmciplus.PCMCIplus
   :members:

:mod:`tigramite.pcalg`: PCalg
===========================================

.. autoclass:: tigramite.pcalg.PCalg
   :members:

:mod:`tigramite.pcalg_engine`: Shared PC machinery
=====================================================

``PCMCI``, ``PCMCIplus``, ``PCalg`` and ``JPCMCIplus`` share the PC1
algorithm (``run_pc1_phase``) and the helpers that turn p-value matrices into
graphs and print results. They are implemented once, in the mixin
``PCalgEngine``, and are available on all of these classes.

.. autoclass:: tigramite.pcalg_engine.PCalgEngine
   :members:

:mod:`tigramite.lpcmci`: LPCMCI
===========================================

.. autoclass:: tigramite.lpcmci.LPCMCI
   :members:

:mod:`tigramite.rpcmci`: RPCMCI
===========================================

.. autoclass:: tigramite.rpcmci.RPCMCI
   :members:

:mod:`tigramite.jpcmciplus`: JPCMCIplus
===========================================

.. autoclass:: tigramite.jpcmciplus.JPCMCIplus
   :members:

:mod:`tigramite.endogenous_contexts`: EndogenousContextPCMCIplus (PAC-PCMCI+ and SAC-PCMCI+)
===============================================================================================

.. autoclass:: tigramite.endogenous_contexts.EndogenousContextPCMCIplus
   :members: run_pac_pcmciplus, run_sac_pcmciplus, get_context_values, get_context_persistence

:mod:`tigramite.further_methods`: SVARFCI, SVARRFCI, TSBOSS and PCMCIOmega
===========================================================================

Further causal discovery methods, ported mainly for comparison. Like the
methods above they inherit from ``PCMCIbase``.

.. autoclass:: tigramite.further_methods.svarfci.SVARFCI
   :members: run_svarfci

.. autoclass:: tigramite.further_methods.svarrfci.SVARRFCI
   :members: run_svarrfci

.. autoclass:: tigramite.further_methods.tsboss.TSBOSS
   :members: run_tsboss

.. autoclass:: tigramite.further_methods.pcmci_omega.PCMCIOmega
   :members: run_pcmciomega, get_graphs_over_period

:mod:`tigramite.independence_tests`: Conditional independence tests
=================================================================================

Base class:

.. autoclass:: tigramite.independence_tests.independence_tests_base.CondIndTest
   :members:

Test statistics:

.. autoclass:: tigramite.independence_tests.parcorr.ParCorr
   :members:

.. autoclass:: tigramite.independence_tests.robust_parcorr.RobustParCorr
   :members:

.. autoclass:: tigramite.independence_tests.gpdc.GPDC
   :members:

.. autoclass:: tigramite.independence_tests.gpdc_torch.GPDCtorch
   :members:

.. autoclass:: tigramite.independence_tests.cmiknn.CMIknn
   :members:

.. autoclass:: tigramite.independence_tests.cmiknn_mixed.CMIknnMixed
   :members:

.. autoclass:: tigramite.independence_tests.cmisymb.CMIsymb
   :members:

.. autoclass:: tigramite.independence_tests.oracle_conditional_independence.OracleCI
   :members:

.. autoclass:: tigramite.independence_tests.parcorr_mult.ParCorrMult
   :members:

.. autoclass:: tigramite.independence_tests.gsquared.Gsquared
   :members:

.. autoclass:: tigramite.independence_tests.parcorr_wls.ParCorrWLS
   :members:

.. autoclass:: tigramite.independence_tests.regressionCI.RegressionCI
   :members:

Wrapper turning univariate tests into multivariate tests:

.. autoclass:: tigramite.independence_tests.pairwise_CI.PairwiseMultCI
   :members:

:mod:`tigramite.autoconfig`: Suggestions for tau_max and the CI test
=====================================================================

.. automodule:: tigramite.autoconfig
   :members: probe_tau_max, choose_ci_test

:mod:`tigramite.causal_effects`: Causal Effect analysis
===========================================================

.. autoclass:: tigramite.graphs.Graphs
   :members:

.. autoclass:: tigramite.causal_effects.CausalEffects
   :members:

:mod:`tigramite.time_series_graph_projection`: Projection of stationary graphs
==============================================================================

.. automodule:: tigramite.time_series_graph_projection
   :members: project_to_tsg_admg_array, faithful_tsg_admg_from_stationary_graph,
             stationary_admg_projection_from_links,
             have_common_ancestor_in_stationary_dag, check_stationary_mag,
             is_stationary_mag, tsg_mag_from_tsg_admg_array

:mod:`tigramite.causal_mediation`: Causal mediation analysis
============================================================

.. autoclass:: tigramite.causal_mediation.CausalMediation
   :members:

:mod:`tigramite.frequency_domain_effects`: Frequency domain causal effects
==========================================================================

.. autoclass:: tigramite.frequency_domain_effects.FrequencyDomainEffects
   :members:


:mod:`tigramite.models`: Time series modeling, mediation, and prediction
========================================================================

Base class:

.. autoclass:: tigramite.models.Models
   :members:

Derived classes:

.. autoclass:: tigramite.models.LinearMediation
   :members:

.. autoclass:: tigramite.models.Prediction
   :members:


:mod:`tigramite.data_processing`: Data processing functions
===========================================================

.. automodule:: tigramite.data_processing
   :members:


:mod:`tigramite.toymodels`: Toy model generators
===========================================================

.. automodule:: tigramite.toymodels.structural_causal_processes
   :members:

.. autofunction:: tigramite.toymodels.structural_causal_processes.links_to_graph


:mod:`tigramite.gldf`: Causal discovery on non-homogeneous data (GLDF)
======================================================================

.. automodule:: tigramite.gldf

Main interface:

.. autofunction:: tigramite.gldf.interface.run_gldf

.. autofunction:: tigramite.gldf.interface.get_block_sizes

.. autofunction:: tigramite.gldf.interface.plot_labeled_union_graph

.. autoclass:: tigramite.gldf.interface.BoxPattern
   :members: block_shape

.. autoclass:: tigramite.gldf.interface.KeyPattern

.. autofunction:: tigramite.gldf.interface.hilbert_order

Preconfigured setups and configuration classes:

.. automodule:: tigramite.gldf.frontend
   :members: run_hccd_temporal_regimes, run_hccd_spatial_regimes, configure_hccd_temporal_regimes, configure_hccd_spatial_regimes, ConfigureHCCD, ConfigureBackend, Result, ResolvableModelIndicator

Tigramite's discovery methods on generalized tests:

.. automodule:: tigramite.gldf.bridges.tigramite
   :members:

Backend modules:

.. automodule:: tigramite.gldf.hccd
   :members:

.. automodule:: tigramite.gldf.state_space_construction
   :members:

.. automodule:: tigramite.gldf.independence_atoms
   :members:

.. automodule:: tigramite.gldf.cit
   :members:

.. automodule:: tigramite.gldf.data_processing
   :members:

.. automodule:: tigramite.gldf.data_management
   :members:

.. automodule:: tigramite.gldf.hyperparams
   :members:

References of the GLDF documentation:

.. [RR25] M. Rabel, J. Runge.
   Context-Specific Causal Graph Discovery with Unobserved Contexts: Non-Stationarity, Regimes and Spatio-Temporal Patterns.
   Preprint `arXiv:2511.21537 <https://arxiv.org/abs/2511.21537>`_, 2025.

.. [RNK+19] J. Runge, P. Nowack, M. Kretschmer, S. Flaxman, D. Sejdinovic.
   Detecting and quantifying causal associations in large nonlinear time series datasets.
   `Sci. Adv. 5, eaau4996 <https://advances.sciencemag.org/content/5/11/eaau4996>`_, 2019.

.. [R20] J. Runge.
   Discovering contemporaneous and lagged causal relations in autocorrelated nonlinear time series datasets.
   Proceedings of the 36th Conference on Uncertainty in Artificial Intelligence (UAI 2020), PMLR 124, 2020.
   Corrected version: `arXiv:2003.03685v3 <https://arxiv.org/abs/2003.03685v3>`_.

.. [GR20] A. Gerhardus, J. Runge.
   High-recall causal discovery for autocorrelated time series with latent confounders.
   `Advances in Neural Information Processing Systems 33 <https://proceedings.neurips.cc/paper/2020/hash/94e70705efae423efda1088614128d0b-Abstract.html>`_, 2020.

.. [SGS01] P. Spirtes, C. Glymour, R. Scheines.
   Causation, prediction, and search. MIT Press, 2001.

.. [SG91] P. Spirtes, C. Glymour.
   An algorithm for fast recovery of sparse causal graphs.
   Social Science Computer Review, 9:62-72, 1991.


:mod:`tigramite.plotting`: Plotting functions
=============================================

.. automodule:: tigramite.plotting
   :members:


:mod:`tigramite.results`: Results of causal discovery
=====================================================

.. automodule:: tigramite.results
   :members: CausalDiscoveryResult, Link, GRAPH_TYPES


:mod:`tigramite.warning_codes`: Coded warnings
==============================================

.. automodule:: tigramite.warning_codes
   :members: TigramiteWarning, DataWarning, ParameterWarning, AssumptionWarning, InterpretationWarning, TigramiteDeprecationWarning, TooFewSamplesWarning, PrecisionWarning, REGISTRY


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
