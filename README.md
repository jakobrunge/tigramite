# Tigramite – Causal inference for time series datasets
Version 6.0.0.0
(Python Package)

[Github](https://github.com/jakobrunge/tigramite.git)

[Documentation](https://jakobrunge.github.io/tigramite/)

[Tutorials](https://github.com/jakobrunge/tigramite/tree/master/tutorials/)

## What's new in 6.0

Version 6.0 is a major release. Some defaults change, so results are not
expected to be bit-identical to 5.2.x. If you are upgrading, read
[Upgrading from 5.2 to 6.0](https://github.com/jakobrunge/tigramite/blob/master/docs/upgrading_to_6.md) for what can change in
your results and how to restore previous behaviour. See
[CHANGELOG.md](https://github.com/jakobrunge/tigramite/blob/master/CHANGELOG.md) for the full list of changes.

Parts of the 6.0 development used AI coding assistants. All changes were
reviewed and tested by the maintainers, who are responsible for them.

- **Graphical user interface** (`tigramite.gui`): all causal discovery
  methods, suggestions for `tau_max` and the test, and causal effect
  estimation on the found graph or on a graph you draw, with a download of
  the Python script of every analysis. It runs in the browser without installation
  ([jakobrunge.github.io/tigramite/gui](https://jakobrunge.github.io/tigramite/gui/);
  the data stay on your computer), or locally with `tigramite-gui`.
- **One class per discovery method**: PCMCI+ is now `PCMCIplus`
  (`tigramite.pcmciplus`), the PC algorithm `PCalg` (`tigramite.pcalg`), and
  FullCI and BivCI are `FullCI` and `BivCI` (`tigramite.pcmci`); `PCMCI` keeps
  PCMCI. Calls such as `PCMCI(...).run_pcmciplus(...)` still work, with a
  `DeprecationWarning`.
- **Automatic conflict resolution** is the new default
  (`conflict_resolution='automatic'`) for PCMCI+, J-PCMCI+ and the PC
  algorithm: contradictory contemporaneous orientations are resolved by
  reliability (Claassen & Heskes 2012; Ramsey 2016) instead of being marked
  `x-x`, independently of variable order. With a conditional independence
  oracle the result equals that of the previous default. `x-x` remains only
  for exact reliability ties. Pass `conflict_resolution=True` for the
  previous behaviour.
- **New discovery methods** in `tigramite.further_methods`: SVAR-FCI and
  SVAR-RFCI (`SVARFCI`, `SVARRFCI`) for time series with latent
  confounders, and the score-based TS-BOSS (`TSBOSS`), which needs no
  conditional independence test. All three accept `link_assumptions` and work with masks, missing values,
  multiple datasets, bootstrap aggregation and sliding windows. PCMCI-Omega
  (`PCMCIOmega`) is for time series whose causal mechanisms change
  periodically, e.g. with the seasons.
- **PAC-PCMCI+ and SAC-PCMCI+** (`EndogenousContextPCMCIplus` in
  `tigramite.endogenous_contexts`) estimate one graph per value of an
  observed context variable (e.g. dry, normal and moist soil) that can
  itself depend on the system.
- **Causal discovery on non-homogeneous data** (`tigramite.gldf`, Rabel &
  Runge 2025): finds links that change between unobserved contexts, in time
  (regimes, non-stationarity) or in space, with PCMCI, PCMCI+, LPCMCI, the PC
  algorithm or FCI (`gldf.run_gldf`), also for spatiotemporal data (time
  series on a grid), scattered locations and data with missing values. The contexts must persist, i.e. change rarely compared
  with blocks of nearby samples in time, space or along an ordering key;
  their number and location need not be known. The result is a labeled union graph, the
  graphs of the states and where each changing link is active. Integrated
  from the reference implementation by Martin Rabel.
- **PC1 convergence fix** in `run_pc1_phase` (formerly `run_pc_stable`, Step 1 of PCMCI/PCMCI+), which
  could previously retain a spurious lagged parent.
- **Exact projection of stationary graphs** to finite time windows
  (Gerhardus et al.), used by `Graphs`, `CausalEffects` and `OracleCI`,
  with support for hidden variables, stationary ADMGs and stationary MAGs.
- **Causal effects**: amenability checks for MAGs, Wright's path-coefficient
  estimator for vector-valued variables.
- **Frequency domain causal effects** (`FrequencyDomainEffects`, Reiter et
  al.): direct, mediated and total effects between processes and spectral
  contributions of linear processes, with asymptotic Wald tests and
  confidence intervals.
- **`run_optimize_alpha_of`**: `pc_alpha` optimisation for PCMCI+, J-PCMCI+
  and the PC algorithm, scored with BIC (this also fixes J-PCMCI+ with a list
  of `pc_alpha` values, which previously re-ran plain PCMCI+). The final
  significance level now defaults to 0.01 for all discovery methods.
- **Suggestions for `tau_max` and the CI test** (`tigramite.autoconfig`):
  `probe_tau_max` and `choose_ci_test` are informative heuristics with
  diagnostics; inspect them and decide yourself.
- **Reproducible, parallelisable resampling** in the conditional independence
  tests (`n_jobs`; results depend only on `seed`, not on `n_jobs`).
- **Lighter dependencies**: `numba` and `networkx` are no longer required;
  `joblib` is required; Python >= 3.10.
- **New tutorials** on
  [`pc_alpha` optimisation](https://github.com/jakobrunge/tigramite/blob/master/tutorials/causal_discovery/pc_alpha_optimization.ipynb),
  [population statistics of `OracleCI`](https://github.com/jakobrunge/tigramite/blob/master/tutorials/benchmarking_and_validation/oracle_population_statistics.ipynb),
  [the exact projection of stationary graphs](https://github.com/jakobrunge/tigramite/blob/master/tutorials/causal_effect_estimation/stationary_graph_projection.ipynb),
  [Wright's method for vector-valued variables](https://github.com/jakobrunge/tigramite/blob/master/tutorials/causal_effect_estimation/wright_vector_variables.ipynb),
  [frequency domain causal effects](https://github.com/jakobrunge/tigramite/blob/master/tutorials/causal_effect_estimation/frequency_domain_effects.ipynb),
  [PCMCI-Omega for semi-stationary time series](https://github.com/jakobrunge/tigramite/blob/master/tutorials/causal_discovery/pcmci_omega.ipynb),
  [causal discovery with endogenous context variables (PAC-PCMCI+, SAC-PCMCI+)](https://github.com/jakobrunge/tigramite/blob/master/tutorials/causal_discovery/endogenous_contexts.ipynb),
  and [causal discovery on non-homogeneous data with GLDF](https://github.com/jakobrunge/tigramite/blob/master/tutorials/causal_discovery/gldf.ipynb).

## Overview

It's best to start with our [Overview/review paper: Causal inference for time series](https://github.com/jakobrunge/tigramite/blob/master/tutorials/Runge_Causal_Inference_for_Time_Series_NREE.pdf).

__Update:__ Tigramite now has a new CausalEffects class that allows to estimate (conditional) causal effects and mediation based on assuming a causal graph. Have a look at the tutorial.

Further, Tigramite provides several causal discovery methods that can be used under different sets of assumptions. An application always consists of a method and a chosen conditional independence test, e.g. PCMCIplus together with ParCorr. The following two tables give an overview of the assumptions involved:

| Method | Assumptions         | Output |
| :-- | :-- | :-- |
|         |   (in addition to Causal Markov Condition and Faithfulness)   |    |
| PCMCI  | Causal stationarity, no contemporaneous causal links, no hidden variables |  Directed lagged links, undirected contemporaneous links (for tau_min=0)  |
| PCMCIplus | Causal stationarity, no hidden variables    | Directed lagged links, directed and undirected contemp. links (Time series CPDAG) |
| LPCMCI | Causal stationarity    | Time series PAG |
| RPCMCI  | No contemporaneous causal links, no hidden variables |  Regime-variable and causal graphs for each regime with directed lagged links, undirected contemporaneous links (for tau_min=0)  |
| J-PCMCI+ | Multiple datasets, causal stationarity, no hidden system confounding, except if context-related   | Directed lagged links, directed and undirected contemp. links (Joint time series CPDAG) |
| SVAR-FCI, SVAR-RFCI | Causal stationarity    | Time series PAG |
| TS-BOSS | Causal stationarity, no hidden variables, linear Gaussian (BIC score; no CI test needed) | Directed lagged links, directed and undirected contemp. links (Time series CPDAG) |
| PCMCI-Omega | Mechanisms that change periodically (semi-stationarity), no contemporaneous causal links, no hidden variables | Periodicity of every variable and directed lagged links for each phase |
| PAC-PCMCI+, SAC-PCMCI+ | Observed discrete context variable that can depend on the system (endogenous), no cycles through the context, no hidden variables; persistent context (PAC) or sparse context-system links (SAC) | One time series CPDAG per context value |
| GLDF (`tigramite.gldf`) | Unobserved contexts that persist in time, space or space-time (also for time series on a grid), i.e. change rarely compared with blocks of nearby samples (or follow an ordering key or custom pattern), assumptions of the chosen method (PCMCI, PCMCI+, LPCMCI, PC, FCI); partial correlation tests | Labeled union graph, graphs of the states and where each changing link is active |


| Conditional independence test | Assumptions                                                                                            |
| :-- | :-- | 
| ParCorr                       | univariate, continuous variables with linear dependencies and Gaussian noise                           |
| RobustParCorr                 | univariate, continuous variables with linear dependencies, robust for different marginal distributions |
| ParCorrWLS                    | univariate, continuous variables with linear dependencies, can account for heteroskedastic data        |
| GPDC / GPDCtorch              | univariate, continuous variables with additive dependencies                                            |
| CMIknn                        | multivariate, continuous variables with more general dependencies (permutation-based test)             |
| Gsquared                      | univariate discrete/categorical variables                                                              |
| CMIsymb                       | multivariate discrete/categorical variables (permutation-based test)                                   |
| RegressionCI                  | mixed datasets with univariate discrete/categorical and (linear) continuous variables                  |
| CMIknnMixed                  | mixed datasets with multivariate discr./cat./cont. variables with more general dependencies (permutation-based test)                  |
| OracleCI                      | no data: answers tests from a known causal graph/SCM (d-separation), for benchmarking and validation    |

Remark: With the conditional independence test wrapper class PairwiseMultCI you can turn every univariate test into a multivariate test.

## General Notes

Tigramite is a causal inference for time series python package. It allows to efficiently estimate causal graphs from high-dimensional time series datasets (causal discovery) and to use graphs for robust forecasting and the estimation and prediction of direct, total, and mediated effects. Causal discovery is based on linear as well as non-parametric conditional independence tests applicable to discrete or continuously-valued time series. It also includes functions to plot the results. Please cite the following papers depending on which method you use:

- Overview: Runge, J., Gerhardus, A., Varando, G. et al. Causal inference for time series. Nat Rev Earth Environ (2023). https://doi.org/10.1038/s43017-023-00431-y

- PCMCI: J. Runge, P. Nowack, M. Kretschmer, S. Flaxman, D. Sejdinovic, Detecting and quantifying causal associations in large nonlinear time series datasets. Sci. Adv. 5, eaau4996 (2019). https://advances.sciencemag.org/content/5/11/eaau4996
- PCMCI+: J. Runge (2020): Discovering contemporaneous and lagged causal relations in autocorrelated nonlinear time series datasets. Proceedings of the 36th Conference on Uncertainty in Artificial Intelligence (UAI 2020), PMLR 124, 2020. Corrected version: https://arxiv.org/abs/2003.03685v3
- LPCMCI: Gerhardus, A. & Runge, J. High-recall causal discovery for autocorrelated time series with latent confounders Advances in Neural Information Processing Systems, 2020, 33. https://proceedings.neurips.cc/paper/2020/hash/94e70705efae423efda1088614128d0b-Abstract.html
- Bootstrap aggregation (e.g. Bagged-PCMCI+, `run_bootstrap_of`): K. Debeire, A. Gerhardus, J. Runge, V. Eyring, Bootstrap aggregation and confidence measures to improve time series causal discovery. Proceedings of the Third Conference on Causal Learning and Reasoning, PMLR 236:979-1007, 2024. https://proceedings.mlr.press/v236/debeire24a.html
- RPCMCI: Elena Saggioro, Jana de Wiljes, Marlene Kretschmer, Jakob Runge; Reconstructing regime-dependent causal relationships from observational time series. Chaos 1 November 2020; 30 (11): 113115. https://doi.org/10.1063/5.0020538
- J-PCMCI+: W. Günther, U. Ninad, J. Runge, Causal Discovery for time series from multiple datasets with latent contexts. Proceedings of the Thirty-Ninth Conference on Uncertainty in Artificial Intelligence, PMLR 216:766-776, 2023.

- SVAR-FCI and SVAR-RFCI: D. Malinsky and P. Spirtes, Causal structure learning from multivariate time series in settings with unmeasured confounding. Proceedings of 2018 ACM SIGKDD Workshop on Causal Discovery, PMLR 92:23-47, 2018. As compared with LPCMCI in Gerhardus, A. & Runge, J. (2020), see above.

- TS-BOSS: I. G. Castillo Mansilla, U. Ninad, Learning Causal Structure of Time Series using Best Order Score Search. Proceedings of Machine Learning Research 343 (Probabilistic Graphical Models, PGM 2026). https://proceedings.mlr.press/v343/castillo-mansilla26a.html; based on B. Andrews, J. Ramsey, R. Sanchez Romero, J. Camchong, E. Kummerfeld, Fast scalable and accurate discovery of DAGs using the best order score search and grow-shrink trees. Advances in Neural Information Processing Systems, 2023, 36. https://proceedings.neurips.cc/paper_files/paper/2023/hash/c9cde817d04811ba28e44071bd9f76a5-Abstract-Conference.html
- PCMCI-Omega: S. Gao, R. Addanki, T. Yu, R. A. Rossi, M. Kocaoglu, Causal discovery in semi-stationary time series. Advances in Neural Information Processing Systems 36 (NeurIPS 2023). https://arxiv.org/abs/2407.07291
- PAC-PCMCI+ and SAC-PCMCI+ (`EndogenousContextPCMCIplus`): O.-I. Popescu, W. Günther, M. Rabel, J. Runge, Causal discovery for time series with endogenous context variables. Proceedings of the 43rd International Conference on Machine Learning (ICML 2026), PMLR 306, 2026. Based on W. Günther, O.-I. Popescu, M. Rabel, U. Ninad, A. Gerhardus, J. Runge, Causal discovery with endogenous context variables. https://arxiv.org/abs/2412.04981
- GLDF (module `tigramite.gldf`): M. Rabel, J. Runge, Context-Specific Causal Graph Discovery with Unobserved Contexts: Non-Stationarity, Regimes and Spatio-Temporal Patterns. arXiv:2511.21537, 2025. https://arxiv.org/abs/2511.21537
- Generally: J. Runge (2018): Causal Network Reconstruction from Time Series: From Theoretical Assumptions to Practical Estimation. Chaos: An Interdisciplinary Journal of Nonlinear Science 28 (7): 075310. https://aip.scitation.org/doi/10.1063/1.5025050
- Nature Communications Perspective paper: https://www.nature.com/articles/s41467-019-10105-3
- Mediation class: J. Runge et al. (2015): Identifying causal gateways and mediators in complex spatio-temporal systems. Nature Communications, 6, 8502. http://doi.org/10.1038/ncomms9502
- Mediation class: J. Runge (2015): Quantifying information transfer and mediation along causal pathways in complex systems. Phys. Rev. E, 92(6), 62829. http://doi.org/10.1103/PhysRevE.92.062829
- CMIknn: J. Runge (2018): Conditional Independence Testing Based on a Nearest-Neighbor Estimator of Conditional Mutual Information. In Proceedings of the 21st International Conference on Artificial Intelligence and Statistics. http://proceedings.mlr.press/v84/runge18a.html
- CausalEffects: J. Runge, Necessary and sufficient graphical conditions for optimal adjustment sets in causal graphical models with hidden variables, Advances in Neural Information Processing Systems, 2021, 34. https://proceedings.neurips.cc/paper/2021/hash/8485ae387a981d783f8764e508151cd9-Abstract.html
- CMIknnMixed: Oana-Iuliana Popescu, Andreas Gerhardus, Martin Rabel, Jakob Runge (2024), https://arxiv.org/abs/2310.11132
- Projection of stationary graphs (CausalEffects / OracleCI with stationary graph types): A. Gerhardus, J. Wahl, S. Faltenbacher, U. Ninad, J. Runge, Projecting infinite time series graphs to finite marginal graphs using number theory (2023), https://arxiv.org/abs/2310.05526
- FrequencyDomainEffects: N.-D. Reiter, A. Gerhardus, J. Wahl, J. Runge, Causal inference on process graphs, Part I: The structural equation process representation, https://arxiv.org/abs/2305.11561; N.-D. Reiter, J. Wahl, G. C. Hegerl, J. Runge, Asymptotic uncertainty in the estimation of frequency domain causal effects for linear processes, https://arxiv.org/abs/2406.18191

## Features

- flexible conditional independence test statistics adapted to
  continuously-valued, discrete and mixed data, and different assumptions about
  linear or nonlinear dependencies
- handling of missing values and masks
- p-value correction and (bootstrap) confidence interval estimation
- causal effect class to  non-parametrically estimate (conditional) causal effects and also linear mediated causal effects
- exact treatment of hidden variables in stationary causal graphs (ADMGs and MAGs) for causal effect estimation
- automatic, order-independent resolution of orientation conflicts in PCMCI+ and J-PCMCI+
- prediction class based on sklearn models including causal feature selection

## Required python packages

- python>=3.10
- numpy>=1.26
- scipy>=1.10.0
- joblib>=1.2.0
- six

## Optional packages depending on used functions
- scikit-learn>=1.2   # GP regression (GPDC), CausalEffects, Models, prediction
- matplotlib>=3.7.0   # Plotting
- seaborn>=0.12.2     # Plotting
- torch>=1.13.1       # GPDC pytorch version (in conda install pytorch)
- gpytorch>=1.9.1     # GPDC gpytorch version
- ortools>=9.2        # RPCMCI

## Graphical user interface

The GUI covers all causal discovery methods (including bootstrap aggregation
and sliding windows), suggests `tau_max` and the conditional independence
test, and estimates causal effects. A method chooser asks about your data
and question and suggests the methods whose assumptions fit. Data without
time order are supported too. For the effects you can draw the causal
graph by clicking on the nodes of the time series graph, or edit the found
graph. Every analysis can be downloaded as a Python script that reproduces
it.

- **In the browser**, without installation:
  [jakobrunge.github.io/tigramite/gui](https://jakobrunge.github.io/tigramite/gui/).
  Python and tigramite run in your browser (Pyodide), so your data stay on
  your computer. The first start downloads about 50 MB. GPDCtorch and
  Regime-PCMCI need packages that do not run in the browser.
- **Locally**, with all methods and the full speed of your computer:

      pip install "tigramite[gui]"
      tigramite-gui

  The GUI packages (Streamlit and its dependencies) are an optional extra:
  a plain `pip install tigramite` does not install them.

## Installation

    pip install tigramite

or with conda, from conda-forge (new versions may appear there a few days
after PyPI),

    conda install -c conda-forge tigramite

or, from a clone of this repository,

    pip install .

Optional dependencies can be installed with `pip install ".[all]"`.

To use just the ParCorr, CMIknn, and CMIsymb independence tests, only numpy, scipy, joblib and six are required. For other independence tests more packages are required:

- GPDC: scikit-learn is required for Gaussian Process regression

- GPDCtorch: torch and gpytorch are required for Gaussian Process regression

## User Agreement

By downloading TIGRAMITE you agree with the following points: TIGRAMITE is provided without any warranty or conditions of any kind. We assume no responsibility for errors or omissions in the results and interpretations following from application of TIGRAMITE.

You commit to cite above papers in your reports or publications.


## License

Copyright (C) 2014-2026 Jakob Runge

See license.txt for full text.

GNU General Public License v3.0

TIGRAMITE is free software; you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation; either version 3 of the License, or (at your option) any later version. TIGRAMITE is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
