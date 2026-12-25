# Changelog

## Unreleased

- GUI in the browser: a plot, a run, a suggestion or an effect estimation
  blocks the page while it is computed, and no message showed this. On slow
  devices, e.g. phones, the GUI seemed not to react. A message now appears
  before the computation starts. The time series are shown before the density
  plots, which take most of the time.
- GUI, tab Causal effects: a graph can be drawn for the data of the tab Data
  also after a run on other data; before, it kept the variables and the data
  of the run. `tau_max` can be set to 0 for time series: the graph then has
  only links at the same time, and its nodes are drawn on a circle. For the
  fully connected graph, `tau_max` adds or drops all links of a lag. *Reset
  graph* keeps the chosen `tau_max` of a drawn graph.
- GUI, tab Causal effects: in a graph without lags the names of the variables
  are now in the nodes. All drawn graphs have a white background also in the
  dark theme of the browser, where the names and links could not be seen.
- GUI, random example: the largest lag can be 0. All links are then
  contemporaneous and there are no autodependencies, so that the samples are
  independent.
- GUI: the tab Method is now called Discovery method.
- GUI: the suggestions for `tau_max` and the test ignored which variables are
  marked as discrete and could suggest a test for continuous data. They now
  give RegressionCI or CMIknnMixed for mixed data, and Gsquared or CMIsymb for
  discrete data.
- GUI: opening the tab Causal effects in two sessions at the same time could
  fail with a `KeyError` from the list of scikit-learn models.

## 6.0.0.0 (2026-12)

Major release. Several defaults and internal behaviours change; results
obtained with 5.2.x are not expected to be bit-identical (see *Behavioural
changes* below), and a small number of private helper functions have been
removed. The public API is otherwise backward compatible: all new parameters
have been added at the end of the respective signatures with defaults that
reproduce the previous behaviour, except where explicitly noted.
See `docs/upgrading_to_6.md` (*Upgrading from 5.2 to 6.0* in the
documentation) for a migration guide.

Parts of the 6.0 development used AI coding assistants. All changes were
reviewed and tested by the maintainers, who are responsible for them.

### Breaking / behavioural changes

- **Warning messages start with a code**, e.g. `[TG103] ... Remedy: ...`
  (see *Coded warnings* below). Filters by category keep working. Filters
  that match the beginning of a message text must now start with the code,
  e.g. `warnings.filterwarnings('ignore', message=r'\[TG104\]')`. New
  warnings (TG101, TG102, TG201, TG202, TG203, TG301) can appear in runs
  that were silent before. Results are unchanged.
- **Discovery results are `CausalDiscoveryResult` objects**, a `dict`
  subclass with the same keys and values (see *Result objects* below). Code
  that checks `type(results) is dict` must use `isinstance(results, dict)`.

- **Wright's method in `CausalEffects` fits an intercept**, as adjustment
  does: `predict_wright_effect(x)` returns E[Y] + B (x - E[X]) instead of
  B x, where B holds the path coefficients and the means come from the
  samples of the fit. Effects (differences of two predictions) are
  unchanged.
- **Removed stubs `data_processing.var_process` and
  `data_processing.structural_causal_process`**, which only printed that the
  toy models moved to `tigramite.toymodels.structural_causal_processes` and
  returned `None`.
- **`toymodels.context_model` is removed.** `ContextModel(links,
  node_classification, noises=noises, seed=seed).generate_data(M, T)` is
  replaced by `structural_causal_process_ensemble(realizations=M,
  ensemble_seed=seed, node_classification=node_classification,
  links=links, T=T, noises=noises)`, which returns an array of shape
  (M, T, N) instead of a dictionary of datasets. Importing the module
  raises `ImportError`. Its private helpers for the J-PCMCI+ ground truth
  (`_do_dummy_projection`, `_nb_latent_before`, `_shift_link_entries`)
  moved to the J-PCMCI+ tests.
- **CMIknn: default `knn=0.1`** (previously 0.2). In numerical
  experiments with the local permutation test, 0.1 had equal or slightly
  higher power than 0.2 and was faster. For strongly autocorrelated time
  series it rejects
  true independences more often than the nominal level, 0.2 less so. Pass
  `knn=0.2` for the previous behaviour. With `significance='fixed_thres'`
  the estimates are larger at 0.1 (less bias towards zero), so the same
  threshold admits more links; the masking tutorial now uses 0.02 instead
  of 0.01. CMIknnMixed keeps 0.2. The docstrings of `knn` and
  `shuffle_neighbors` describe the trade-offs, including the case of a
  multi-dimensional Z on which X and Y depend strongly, where the local
  permutation test can be anticonservative for any setting.
- **CMIknn and CMIknnMixed with an empty conditioning set** shuffle X by a
  plain random permutation instead of a block shuffle with an automatically
  chosen block length. Passing an integer `sig_blocklength` gives the block
  shuffle. For strongly autocorrelated series the plain permutation rejects
  true independences far too often, because temporal neighbours bias the
  kNN estimate upwards; set `sig_blocklength` in that case.
- **One default significance level, 0.01.** The final significance level
  now defaults to 0.01 for all discovery methods. Changed from 0.05:
  `alpha_level` of `run_pcmci`, `run_mci`, `get_lagged_dependencies`,
  `run_fullci`, `run_bivci`, `print_significant_links`,
  `return_significant_links` and `print_results`, and `pc_alpha` of
  `run_lpcmci`. Unchanged at 0.01: `pc_alpha` of `run_pcmciplus`,
  `run_jpcmciplus`, `run_pcalg`, `run_pcalg_non_timeseries_data` and
  `alpha_level` of `run_rpcmci`. The liberal condition-selection default
  `pc_alpha=0.2` of `run_pcmci`, `run_pc1_phase` and `run_rpcmci` is
  unchanged. Pass `alpha_level=0.05` (or `pc_alpha=0.05` for LPCMCI) to
  reproduce earlier results.
- **`pc_alpha` optimisation uses BIC.** `run_optimize_alpha_of` (and
  `run_pcmciplus` / `run_jpcmciplus` with `pc_alpha=None` or a list) scores
  each `pc_alpha` with BIC instead of AIC (new argument `criterion`, default
  `'bic'`). In numerical experiments with linear Gaussian processes AIC
  almost always chose the largest `pc_alpha` offered and made more errors
  than a fixed `pc_alpha=0.01`, while BIC made fewer errors than the fixed
  values. The condition selection of PCMCI (`run_pcmci` / `run_pc1_phase`
  with `pc_alpha=None`) keeps AIC, which suits its aim of a superset of the
  parents. The default `pc_alpha` list `[0.001, 0.005, 0.01, 0.025, 0.05]`
  is unchanged.
- **`get_model_selection_criterion(j, parents, tau_max=0, criterion='bic',
  cut_off='2xtau_max')` for all tests.** `criterion` is one of `'bic'`
  (default), `'aic'`, `'corrected_aic'`; ParCorr previously defaulted to
  `'aic'`. The argument `corrected_aic` of `ParCorrMult`, `ParCorrWLS` and
  `RobustParCorr` is removed: use `criterion='corrected_aic'` or `'aic'`.
  `ParCorrMult` sums the scores of the components of a vector variable
  (joint likelihood) instead of averaging them. CMIknn (cross-validation)
  and GPDC (marginal likelihood) accept and ignore `criterion`. The
  scores of ParCorr, RobustParCorr, ParCorrWLS and ParCorrMult are
  `T log(RSS/T)` plus the penalty for all criteria (5.2: `T log(RSS)` for
  AIC). For the same samples this only shifts all scores by a constant;
  with missing values or masks, where the sample size depends on the parent
  set, `T log(RSS)` favoured parents with few samples.
- **PCMCI+, J-PCMCI+, `run_pcalg`, `run_pcalg_non_timeseries_data`: default
  `conflict_resolution='automatic'`** (previously `True`). Contradictory
  contemporaneous orientations are now resolved by reliability (see *New
  features*) instead of being marked `x-x`. Pass `conflict_resolution=True`
  to recover the previous marking behaviour. Note that `x-x` marks can still
  occur in automatic mode, but only for an exact reliability tie between two
  contradictory orientations (e.g. two rule-1 firings whose premises are both
  lagged and hence certain by time order). Such a tie cannot be resolved
  independently of variable order and is deliberately reported as a conflict
  rather than silently oriented. Because `'automatic'` directs links on
  which `True` abstains with `x-x`, it recovers more contemporaneous
  arrowheads; counting `x-x` as an error, it is also more precise. The
  precision of the directed links alone is slightly lower, because the links
  that `True` leaves as `x-x` are the hardest ones. Keep
  `conflict_resolution=True` if abstention on conflicting evidence is
  preferred.
- **PC1 (`run_pc1_phase`, formerly `run_pc_stable`) convergence fix.** The condition-dimension loop
  previously declared convergence as soon as `len(parents) - 1 < conds_dim`
  held at the start of a sweep, even when the preceding sweep had removed
  candidate parents. A candidate that had only been tested conditional on a
  since-removed candidate could then survive untested against the remaining
  (true) parents, i.e. a spurious lagged parent could be retained. The loop
  now re-sweeps at `conds_dim = len(parents) - 1` after any sweep with
  removals and only converges after a sweep without removals. This affects
  every PCMCI / PCMCI+ run (Step 1 / lagged phase) and can change parent
  sets, MCI conditioning sets and hence p-values and graphs compared to
  5.2.x. The effect is a strict improvement in correctness (`tests/
  test_pc1_phase_convergence.py` contains an oracle construction that fails
  on 5.2.x and passes now).
- **Shuffle / bootstrap resampling of CI tests is now seed-per-resample.**
  The base class draws one seed per surrogate from `random_state` and
  each surrogate uses its own `np.random.default_rng(seed)`. Results are
  fully reproducible for a fixed `seed` and independent of `n_jobs`, but
  they are **not bit-identical to 5.2.x** for the same seed (the sequence of
  random draws changed). This applies to `get_shuffle_significance`,
  `get_bootstrap_confidence`, CMIknn, CMIknnMixed and CMIsymb surrogate
  loops. Additionally, CMIknn no longer shuffles the neighbour array
  in-place cumulatively across surrogates (each surrogate starts from the
  original neighbour array), which is the intended semantics.
- **`OracleCI` evaluates d-separation on exact finite graphs.** The graph
  of the window `max_condition_lag` (default `2*tau_max`; `tau_max`
  defaults to the maximum lag of `links`) is built at initialisation. A
  query with a deeper vertex is answered on the exact graph of the window
  that just contains it, built on first use. In 5.2 such queries were
  answered by a heuristic deep unroll that could be wrong.
  `OracleCI(links=links)` therefore also works in a discovery run with a
  larger `tau_max`. Queries inside the initial window are faster than
  deeper ones, so pass `tau_max` (or `max_condition_lag`) if most queries
  are deep.
- **`OracleCI` test statistic values.** For links in the format
  `{j: [((i, -tau), coeff, func), ...]}` with linear functions, the value
  returned by `run_test` (and hence `val_matrix` of a discovery run) is the
  population CMI (or partial correlation, `measure_type='parcorr'`) with
  unit noise variances, also without `noise_variances`; in 5.2 it was 1 for
  dependent and 0 for independent pairs. The p-values (0 or 1) and the
  graphs are unchanged. Structure-only links `{j: [(i, -tau), ...]}` or
  nonlinear functions give 0/1 values as before.
- **`check_stationarity` accounts for contemporaneous links.** The
  structural VAR is reduced via `X_t = (I - A0)^{-1}(A1 X_{t-1} + ...)`
  before the companion-matrix spectral-radius test. Processes with
  contemporaneous links that were previously (wrongly) reported as
  stationary/non-stationary may change verdict. A purely contemporaneous
  DAG is stationary by construction.
- **CMIknn / CMIknnMixed default `n_jobs=1`** (serial surrogate loop). Set
  `n_jobs=-1` to use all cores for the surrogate loop.
- **Removed private helpers** (never part of the documented API):
  `Graphs._get_mediators_stationary_graph`,
  `Graphs._get_descendants_stationary_graph`,
  `Graphs._get_adjacents_stationary_graph`,
  `Graphs._get_maximum_possible_lag`, the `stationary`/`stationary_graph`/
  `hidden_by_taumax` arguments of `Graphs._get_latent_projection_graph` and
  `Graphs._check_path`, `OracleCI.check_shortest_path`,
  `OracleCI._has_any_path`, `OracleCI._get_non_blocked_ancestors`,
  `OracleCI` selection-variable support, and
  `PCMCI._optimize_pcmciplus_alpha` (replaced by
  `PCMCIbase.run_optimize_alpha_of`, see below).
- **Dependencies.** `joblib` is now a required dependency (it was already
  imported unconditionally by `pcmci_base`). `numba` and `networkx` are no
  longer used or required. `dcor` is no longer needed for GPDC/GPDCtorch
  (see Fixes). `python>=3.10`.
- **`generate_structural_causal_process` link budget.** Each directed pair
  `(i, j)` can now carry one cross-link, so up to `N(N-1)` links are
  generated (previously capped at `N(N-1)/2`, the number of unordered
  pairs). Only contemporaneous links are capped at `N(N-1)/2` to keep them
  acyclic; requested contemporaneous links beyond that cap are dropped, not
  converted into lagged links. Lagged links may form feedback cycles,
  including `i -> j` and `j -> i`. Generated models are unchanged for a
  given seed whenever `L <= N(N-1)/2`, `contemp_fraction == 0` or
  `max_lag == 0`; otherwise they differ from 5.2.x.
- **One class per discovery method.** PCMCI+ moved to
  `tigramite.pcmciplus.PCMCIplus`, the PC algorithm
  (`run_pcalg`, `run_pcalg_non_timeseries_data`) to `tigramite.pcalg.PCalg`,
  FullCI and BivCI to `FullCI` and `BivCI` in `tigramite.pcmci`;
  `PCMCI` keeps PCMCI (`run_pcmci`, `run_pc1_phase`, `run_mci`,
  `get_lagged_dependencies`). The code shared by the PC-type methods (PC1,
  skeleton, collider and orientation engine, result helpers) is in the mixin
  `tigramite.pcalg_engine.PCalgEngine`. Method bodies are unchanged. The old
  calls `PCMCI.run_pcmciplus`, `run_pcalg`, `run_pcalg_non_timeseries_data`,
  `run_fullci` and `run_bivci` still work and emit a `DeprecationWarning`.
  `JPCMCIplus` now derives from `PCMCIplus`. `models.Prediction` no longer
  derives from `PCMCI`; it keeps selecting predictors with its internal
  `PCMCI` object (`Prediction.pcmci`). The inherited PCMCI methods never
  worked on a `Prediction` object (its PCMCI part was not initialised).
- `run_pcalg_non_timeseries_data` (on `PCMCI` and `PCalg`) is deprecated:
  use `PCalg(...).run_non_timeseries_version_of('run_pcalg', dict(...))`
  (see New features). Results are the same.
  The PC1 phase is renamed:
  `run_pc_stable` is now `run_pc1_phase` (the old name still works and emits
  a `DeprecationWarning`), and the private `_run_pc_stable_single` is now
  `_run_pc1_phase_single`. `run_sliding_window_of`,
  `run_bootstrap_of` and `run_optimize_alpha_of` raise a `ValueError` if the
  requested method belongs to another class. See `docs/upgrading_to_6.md`.
- **Contemporaneous links of BivCI, PCMCI and FullCI are decided on the
  symmetrised p-value.** The two entries of a contemporaneous pair are
  tested separately. The graph was thresholded before the p-values were
  symmetrised (to the larger one), so that a pair with only one significant
  test got a directed link `-->` although the returned p-value was above
  `alpha_level`. An unoriented contemporaneous link is now kept only if
  both tests are significant; graph and `p_matrix` agree. This mainly
  concerns BivCI, which conditions only on the past of the target: with
  autocorrelated data many of its contemporaneous links were directed, and
  these are now absent. PCMCI and FullCI use the same conditions for both
  tests by default and are not affected; PCMCI can be affected with
  different `max_conds_py` and `max_conds_px`. Directions given in
  `link_assumptions` are kept. Lagged links are unchanged.
- **Analytic confidence intervals of ParCorr, RobustParCorr and ParCorrWLS
  use the Fisher z-transformation**
  (`tanh(arctanh(r) -+ q / sqrt(df - 1))` with `df = T - dim`). The
  previous interval shifted a central t-distribution and was too narrow for
  values away from zero, so that it covered strong true partial
  correlations far less often than the nominal level. In numerical
  experiments the new interval has about the nominal coverage. Intervals
  at values near zero are almost unchanged. For
  RobustParCorr the interval is approximate, since it does not account for
  the estimation of the marginal transformations (coverage below the
  nominal level for strong dependence and many conditions). p-values and
  test statistics are unchanged.
- **`CausalEffects` removes nodes of Y that are not descendants of X**,
  with a warning. X has no causal effect on such nodes. With them in Y,
  their descendants were forbidden nodes although they do not lie on causal
  paths from X, and `get_optimal_set` could return a set that is invalid
  for the other nodes of Y; `fit_total_effect` was then biased without a
  message (example: C -> X, C -> W, Y1 -> W, W -> Y2, X -> Y2 with
  Y = (Y1, Y2) gave an empty set, which is not valid for the effect on Y2).
  `listY`, `Y` and the columns of the predicted
  effects contain only the remaining nodes. If no node of Y is a descendant
  of X, Y is kept as before (no causal path).
- **RobustParCorr: normal scores from ranks / (n + 1).** The ranks were
  divided by the number of samples, and the value of the largest
  sample was replaced by 1 - 1e-5. The largest sample of every variable was
  thus mapped to an outlying score. If X and Y are driven by the same
  conditions, these outliers coincide in time and remain in both
  residuals, and the test rejected true independences too often, in
  particular for short time series with several conditions. Tied values
  get the same score. All values of RobustParCorr change slightly (also its
  model selection score and `ParCorrWLS` with `robustify=True`); the
  argument `thres` of `trafo2normal` is no longer used.
- **`CausalEffects`: user-given adjustment sets are checked against the
  full adjustment criterion.** `_check_validity` only tested whether the
  non-causal paths are blocked. A set that contains a mediator or a
  descendant of Y was accepted, which biases the estimated effect, and the
  conditions S were not taken into account. Such sets are now invalid, and
  the paths have to be blocked by the set together with S.
  `fit_total_effect(adjustment_set=...)` raises for them as for other
  invalid sets; pass `ignore_identifiability=True` to estimate anyway. The
  check agrees with a brute-force implementation of the criterion on random
  ADMGs.
- **`order` in `plot_time_series_graph` and
  `plot_mediation_time_series_graph`** is applied as documented: `order[k]`
  is the variable in row k from the top. Before, the inverse permutation
  was applied (`[2, 0, 1]` gave rows 1, 2, 0). Orders that only swap pairs
  of variables are unchanged.
- **Contexts act during the transient in
  `structural_causal_process_ensemble`** (`node_classification`). The
  context variables were set only after the transient, so that the system
  variables started away from the level that belongs to their contexts and
  approached it during the returned time steps. The system is now
  generated with the contexts from the first time step of the transient
  on. The generated data differ from those of `ContextModel` in 5.2 for the
  same seed. Interventions on
  system variables act on the returned time steps.
- **`max_conds_dim` also limits the collider phase** of PCMCI+, J-PCMCI+
  and the PC algorithm. The collider rules `'majority'` and
  `'conservative'` test subsets of the adjacencies of a pair. Before, they
  tested subsets of every size, so that `max_conds_dim` limited only the
  skeleton phase. The subsets now have at most `max_conds_dim` elements.
  With the default `max_conds_dim=None` nothing changes. With a finite
  limit there are fewer tests and none has more conditions than the
  limit. `p_matrix` and `val_matrix` are the same for every
  `max_conds_dim`; the orientations of contemporaneous links can change.
  In numerical experiments a low limit (`max_conds_dim=1`) oriented more
  links, but also more links in the wrong direction. With a conditional
  independence oracle the orientations are correct for any limit.
- **Tests with too few samples.** A conditional independence test on T
  samples with X, Y and Z of total dimension dim has T - dim degrees of
  freedom. Below one, the regression on Z is saturated and no test is
  possible. Before, ParCorr, RobustParCorr, ParCorrWLS, ParCorrMult and
  PairwiseMultCI returned the p-value nan in this case, but the other tests
  returned a p-value. Some of these p-values were very small (RegressionCI
  with continuous variables, the shuffle test of ParCorr), so the methods
  kept spurious links. Now every test returns nan (also with
  `run_test_raw` and `significance='fixed_thres'`). The methods count such
  a test as independent, as before for ParCorr, so the link is removed.
  - The PC-type methods (PCMCI, PCMCI+, PC algorithm, J-PCMCI+, FullCI,
    BivCI, PCMCI-Omega, PAC-/SAC-PCMCI+) and LPCMCI, SVAR-FCI and SVAR-RFCI
    return the affected links in `results['untestable_links']`, a list of
    `(i, j, tau)` as in `p_matrix[i, j, tau]`, and warn once per run
    (`TooFewSamplesWarning`). Bootstrap aggregation warns once for all
    samples.
  - Model selection scores of saturated models (T - n_params - 1 <= 0) are
    inf, as for the corrected AIC before. Before, the log-likelihood of a
    saturated model went to minus infinity, so that `pc_alpha` optimisation
    could prefer the densest graph for short time series. TS-BOSS scores
    saturated parent sets -inf (higher is better there).
  - `Models`, and hence `CausalEffects`, `LinearMediation` and
    `Prediction`, warn when a regression has fewer than one degree of
    freedom (more regressors than samples). This is a warning, not an
    error: a regularised estimator can still fit such a model.
- **Warning for data beyond double precision.** Along chains of strongly
  persistent processes the variances multiply, so that the data can span
  many orders of magnitude. Regressions on such data are rounding noise:
  scores and p-values change with the memory layout or the last digits of
  the data. ParCorr (and RobustParCorr, ParCorrMult and the model selection
  scores, which share its regression), ParCorrWLS and TS-BOSS now detect
  this: a regression whose conditions Z (without the exactly collinear
  directions that the least-squares solver drops, e.g. of dummy variables),
  or whose [y, Z], have a condition number of at least 1e-2 / eps (about
  4.5e13), and for TS-BOSS the data window. Then results change at the
  percent level and more with the last digits of the data. The same check
  finds a tested variable that is an exact function of the conditions (e.g.
  a temporal context given the time dummies of J-PCMCI+), whose p-value is
  also rounding noise. The methods warn once per run (`PrecisionWarning`).
  Results are unchanged.

### New features

- **Result objects** (`tigramite.results.CausalDiscoveryResult`). The run
  methods of the discovery classes return a `CausalDiscoveryResult`:
  PCMCI (`run_pcmci`, `run_mci`, `get_lagged_dependencies`), FullCI, BivCI,
  PCMCI+, the PC algorithm, J-PCMCI+, LPCMCI, SVAR-FCI, SVAR-RFCI, TS-BOSS,
  PCMCI-Omega, `run_optimize_alpha_of`, `run_non_timeseries_version_of`,
  `run_bootstrap_of` and `run_sliding_window_of`. It is a `dict` subclass
  with the same keys and values as before. New attributes:
  - `method` and `graph_type`. The graph type says how to read the edge
    marks (`GRAPH_TYPES`), e.g. `'o-o'` is an unoriented adjacency in PCMCI,
    an unoriented CPDAG edge in PCMCI+ and a PAG edge with two circle marks
    in LPCMCI.
  - `settings`: the parameters as used, e.g. the selected `pc_alpha` and
    its grid, a summary of `link_assumptions` and the parameters of the CI
    test.
  - `provenance`: versions, data shapes and SHA-256 fingerprints of data
    and mask.
  - `warnings`: the coded warnings of the run (see below).

  `links()` returns one record per link with mark, value, p-value and
  confidence interval. A contemporaneous link appears once, a directed one
  as `'-->'`. `to_dict`, `to_json`, `from_dict` and `from_json` serialize
  exactly; NaN becomes null and infinities the strings `'inf'` and `'-inf'`,
  as recorded in the field `nonfinite_encoding`. `summary()` gives a short
  text. PAC-/SAC-PCMCI+, RPCMCI and GLDF return plain dictionaries as
  before, and so do the runs nested inside other methods. `run_pc1_phase`
  still returns the parents.
- **Coded warnings** (`tigramite.warning_codes`). Warnings start with a
  stable code, e.g. `[TG201]`, and end with a remedy. The categories are
  `DataWarning` (TG1xx), `ParameterWarning` (TG2xx), `AssumptionWarning`
  (TG3xx), `InterpretationWarning` (TG4xx) and
  `TigramiteDeprecationWarning` (TG9xx, also a `DeprecationWarning`).
  `TooFewSamplesWarning` and `PrecisionWarning` are now `DataWarning`s. The
  warning object has the attributes `code`, `remedy` and `context`. New
  checks, which only read data and results:
  - constant variables (TG101) and infinite values (TG102);
  - adjacencies at the lag `tau_max` (TG201);
  - `pc_alpha` selected at the edge of a grid of at least three values
    (TG202);
  - conflicts that remain `'x-x'` with `significance='fixed_thres'` and
    automatic conflict resolution (TG203);
  - tests that returned a nan p-value (TG301).

  Hints for reading the graph are only recorded in `results.warnings`, not
  issued: unoriented contemporaneous links of PCMCI (TG401), conflict marks
  (TG402), unoriented CPDAG edges and PAG circle marks (TG403). The
  deprecated entry points warn with TG901. All codes are listed in
  `docs/warning_codes.md` (*Warning codes* in the documentation). Warnings
  raised in joblib worker processes (bootstrap samples, CI tests with
  `n_jobs > 1`) are not collected in `results.warnings`.

- **Data without time order** (`PCMCIbase.run_non_timeseries_version_of`):
  `model.run_non_timeseries_version_of(method, method_args)` runs a
  discovery method on i.i.d. samples, with `tau_min = tau_max = 0`: the PC
  algorithm (`run_pcalg`, `run_pcmciplus`), FCI (`run_svarfci`), RFCI
  (`run_svarrfci`), an FCI-type LPCMCI (`run_lpcmci`), BOSS (`run_tsboss`),
  Joint Causal Inference with PC (`run_jpcmciplus`), and the adaptive PC
  algorithm for an endogenous context of Günther et al. (NeurIPS 2024)
  (`run_pac_pcmciplus`, `run_sac_pcmciplus`; the two coincide without
  lags). Separating sets
  and ambiguous triples are returned without lags; the arrays keep a lag
  axis of length 1. It replaces `run_pcalg_non_timeseries_data`, which
  still works with a `DeprecationWarning`. It also runs inside
  `run_bootstrap_of`.
- **Suggestions for `tau_max` and the CI test** (`tigramite/autoconfig.py`,
  informative tools; the user decides). `probe_tau_max(dataframe,
  cond_ind_test, tau_max_probe)` runs the PC1 phase once at a generous
  horizon and suggests `tau_max` as the largest lag of a PC1 parent whose
  p-value passes a Bonferroni threshold per lag, over the N^2 links of one
  lag (`horizon_correction='lag'`; `'global'` and `'none'` available), plus
  one. It reports the parents, the lag profile (smallest p-value per lag)
  and whether the probe horizon was too short. For permutation tests whose
  p-value floor is above the threshold (e.g. CMIknn with large N), the lags
  are reported without multiplicity correction. The suggestion is meant to
  err on the large side; in numerical experiments with random linear
  processes it was rarely below the true maximum lag. `choose_ci_test(dataframe, parents,
  tau_max)` suggests ParCorr, GPDC or CMIknn from permutation tests of
  residuals (linear, then Gaussian process regression) against the
  parents, and notes alternatives (RobustParCorr, ParCorrWLS, GPDCtorch).
  Its residual tests use CMIknn with `knn=0.05`: in numerical experiments
  `knn=0.2` missed localised nonlinear dependencies, 0.05 did not.
  Both return diagnostics; the module docstring lists the caveats.
- **Automatic conflict resolution** (`conflict_resolution='automatic'`) for
  PCMCI+, J-PCMCI+ and the PC algorithm. Each candidate contemporaneous
  arrowhead from the collider phase is assigned a confidence, the largest
  p-value among the accepted separating sets that exclude the middle node
  (the strongest separation; the collider ordering of PC-Max, Ramsey 2016).
  Orientations are committed in decreasing confidence, and a less reliable
  orientation never overrides a more reliable one (the ordering principle of
  BCCD, Claassen & Heskes 2012). The rule phase applies R1–R4 in passes over
  all rule instances found on the current graph (list-based, as in Colombo &
  Maathuis 2014); a rule conclusion inherits the smallest confidence among
  its premise arrowheads, and lagged arrowheads are certain by time order.
  No additional tests are run.
  Guarantees: with a conditional independence oracle no conflicts arise, so
  `'automatic'` returns the same graph as `True` (for PCMCI+, the CPDAG
  under the assumptions of Runge 2020); with the majority or conservative collider
  rule the result is independent of the column order of the variables, as
  for `True`. `x-x` is produced only on exact ties (see above). With
  `significance='fixed_thres'` p-values are 0/1, so collider conflicts tie
  and are marked `x-x` as with `True`. Requires `contemp_collider_rule` in
  `{'majority', 'conservative'}`; with `'none'` the methods warn and fall
  back to `conflict_resolution=True`.
- **Meek rule R4** in the rule orientation phase of PCMCI+, J-PCMCI+ and
  the PC algorithm (`conflict_resolution` `True`, `False` and
  `'automatic'`): i_t o-o j_t, i_t o-o k_t, k_t --> l_t --> j_t, i_t adjacent
  to l_t and k_t -/- j_t orient i_t --> j_t. Rules R1-R3 are complete without
  background knowledge, but not when `link_assumptions` fix contemporaneous
  directions: R4 then orients the links these directions imply. Without such
  background knowledge it never fires. Configurations whose non-collider
  k_t o-o i_t o-o j_t is
  an ambiguous triple are skipped.
- **Context variables in `structural_causal_process_ensemble`**
  (`node_classification`): the realizations (datasets) can share temporal
  context variables (the same time series in all datasets) and have
  spatial context variables (constant in time, different between
  datasets), as for J-PCMCI+. It replaces `toymodels.context_model.
  ContextModel` (see *Breaking / behavioural changes*). The contexts also
  act during the transient, so the data differ from those of
  `ContextModel` for the same seed. Context variables can have any
  indices, links that contradict the context types
  raise a `ValueError`, and system variables can be intervened on.
- **SVAR-FCI and SVAR-RFCI** (`SVARFCI` in
  `tigramite/further_methods/svarfci.py`, `SVARRFCI` in
  `tigramite/further_methods/svarrfci.py`): SVAR-FCI (Malinsky and Spirtes,
  2018) and SVAR-RFCI, the time series version of RFCI (Colombo et al.,
  2012), for time series with latent confounders, as compared with LPCMCI
  in Gerhardus and Runge (2020). Ported from the code of that paper, as
  PCMCIbase subclasses like LPCMCI: `run_svarfci` / `run_svarrfci` take
  `link_assumptions` (as for LPCMCI; links with middle mark `-` are never
  tested) and `tau_min`, return `graph`, `p_matrix` and `val_matrix`, and
  work with bootstrap aggregation and sliding windows. SVAR-FCI gives the
  same results as the original code. SVAR-RFCI corrects three defects of
  the original code: (1) the unshielded triple rule did not make its
  conditional independence tests (Algorithm 4.4 of Colombo et al., 2012),
  so that links that RFCI removes could remain; (2) for triples (A, B, C)
  with C before A, the rules R1, R3, R9, R10 and the discriminating path
  rule were not applied, so that the graph depended on the labelling of
  the variables; (3) with a finite `max_q_global`, the search sets were
  sorted by values that changed during an iteration, so that the graph
  depended on the order of the variables (this also concerned SVAR-FCI).
  The orientation rules also apply to links declared as known in
  `link_assumptions`. With an oracle, SVAR-FCI and SVAR-RFCI often give the
  same PAG as LPCMCI. This is not guaranteed in general: SVAR-RFCI can keep
  links that are not in the PAG, and with `tau_min > 0` LPCMCI can orient
  more edge marks.
- **TS-BOSS** (`TSBOSS` in
  `tigramite/further_methods/tsboss.py`): the score-based TS-BOSS
  (Castillo Mansilla and Ninad, 2026), Best Order Score Search with
  grow-shrink trees (Andrews et al., 2023) for time series. It needs no
  conditional independence test: `TSBOSS(dataframe, mask_type=None)` and
  `run_tsboss(link_assumptions, tau_min, tau_max, penalty_discount=2.,
  score='qr', output='cpdag', seed)` return the time series CPDAG (or the
  DAG), a `val_matrix` of partial correlations, and the score. The Gaussian
  BIC is computed by least squares on the R factor of one QR decomposition
  of the window, which is stable near unit roots (`score='cholesky'` gives
  the original score, which can fail there). `link_assumptions` restrict
  the search: absent links are never added, links with middle mark `-` are
  always in the graph, and known contemporaneous orientations restrict the
  orders searched and are kept in the CPDAG. Masks, missing values,
  multiple datasets, bootstrap aggregation and sliding windows are
  supported. The grow step tries the parents best-first, as the
  GrowShrinkTree of Tetrad; the Python BOSS and TS-BOSS code tries them in
  increasing order. In numerical experiments best-first more often gave a
  higher score than a lower one and was much faster. With the increasing
  order the port gives the same DAGs and CPDAGs as the TS-BOSS code.
- **PCMCI-Omega** (`PCMCIOmega` in
  `tigramite/further_methods/pcmci_omega.py`): PCMCI-Omega (Gao et al.,
  NeurIPS 2023) for semi-stationary time series, whose causal mechanisms
  change periodically (e.g. with the seasons). Implemented from Algorithm 1
  of the paper: parent supersets from PCMCI, MCI tests of the superset
  links on the time steps of each phase for every guessed periodicity, and
  the periodicity with the sparsest phases. `run_pcmciomega(tau_max,
  omega_max, ...)` returns the periodicity of every variable, the graph,
  p-values and test statistics of each phase, and their union;
  `get_graphs_over_period` gives the graphs of all time steps of the joint
  period. Only lagged links are considered (as in the paper). Works with
  any conditional independence test, masks, missing values, multiple
  datasets, bootstrap aggregation and sliding windows; with
  `remove_missing_upto_maxlag` the phases leave out the same samples as a
  run on all time steps. A phase with too few time steps for the tests
  raises an error. The toy model
  `semi_stationary_process` generates such processes, and
  `check_semi_stationarity` checks the stability of a linear one (product
  of the companion matrices over one period).
- **Graphical user interface** (`tigramite.gui`, replaces the Jupyter
  widget GUI in `gui/`): a Streamlit app that covers all causal discovery
  methods (PCMCI, PCMCI+, LPCMCI, PC, J-PCMCI+, Regime-PCMCI, PCMCI-Omega,
  PAC-/SAC-PCMCI+, TS-BOSS, SVAR-FCI, SVAR-RFCI, GLDF), all conditional
  independence tests, link assumptions, bootstrap aggregation and sliding
  windows, the suggestions of `tigramite.autoconfig`, data without time
  order (`run_non_timeseries_version_of`), a method chooser, and causal
  effect estimation (adjustment with linear regression, nearest
  neighbours or any other scikit-learn regressor or classifier, where a
  classifier gives the change of the probability of each class of a
  discrete Y; Wright's method; natural direct
  effect; for adjustment and Wright's method optionally with a bootstrap
  confidence interval, `CausalEffects.fit_bootstrap_of`, a plot of the
  estimated E[Y | do(X = x)], and for Wright's method the total effect,
  the direct effect or the effect through chosen mediators) on the found
  graph or on a drawn graph (starting from an empty or a fully connected
  graph): the time series graph is
  drawn with Altair, and clicks on its nodes add, reverse or remove links
  (directed, bidirected, or both: '+->') and choose X and Y; a link table
  edits the same graph. A graph has one meaning: direct causes (DAG or
  ADMG; drawn graphs and the results of methods without hidden
  confounders) or ancestral relations (MAG; the PAGs of LPCMCI, SVAR-FCI,
  SVAR-RFCI and GLDF with LPCMCI after orienting the circle marks), with a
  switch. For a MAG the graph type is `stationary_mag`: ancestrality is
  checked while editing, `CausalEffects` checks the amenability, and only
  adjustment is offered. Data from CSV,
  .npy or .npz files (several datasets), with masks, missing values and
  discrete variables, or example data. Every analysis is a Python script
  that the app runs and that can be downloaded, so a download reproduces
  the results. The forms are built from the signatures and docstrings of
  the methods (`tigramite/gui/registry.py`), so new parameters appear
  without changes to the GUI. In the tab Data one chooses which variables
  to use (the script keeps only these columns). The tab Data plots the time series and, next
  to them, the density plots of `plotting.plot_densityplots` (computed on
  demand and reused; with several datasets for a chosen dataset; for data
  without time order with a sample axis). Examples include data without
  time order. TS-BOSS uses an uploaded mask (`mask_type`), and a hint shows
  when the test of a method does not use an uploaded mask. A quick guide on
  the start page explains the tabs and the data format. The tab Causal
  effects marks the optimal adjustment set in the graph, starts with a
  cause and an effect that a causal path connects, says when there is
  no causal path (the effect is then 0), and notes when a linear estimator
  is chosen although the data may be nonlinear (a nonlinear test found the
  graph, the nonlinear example, or the answer in the method chooser). The method chooser (`tigramite/gui/chooser.py`)
  asks one question at a time, following the method selection flow chart of
  Runge et al. (2023, Fig. 2) and its extension by W. Günther (PhD thesis,
  Fig. 4.1); it suggests only methods whose assumptions fit all answers
  (checked by a test over all paths), and says when no method in tigramite
  fits. Locally: `pip install "tigramite[gui]"`,
  then `tigramite-gui` (the GUI packages are an optional extra; a plain
  install does not include them). In the browser (Pyodide via stlite; the data stay
  on the computer of the user): `python -m tigramite.gui.browser OUTDIR`
  writes a static page; the Pages workflow publishes it at
  https://jakobrunge.github.io/tigramite/gui/. Locally, causal discovery and
  effect estimation run in a separate process and can be stopped; a run
  also ends with the app and when its page is reloaded or closed. The
  explanation of the link values follows the method and the test; tests for
  discrete data check that the data are discrete; the plot of
  E[Y | do(X = x)] has a range and number of points one can choose; graphs
  without lags are drawn on a circle. A random example
  (`toys.generate_structural_causal_process`) has a chosen number of
  variables, links, lags, dependencies and discrete variables, and shows
  its code and true graph. Link assumptions also offer 'no -->' (the
  source does not cause the target; at lag 0 the reverse stays possible)
  and, for methods with hidden variables, '<->'. The suggestion of
  `tau_max` leaves out variables that are constant within each dataset
  (contexts).
- **PAC-PCMCI+ and SAC-PCMCI+** (`EndogenousContextPCMCIplus` in
  `tigramite/endogenous_contexts.py`; Popescu, Günther,
  Rabel, Runge, ICML 2026, PMLR 306): one graph per
  value of an observed discrete context variable that can depend on the
  system (endogenous). PCMCI+ with a test that pools or splits the data:
  the PC1 phase uses all samples; an MCI test uses only the samples of the
  context value if a context node is in the conditioning set (removed from
  it), on the whole window of `tau_max` steps under persistence
  (`run_pac_pcmciplus`, Algorithm 1; with only lagged context nodes also
  the test on all samples) or on the context nodes in the conditioning set
  under sparse context-system links (`run_sac_pcmciplus`, Algorithm 2);
  `get_context_persistence` counts the windows with a constant context
  value; tests of the
  context itself (or another discrete variable) use a test for mixed data
  (default `RegressionCI`) on all samples. Several context variables,
  masks, missing values and multiple datasets work. Ported from the
  authors' reference code, with the samples of the context-specific tests
  as defined in the paper; on the simulation setup of the paper it finds
  the links that change between contexts more often than the reference
  code.
- **GLDF: causal discovery on non-homogeneous data** (module
  `tigramite.gldf`, Rabel & Runge, arXiv:2511.21537, 2025). Finds links
  that change between unobserved contexts, in time (regimes,
  non-stationarity), in space or in a custom pattern. Generalized
  conditional independence tests compare the dependence across blocks of
  nearby samples and mark a test as dependent, independent or
  regime-dependent; tigramite's PCMCI, PCMCI+, LPCMCI, PC algorithm or FCI
  run on these tests, once per state. The result is a labeled union graph,
  the graphs of the states, the model indicators of the changing links and
  their resolution (where each link is active). `run_gldf(data, method,
  pattern, tau_max, alpha_level, pc_alpha, block_size, block_shape,
  min_regime_fraction, method_kwargs, ...)` runs it with `method` in
  `'pcmci'`, `'pcmciplus'`, `'lpcmci'` (time series) or `'pc'`, `'fci'` (no
  lags) and returns a dictionary (`'graph'`, `'state_graphs'`,
  `'changing_links'`, `'indicators'`, `'block_sizes'`). Data can be time
  series (T, N), ordered samples, spatial grids (H, W, N) or spatiotemporal
  (T, H, W, N) with lags in every grid cell. `pattern` is `'time'`,
  `'space'`, `'space-time'` (box-shaped blocks, `BoxPattern`), an ordering
  key with one value per sample (`KeyPattern`; an exogenous quantity as in
  Appendix B.1 of the paper, or e.g. the phase of a cycle) or a pattern
  class. The contexts must
  persist: they change rarely compared with the blocks of the tests.
  For PCMCI, PCMCI+ and LPCMCI, changes are detected only in the MCI tests
  (conditioned on the lagged parents, so that the residuals are close to
  independent, as the block tests assume); this is documented together
  with its cost in power. The documentation also states that a block only
  sees variation within it (on grids, 'time' blocks of one time step miss
  variables that are the same in all cells) and that noise correlated
  between neighbouring grid cells violates the tests. `block_size`, `block_shape` and
  `min_regime_fraction` set this assumption, `get_block_sizes` and `results['block_sizes']` show the
  blocks, and the docstring and the tutorial explain it.
  `homogeneity_test_kwargs` ('alpha', 'block_size', 'quantile',
  'min_block_count') and `weak_regime_test_kwargs` ('alpha', 'block_size',
  'cutoff') set the parameters of the two tests. Missing values and masks
  (array argument `mask`, or the mask and missing flag of a DataFrame) are
  allowed: a sample is left out of all tests if a variable is missing or
  masked, for time series at any lag up to 2 * tau_max, so that all tests
  use the same samples; blocks consist of the requested number of
  consecutive remaining samples (for 'space' and 'space-time' in box
  order: boxes in time order, then along a Hilbert curve in space), which
  also covers irregular regions. For time series with box-shaped blocks
  (grids, or `block_shape`) or with missing values, the blocks of all tests
  start at time step 2 * tau_max, so that blocks of tests with different
  maximal lags coincide; the resolution (`resolve()`) of the built-in
  patterns has the shape of the data. `hilbert_order(coords)` gives an ordering key
  for scattered locations (spatially compact blocks along a Hilbert curve);
  'space' blocks can be rectangles (`block_shape=(bh, bw)`). The
  preconfigured setups `run_hccd_temporal_regimes` and
  `run_hccd_spatial_regimes` of the reference implementation and its
  configuration classes remain for replacing single parts; they accept a
  numpy array or a tigramite `DataFrame` (a single dataset without masks
  and missing values). Integrated from the reference implementation by
  Martin Rabel (https://github.com/martin-rabel/Causal_GLDF, GPL-3.0).
  Changes compared to the reference implementation: the bridges to
  tigramite run on the 6.0 classes (`PCMCI`, `PCMCIplus`, `LPCMCI`,
  `PCalg`, `SVARFCI`) and notify the switch between the PC1 and the MCI
  phase; for IID data the PC algorithm and FCI are tigramite's (the bridge
  to causal-learn is not included); a block size can be given instead of
  the heuristic (the cutoff of the weak-regime test stays at the same
  number of standard deviations of the block scores); the indicator
  implication test uses `min_regime_fraction` (it used its default); the
  homogeneity, weak-regime and implication tests are calibrated on the
  blocks the pattern actually makes (binomial count for the actual number
  of blocks, score variance and cutoff for the actual block size; the 2-D
  squares of the reference implementation are larger than requested, and
  blocks that contain whole axes much larger), with unchanged results on the
  examples of the reference implementation. How the cutoff carries over to
  another block size depends on the test, so it is part of the
  hyperparameter interface (`IProvideHyperparamsForAcceptanceInterval.
  cutoff_for_block_size`; unchanged by default, rescaled in
  `Hyperparams_WeakInterval_ParCorr`); the block regression of the
  partial correlation uses the pseudo-inverse if a condition is constant
  within a block (previously an error); resolutions of spatiotemporal
  data are plotted as a map and a time series; runs
  on Python 3.10 and SciPy 1.10; the
  representing test of a model indicator is chosen with small conditioning
  sets first, as the code comment intends (previously the iteration order
  of a set); `state_graphs()` returns the graphs instead of raising; the
  maps of spatial indicator resolutions show high scores in the indicator
  color, as in the time series plots, with a colorbar.
- `plot_graph` has a new parameter `link_colors`, a dictionary from
  variable pairs `(i, j)` to colors for the links between these variables
  (in both directions and at all lags; used for the labeled union graphs of
  GLDF).
- **Exact projection of stationary graphs**
  (`tigramite/time_series_graph_projection.py`). `Graphs`/`CausalEffects`
  with `graph_type` in `{'stationary_dag', 'stationary_admg',
  'stationary_mag'}` and `OracleCI` now construct the *exact* finite marginal
  ts-ADMG on the window `[t - tau_max, t]` following Gerhardus et al.
  (arXiv:2310.05526, Algorithms 1 and 2: canonical ts-DAG, simple marginal
  ts-ADMG, finite latent projection). The common-ancestor sub-problem in the
  infinite stationary graph is decided exactly by a boolean VAR-reachability
  engine (`VARReachability`): the boolean path matrices form an eventually
  periodic sequence, so a cycle-detected finite scan is complete. This
  replaces the previous unsound `max_lag = 10*tau_max` heuristic search.
  Per-(variable, lag) `hidden_variables` are supported inside the window.
  The VAR-reachability algorithm, the finite marginal ts-ADMG and its MAG
  are formally verified in Lean 4; the Python implementation agrees with the
  verified Lean executable in differential tests on random graphs. See the
  module docstring. The MAG of a window is constructed by a reachability
  search.
- **Native ADMG support and stationary MAG support** in `Graphs` /
  `CausalEffects` (`graph_type='stationary_admg'`, `'stationary_mag'`,
  `'tsg_admg'`, `'tsg_mag'`), including validation of stationary MAG
  candidates (`check_stationary_mag`) and the MAG of a finite ts-ADMG
  (`tsg_mag_from_tsg_admg_array`).
- **`CausalEffects`**: `tau_max` (window for stationary graph types) added at
  the end of the constructor signature. Amenability gating: causal effect
  estimation checks `is_amenable(X, Y)` and returns `False` / raises with an
  informative message when the effect is not identifiable by adjustment.
  `_check_validity` returns `False` for `Z in (False, None)`.
- **`CausalMediation` with vector-valued variables** (`vector_vars`): X, Y,
  the mediators and the adjustment set can be vector-valued. The graph is
  defined on the variables; the fits use one variable per component.
  `predict_natural_direct_effect` takes one value per component of X and
  returns one value per component of Y (continuous components);
  `predict_natural_direct_effect_function` needs a scalar X. Before, a
  dataframe with `vector_vars` raised `KeyError`.
- **`CausalEffects.get_intervention_layout` and
  `build_intervention_data`**: the layout of `intervention_data`,
  `conditions_data` and the predicted effect, one entry (node, component)
  per column, and the array built from a dictionary `{node: values}`.
  Useful with vector-valued variables and several nodes in X.
- **Wright's path-coefficient estimator for vector-valued variables**
  (`CausalEffects.fit_wright_effect` / `predict_wright_effect` with
  `vector_vars`): path products are block Jacobians; the scalar case
  reduces exactly to the previous computation.
- **`OracleCI` population statistics**: for links with coefficients and
  linear functions (a Gaussian linear SCM; the noise variances are 1 unless
  `noise_variances` is given), `run_test` returns population partial
  correlations / CMI instead of 0/1 as test statistic, and
  `get_adjustment_information(X, Y, Z, S)` returns the adjustment information
  `J` of Runge (NeurIPS 2021). Vector variables via `vector_vars`, expanded
  with `expand_vector_vars=True` (opt-in) using `construct_array` semantics.
- **`PCMCIbase.run_optimize_alpha_of(method, pc_alpha, tau_max, **kwargs)`**:
  method-agnostic `pc_alpha` optimisation for `run_pcmciplus`,
  `run_jpcmciplus` and `run_pcalg` via `get_model_selection_criterion`,
  with `precomputed_results` reuse. `run_pcmciplus` / `run_jpcmciplus` with
  `pc_alpha=None` or a list dispatch to it. This also fixes a bug where
  `run_jpcmciplus` with a list of `pc_alpha` values re-ran plain PCMCI+
  (not J-PCMCI+) per alpha. For the score, conflicting (`x-x`) links are
  now oriented like undirected links instead of being dropped, and links
  of a circle component that is not chordal are oriented along the
  variable order instead of being dropped, so every adjacency of the
  result enters the score. For valid CPDAGs the chosen DAG is unchanged.
  For J-PCMCI+ the dummy nodes are not scored: they are exogenous by
  construction, and the components of a time dummy that are constant after
  the cut-off made the score `-inf` for every `pc_alpha`, so that always the
  first value was selected. A warning is issued if a score is not finite.
- **`get_model_selection_criterion`** (`pc_alpha` optimisation) for
  Gsquared and CMIsymb (multinomial likelihood of the parent
  configurations), RegressionCI (linear or multinomial logistic regression
  on the parents, discrete parents one-hot encoded), CMIknnMixed
  (cross-validated nearest-neighbour regression or classification, new
  argument `model_selection_folds`) and PairwiseMultCI (the inner test's
  score summed over the components of a vector variable). The conditioning
  `cut_off` is configurable for all tests so that scores are comparable to
  the array construction of the respective method. OracleCI raises a clear
  `NotImplementedError`.
- **Parallel CI-test resampling.** `CondIndTest` gained `n_jobs` (joblib)
  for the shuffle and bootstrap loops; scipy tree queries use a single
  worker per surrogate when `n_jobs != 1` to avoid oversubscription.
- **`generate_structural_causal_process`**: `linear_tail_threshold` blends
  every dependency function toward the identity for `|x| > threshold`
  (unit asymptotic slope, no offset) so that the linear-VAR stationarity
  test is rigorous; `ensure_stationarity=True` regenerates (up to
  `max_stationarity_attempts`) until `check_stationarity` passes. The first
  attempt uses `seed`; further attempts use seeds derived from `seed` and
  the attempt number, so that different seeds give different models
  (incremented seeds let neighbouring seeds end at the same model), and
  `seed=None` gives a random model. Parameters appended at the end of the
  signature. `dispersed_lags=True` spreads each cross-link over all its
  lags (lagged links `1..max_lag`, contemporaneous links `0..max_lag`),
  each with the drawn coefficient divided by the number of lags; not
  available with `'nonlinear'` functions. The default draws one lag per
  link, as before.
- **`plot_densityplots` with categorical variables** (`data_type`):
  categorical marginals are drawn as normalised bar plots, categorical-
  categorical pairs as heatmaps of joint frequencies with one cell per pair
  of levels (also for unequally spaced levels), and mixed pairs as
  conditional densities. As in the continuous panels, the column variable
  is on the x-axis and the row variable on the y-axis; axes are labelled
  with the levels. kdeplot-specific kwargs are filtered before being passed
  to `Axes.bar`.
- **`LinearMediation`/`Models`**: `_all_simple_paths` DFS replaces
  `networkx.all_simple_paths`; plotting uses an internal `_DiGraph` and
  circular layout (no networkx).
- **Frequency domain causal effects** (`tigramite/frequency_domain_effects.py`,
  class `FrequencyDomainEffects`) following Reiter et al. (arXiv:2305.11561,
  arXiv:2406.18191). An SVAR is fitted by OLS to user-given lag sets
  (`fit_model(all_parents)`), and causal effects between whole processes
  are estimated on the process graph: link and internal functions, path
  functions and their sums (direct, mediated and total effects), weighted
  path functions and spectral contributions, and the model-implied spectral
  density. Uncertainty is quantified by the delta method with exact
  analytical Jacobians and the block-diagonal OLS covariance: covariances
  (`get_path_functions_covariance`), Wald tests (`get_wald_test`, with the
  covariance rank as degrees of freedom, so that the real-valued functions
  at frequencies 0 and 0.5 are handled) and confidence intervals for the
  modulus (`get_confidence_interval`, smallest and largest norm over the
  confidence ellipsoid, computed by a bisection on the secular equation).
  Frequencies are in cycles per time step (0 to 0.5). Paths are node
  sequences; links that are not in the process graph raise an error, and
  `get_causal_paths` raises if a directed cycle lies on a route from cause
  to effect. Pure numpy/scipy (no scikit-learn needed); supports masks and
  multiple datasets. The docstring of `get_wald_test` states when the
  chi-square distribution does not apply (a link with a single lagged
  coefficient and own lags of the target, paths with an absent link); the
  test can then reject a true null hypothesis too rarely or too often.
- **`PCMCIbase.get_cpdag_from_dag(dag, link_assumptions=None)`**: the CPDAG
  (stationary time series essential graph) of a fully oriented stationary
  DAG template. Lagged orientations are kept, contemporaneous edges are
  reset to `o-o`, unshielded colliders are oriented and the result is
  closed under Meek rules R1-R4 with stationary tying. Contemporaneous
  orientations given in `link_assumptions` are kept as background
  knowledge (maximally oriented PDAG). The input is validated (lag-0 marks
  mirrored and acyclic, lagged marks `-->` only, agreement with
  `link_assumptions`); invalid templates raise `ValueError`.

### Fixes

- J-PCMCI+ scores only the system nodes in the `pc_alpha` optimisation.
  Context and dummy nodes get no parents in the final graph for any
  `pc_alpha`, and a context variable that is constant after the cut-off
  made the score -inf.
- Tutorials: equation labels (`\label`) that GitHub's renderer cannot
  display were removed, and figures no longer print matplotlib objects.
- `ParCorrMult(correlation_type='PCCA_WilksLambda')`: the canonical
  correlations were computed with a solver for symmetric matrices from a
  non-symmetric matrix, and the shuffle test counted the wrong tail (a
  smaller Wilks' lambda means stronger dependence). The analytic test now
  uses Bartlett's factor T - 1 - dim_z - (dim_x + dim_y + 1)/2.
- `PairwiseMultCI`: with `significance='fixed_thres'` the pre-step marked
  the dependent pairs as independent; the data types of added conditions
  were not passed on and accumulated over the pairs; a call changed
  `pre_step_sample_fraction` for all later calls, and with fewer than 10
  samples for the pre-step these samples were dropped.
- `PCMCIbase.build_link_assumptions`: a contemporaneous entry is now also
  set in the other direction (unless that is given itself). Before, a
  removed contemporaneous link was added again, and an oriented one raised
  an error about inconsistent link assumptions. A contemporaneous `''`
  says that i is not a parent of j (the link from j to i remains
  possible); with `''` in both directions the link is removed.
- LPCMCI: when making separating sets (weakly) minimal, the sets with the
  largest test statistic are kept, as described; before, the statistics and
  sets were not sorted together.
- `CMIknnMixed` with `estimator='MSinf'`, `knn_type='global'` and an integer
  `knn` raised an IndexError; an unknown `knn_type` now raises a ValueError.
- `generate_linear_model_from_data` failed for `T_data` shorter than the
  data with noise from the residuals, and ignored `mask_type`.
- `ParCorrWLS` ignored `return_null_dist` in the shuffle test.
- `get_block_length` returns at least 1. If the fit fails for a variable,
  this variable is skipped, as before; the warning and docstrings said
  that 5% of T is used.
- `Prediction.get_predictors` ignored `selected_targets` (predictors of all
  variables were estimated) and raised a KeyError when `selected_links` was
  given. Now only the selected targets get predictors, and with
  `selected_links` only the listed links are tested.
- `Models.get_residuals_cov_mean` raises a ValueError for `new_data`. It
  subtracted predictions on the new data from the fitted data.

- **`LPCMCI` with `link_assumptions` or `tau_min > 0` could orient a wrong
  head.** Rules ER-00-a and ER-00-b orient a collider over a non-adjacent
  pair while the links of the triple are not yet confirmed. This needs
  tests with the separating sets of the pair. A pair that is absent by
  assumption is never tested and has none; the tests were skipped and the
  collider was still oriented. With an oracle and true assumptions this
  happened rarely. The two rules now skip such triples, which are oriented
  later by ER-00-c and ER-00-d. Runs without `link_assumptions` and
  `tau_min` are unchanged. With background knowledge and data, a few edge
  marks can change, mostly at the earlier node of a lagged link.
- **`contemp_collider_rule='none'` oriented false colliders.**
  (1) PCMCI+, PC algorithm, J-PCMCI+: a pair that `link_assumptions`
  declare as absent is never tested. Its empty entry in the separating sets
  was taken for a separating set, and every unshielded triple over such a
  pair became a collider. Such a triple is now left unoriented and listed
  in `ambiguous_triples`.
  (2) J-PCMCI+: the collider phase got the separating sets of the system
  step only, in which pairs with a context or dummy node are not tested
  (C -> X0 -> X1 gave X0 <-- X1). It now gets those of all steps;
  `results['sepsets']` contains them.
  The rules `'majority'` (default) and `'conservative'` run their own tests
  and are unchanged.
- `link_assumptions` of `LPCMCI`: consistent assumptions could be rejected
  as containing a directed path to a non-ancestor, because the check
  compared the entries of a matrix inverse with zero (round-off). The check
  now uses a boolean transitive closure. An absent contemporaneous link
  (`''`) is accepted if the entry of the reverse direction is not
  specified.
- `PCMCI.run_pcmci`, `run_mci` and `get_lagged_dependencies` failed with
  `OracleCI` (`AttributeError: significance`).
- `OracleCI` rejected `observed_vars` given as a tuple or array.
- `run_bootstrap_of` and `run_sliding_window_of` left the dataframe
  modified (`bootstrap`, `reference_points`) when the method raised, so
  that later analyses failed or silently used one window. They also listed
  `run_pc_stable` (now `run_pc1_phase`) as valid methods, which always failed
  after all runs (`KeyError: 'val_matrix'`); these now raise a
  `ValueError` at the start.
- `ParCorrWLS` raised `IndexError` for a constant X or Y and `ValueError`
  for a dataframe with `data_type`.
- `PCalg.run_pcalg` tested `max_combinations + 1` conditioning sets per
  pair and cardinality in the skeleton phase. (PCMCI+ and J-PCMCI+ use
  `max_combinations` only in the PC1 phase and are not affected.)
- `DataFrame.construct_array` raised `TypeError` at `verbosity > 2` for a
  dataframe with `data_type`.
- **`RegressionCI` used wrong degrees of freedom with categorical
  variables.** The likelihood ratio statistic has as many degrees of
  freedom as free parameters are added by the tested variable: `k - 1` for
  a categorical variable with `k` categories and a continuous target,
  `(m - 1)(k - 1)` for two categorical variables. The number of one-hot
  columns `k` was used. The test then rejected true independences too
  rarely for a binary variable and too often for two categorical variables.
- **`RegressionCI` uses the F-test for a continuous dependent variable.**
  The likelihood ratio statistic was compared with its asymptotic
  chi-square distribution, which rejects true independences far too often
  when there are few samples per parameter. The F-test of the two nested
  linear regressions is exact for Gaussian errors, as in Tsagris et al.
  (2018). For continuous X and Y it gives the same p-value as ParCorr. The
  test statistic is unchanged; the p-values change slightly for many
  samples and strongly for few. With a categorical dependent variable the
  likelihood ratio test with the chi-square distribution is kept.
- `run_sliding_window_of` left out the last window that fits into the
  time series (e.g. 9 instead of 10 windows for T = 1000 and
  `window_length = window_step = 100`), and failed for `window_length = T`.
- For a contemporaneous link removed in the skeleton phase of PCMCI+ and
  the PC algorithm, `val_matrix` could contain the test statistic of an
  earlier test instead of the one belonging to the returned p-value. The
  graph and `p_matrix` are not affected.
- `link_assumptions` with `'<--'` or `'<?-'` for a lagged link were turned
  silently into `'-->'` and `'-?>'`, i.e. into the opposite direction (PCMCI,
  PCMCI+, the PC algorithm, J-PCMCI+). A lagged link can only point forward
  in time, so these now raise a `ValueError` that explains how to write the
  intended assumption. Invalid link types such as `'x-x'` were also turned
  into `'-->'` for lagged links; they now raise as well. `'o-o'` and `'o?o'`
  are still oriented by time order, and `'o->'` and `'o?>'` (as returned by
  `PCMCIbase.build_link_assumptions`) still mean `'-->'` and `'-?>'`. LPCMCI
  already checked this.
- An unknown `contemp_collider_rule` (e.g. `'Majority'`) was accepted and
  no collider was oriented; it raises a `ValueError`.
- `get_corrected_pvalues` failed for `LPCMCI` (`AttributeError`), and
  `run_bootstrap_of` could not be called for
  `run_pcalg_non_timeseries_data` (it required `tau_max`).
- `ParCorr`, `ParCorrMult`, `GPDC` and `GPDCtorch` failed for data of
  integer type (`UFuncTypeError`).
- `CMIknn(significance='analytic')` raised a `TypeError` instead of
  `NotImplementedError`; the univariate check of `RegressionCI` did not
  apply (wrong measure name); the default inner test of `PairwiseMultCI`
  was one object shared by all instances.
- `LinearMediation.get_joint_ce_matrix` was filled in reversed lag order;
  `get_joint_mce` failed for a list `k`, `get_mce` and `get_joint_mce` for
  numpy integers; `Models.get_residuals_cov_mean` assigned the predictions
  to the wrong variables if the keys of `all_parents` were not in
  increasing order; `get_general_fitted_model` failed with the default
  `Z=None`; `predict_full_model` before a fit raised a `TypeError`.
- `CausalEffects.check_optimality` raised a `TypeError` instead of
  returning `False` if no valid adjustment set exists.
- `causal_mediation`: for categorical X, M and Y the two columns of the
  natural indirect effect were returned as (before, after) instead of the
  documented (after, before). If no valid adjustment set exists, a
  `TypeError` was raised instead of the explanatory exception, and with
  `only_check_validity=True` the check failed instead of giving
  `valid=False`. If the optimal set does not exist, no valid adjustment set
  exists (Runge, NeurIPS 2021, Theorem 2), so no other set is tried. Three
  debug `print` calls were removed.
- Plotting:
  - `plot_mediation_graph` labelled links with `np.int64(1)` instead of
    `1` under NumPy 2.
  - `plot_timeseries(selected_variables=...)` plotted and labelled the
    first variables instead of the selected ones, failed for a single
    panel, and with missing values drew neither the mean line nor the grey
    fill of masked samples.
  - `save_name` together with `fig_ax` saved the current figure of pyplot
    instead of the given one (`plot_graph`, `plot_time_series_graph`,
    `plot_mediation_graph`, `plot_mediation_time_series_graph`).
  - `plot_time_series_graph` wrote a link (`'---'`) into the graph array
    of the caller if the graph had no links.
  - `setup_matrix(lag_array=...)`, `setup_scatter_matrix(plot_gridlines=
    True)`, scatter and density plots of integer data with a mask, and
    `write_csv` with integer values failed.
  - Docstrings: defaults that differed from the signatures; arguments
    without effect (`arrowhead_size`, `inner_edge_style`) are marked.
- **Constant variables in the conditional independence tests.** Before a
  test, rows of X, Y and Z without variation are removed (a constant X or Y
  gives `val=0`, `pval=1`). They were recognized by a computed standard
  deviation of exactly zero, which for some constant values is not the case
  (e.g., about 1e-17 for a row of 0.1, depending on the other rows). Such rows
  stayed in the test, and ParCorr, for example, returned `nan` or an
  arbitrary value. A row is now constant when all its values are equal.
  `run_test_raw` and `get_dependence_measure_raw` (tests on arrays) did not
  remove constant variables at all: with the rank transform of CMIknn, for
  example, a constant X became the sample index and could be found
  dependent on a Y with a trend. They now treat constant variables as
  `run_test` does.
- `ParCorr` returns nan for data with infinite values (warning TG102) with
  all supported SciPy versions; with older ones an error was raised.
- `RegressionCI` with a categorical variable among the regressors of a
  linear regression (e.g. X continuous and Y categorical): the design matrix
  with all one-hot columns and the intercept is rank deficient, and with
  older scikit-learn versions (e.g. 1.2) the linear regression could return
  a wrong fit for it. The test statistic was then too small and results
  could differ between runs. The fit now uses `numpy.linalg.lstsq`, which
  handles the rank deficiency. Results with current scikit-learn versions
  are unchanged.
- `_run_pc1_phase_single` (before `_run_pc_stable_single`) raised a
  `TypeError` with its default `link_assumptions_j=None` (issue #485). It
  now tests all lagged links from `tau_min` to `tau_max`.
- Meek rule R3 in the rule phase of PCMCI+, J-PCMCI+ and the PC algorithm
  (all `conflict_resolution` modes) was skipped only if the triples
  i_t o-o k_t --> j_t or i_t o-o l_t --> j_t were ambiguous; these are
  shielded (i_t o-o j_t) and never ambiguous. R3 relies on the unshielded
  triple k_t o-o i_t o-o l_t being a non-collider, which is now checked, as
  in the conservative PC algorithm (pcalg). This only matters for the
  `majority` and `conservative` collider rules at finite sample sizes; with
  a conditional independence oracle there are no ambiguous triples. In
  numerical experiments PCMCI+ results rarely changed.
- `ContextModel` (replaced by `structural_causal_process_ensemble` with
  `node_classification`): with `noises=None` all datasets had the same
  system noise (one seed for every dataset), so a system variable without
  context ancestors was identical in all datasets; `seed=None` (the
  default) raised `TypeError`; noises given as arrays, in the documented
  shapes, raised `ValueError` (and used the global random state). Each
  dataset now gets its own seed derived from `ensemble_seed`; noises must
  be callables.
- `Models.get_residuals_cov_mean` (used by
  `toymodels.surrogate_generator.generate_linear_model_from_data`)
  subtracted the predictions at the used time steps taken from a Python
  set, whose iteration order is not the time order when few time steps
  remain after missing values or masking. The residuals were then
  misaligned and their variance too large. The time steps are now kept in
  sample order. A model fitted with another `cut_off` than
  `'max_lag_or_tau_max'` raises a clear error instead of a broadcasting
  error.
- LPCMCI no longer modifies the `link_assumptions` dictionary passed to
  `run_lpcmci` (unspecified links were added to it as absent).
- GPDCtorch CUDA out-of-memory (issue #308, as proposed in pull request
  #501): `checkpoint_kernel` removed from the
  prediction context; the marginal log-likelihood is only evaluated when
  `return_likelihood=True`. After each GPU fit the model, likelihood and
  training tensors are released and the cyclic garbage collector is run,
  so GPU memory no longer accumulates across the many fits of a PCMCI run.
  The log-likelihood is returned as a Python float in both the CPU and the
  GPU branch (previously a 0-d torch tensor, left on the GPU).
- CMIsymb: removed the ineffective `numba.jit(forceobj=True)` decorator;
  the restricted permutation uses an O(1) boolean used-mask instead of
  `np.append` / linear membership tests, and no longer raises `IndexError`
  when all neighbours of a `z` combination are already used (the last
  neighbour is reused, as in CMIknn).
- Deprecations: `ddof` in `np.corrcoef` calls (pull requests #496 and
  #502), `np.Inf` -> `np.inf`,
  `pyplot.get_cmap` -> `matplotlib.colormaps`.
- `PCMCI.get_graph_from_pmatrix` ignored `link_assumptions`: the mask of
  absent links was applied with a no-op comparison (`==`) instead of an
  assignment, so links declared absent could appear in the returned graph
  whenever their p-value was below `alpha_level`. Absent links are now
  excluded.
- `plotting.write_csv(val_matrix=None)` raised `NameError`.
- `DataFrame.construct_array`:
  - A lag beyond the samples cut off at the beginning (e.g. a lag larger
    than `tau_max` with `cut_off='tau_max'`) indexed before the start of the
    time series, which numpy silently wraps around to its end, so samples
    from the end of the series were used. This now raises a `ValueError`.
  - With `remove_missing_upto_maxlag=True`, the samples after a missing
    value were removed by sample position instead of time step, which
    removed too many time steps for non-consecutive `reference_points` and
    arbitrary ones with bootstrap; a missing value within `max_lag` time
    steps of the end raised `IndexError`. Both now work in time steps.
  - Passing `data_type` raised `TypeError`.
  - `use_indices_dataset_dict` (used samples, stored by `Models` as
    `used_indices`) held only the last dataset; it now holds every dataset.
  - Block bootstrap never drew the last possible block start, so the last
    sample never entered a bootstrap sample.
  - With bootstrap and `remove_missing_upto_maxlag=True`, the time steps
    after a missing value were only excluded if the missing value itself was
    drawn. They are now excluded on the time series before resampling, so a
    draw only contains samples that are valid without bootstrap.
  - `cut_off='2xtau_max_future'` with a lag beyond `2 * tau_max` failed with
    a bare `AssertionError`; it raises a `ValueError` with an explanation.
  - Restructured into small helpers (node preparation, cut-off, reference
    points, bootstrap draw, gathering, valid samples). The samples are
    gathered by one index operation per row on the flattened data, and
    selecting and concatenating copies are skipped when not needed, which
    makes `construct_array` faster. On random configurations (masks,
    missing values, vector variables, multiple datasets, reference points,
    bootstrap, all cut-offs) the results are identical to the previous
    implementation apart from the changes above.
  - The conditional independence tests build their arrays faster: constant
    rows are found by comparing values instead of computing standard
    deviations (see Fixes), and the node checks no longer convert the nodes
    four times. PCMCI, PCMCI+ and LPCMCI run faster; the results on
    non-constant data are identical.
- Tests: `test_parcorr_wls_on_heteroskedastic_data` and
  `test_std_approximation` were each defined twice, so the variants for
  parent-dependent heteroskedasticity never ran. They now run under
  separate names; the weight test goes through `_get_array` and checks the
  correlation with the true standard deviations, which detects the
  misalignment above.
- `toymodels.structural_causal_processes.dag_to_links`,
  `Graphs.get_dict_from_graph` and `PCMCIbase.graph_to_dict` returned numpy
  integers (and numpy strings), which print as `np.int64(0)` on NumPy 2. They
  now return plain Python `int` and `str`.
- J-PCMCI+ tutorial: the model equations and the text named the wrong latent
  and observed context variables. PCMCI vs FullCI tutorial: the
  high-dimensional example was commented out while the text referred to its
  results; it runs again. It now reports autodependencies and cross-links
  separately and uses the same plot threshold in both sections.
- Missing values and masking tutorial: the plotting helper used the
  variable names of an earlier example, and the cell that switches the mask
  gave a different mask when run twice. The tutorial now also says how the
  other methods handle masks and missing values.
- Tutorials: unused imports removed; all notebooks use the standard
  `python3` kernel. Two examples with random data are seeded, so that their
  output matches the text. In the climate case study the bootstrap interval
  of the adjustment estimate was the difference of the interval bounds of
  the two predictions; it is now the interval of the bootstrapped effect,
  and the text compares it correctly with the path method.
- Causal effect, linear mediation, bootstrap and sliding window tutorials:
  typos fixed; the model equations of the linear mediation tutorial match
  the simulated model; the example time series graph is commented row by
  row; the "Checks" section explains why nodes without proper causal paths
  can be removed from X and Y; the bootstrap tutorial cites the published
  paper (CLeaR 2024). In the sliding window tutorial the text gave the
  wrong window length, the analysis of the whole time series was commented
  out, and the weak link was found in all windows although the text said
  otherwise; the link is now weaker, so that the link frequency shows it.
- `Models.get_general_fitted_model` passed a single target to scikit-learn
  as a column vector, which gave a `DataConversionWarning` for estimators
  such as `MLPRegressor` and `LogisticRegression` (also in
  `CausalEffects`). The target is now passed as a 1d array; predictions
  for a single target have the shape `(T, 1)` for all estimators.
- Tutorials: all start with the same short introduction to Tigramite and
  a link to the review paper on causal inference for time series (Nature
  Reviews Earth & Environment, 2023), followed by the topic and the main
  paper of the tutorial. The PCMCI paper is only cited where PCMCI is the
  topic. The overview tutorial and the `plot_graph` docstring explain that
  autodependencies are shown by the node color, so they are not visible in
  a plot without `val_matrix` (e.g., of a true graph);
  `show_autodependency_lags=True` writes their lags under each node.
- `ParCorrMult._get_single_residuals(return_means=True)` used
  `np.fastCopyAndTranspose`, which was removed in NumPy 2.0.
- `toymodels.non_additive.Model.Intervene`: constant interventions were
  bound late inside a loop, so every constant took the value of the last
  intervention passed.
- Notebooks: `%`-formatting of shape-(1,) slices of `predict_wright_effect`
  results raised `TypeError` on NumPy >= 2 (climate case study and general
  causal effect tutorial).
- Docstrings: rst warnings cleared (undefined `[1]_` footnotes, unreferenced
  citations, indentation errors); `tests/test_pcmci_construction.py` no
  longer imports `distutils` (removed in Python 3.12).
- CMIknnMixed: the shuffle significance test added tie-breaking noise to
  (and transformed) the caller's array in place. It now works on a copy.
- J-PCMCI+ (issue #503): two observed context nodes adjacent at lag 0 after
  step 1, with a dummy node present, made `add_found_context_link_assumptions`
  write `-->` in both directions of the pair, so `run_jpcmciplus` raised
  "Inconsistent link assumptions". Such pairs are now marked `o-o`.
- `Graphs` used standalone (not via `CausalEffects`): `hidden_variables`
  was not stored, so the latent projection raised `AttributeError`, and for
  the `tsg_*` graph types `tau_max` was not taken from the graph shape. The
  cycle error message of the latent projection raised `TypeError`
  (`str(i, -taui)`).
- Graph search results (e.g. `get_optimal_set`) are plain Python ints
  instead of numpy integers.
- `CausalEffects` without a causal path from X to Y: `predict_total_effect`
  raised `AttributeError` (the dataframe was not stored by the early return
  of `fit_total_effect`), and `fit_bootstrap_of` failed on the missing
  model. Without a causal path the prediction of `predict_total_effect` and
  `predict_wright_effect` is now the mean of Y, E[Y] (with conditions S:
  E[Y | S = s], fitted with the estimator of the fit), with the shape of a
  fitted prediction. Before 6.0 it was zero, which is not the prediction
  under an intervention on X.
- `CausalEffects.predict_total_effect` with vector-valued conditions S
  (`vector_vars`) raised `ValueError`: `Models.get_general_prediction`
  compared `conditions_data` with the number of nodes in S instead of the
  number of components. If the nodes of X, Y and S share components of
  vector-valued variables, `fit_total_effect` now raises a clear error that
  names the component and the nodes. Before, shared components were removed
  silently: the widths of `intervention_data` and the data did not match,
  and a component shared by X and Y gave a wrong effect. Components of the
  adjustment set that also belong to X, Y or S are left out of the
  adjustment set, as before, now with a warning.
- `ParCorrWLS.get_confidence` raised `IndexError` when `expert_knowledge`
  named a heteroskedasticity-inducing parent (parent data stored by position
  but looked up by `(var, lag)`).
- `ParCorrWLS` with parent-dependent heteroskedasticity (`expert_knowledge`
  naming a parent `(var, lag)`): the parent values were aligned with the
  residuals only when X or Y was at lag 0. For lagged X or Y, as in every
  lagged link test of PCMCI, the estimated weights were unrelated to the
  parent. The parent row is now shifted by the lag of the variable. This
  changes results of ParCorrWLS with a parent in `expert_knowledge`; time-
  dependent heteroskedasticity and `gt_std_matrix` are unaffected.
- `ParCorrWLS` with several datasets, missing values or masks: the windows
  for the standard deviations ran over the remaining samples as if they
  were consecutive, so a window could mix samples of different datasets or
  of distant times. The windows now stay within one dataset and follow the
  time order. The value of a heteroskedasticity-inducing parent is read at
  the time of the sample, also when samples are missing.
- `ParCorrWLS`: four further defects made the test reject true
  independences too often, in some cases far too often. In numerical
  experiments with heteroskedastic data the false positive rate is now
  close to the nominal level.
  - (Issue #505.) The weighted regression of X and Y on Z had no intercept, so a nonzero
    mean of X and Y stayed in the weighted residuals as weights times mean
    and correlated them. The regression now includes an intercept, also
    without conditions.
  - With `robustify=True` the weights were estimated on the original data but
    applied after the transformation to normal marginals, which
    over-corrects. They are now estimated on the transformed data. `robustify=True` together with `gt_std_matrix` raises a
    `ValueError`, since the given standard deviations refer to the original
    scale.
  - The standard deviations were estimated from a trailing window: for
    time-dependent heteroskedasticity the mean of the absolute residuals of
    the preceding `window_size` samples (lagging behind a trend; the first
    `window_size - 1` samples got weight 1), for parent-dependent
    heteroskedasticity of the samples with the next smaller parent values.
    The window is now centred, i.e. the `window_size` samples closest in time
    or in the parent value, as documented. Before, a fast trend in the
    variance gave too many false positives.
  - Without conditions Z, the parent-dependent branch smoothed the residuals
    in time order and ignored the parent. The weight estimation regressions
    now also include an intercept.
  In addition, `_get_array` no longer appends the heteroskedasticity-inducing
  parents to the caller's list `Z`, and the weights are applied elementwise
  instead of through a T x T diagonal matrix (memory O(T) instead of
  O(T^2)).
- Plotting: the documented `alpha` (opacity) of the graph plots was passed to
  the network drawing as `node_alpha` but ignored by the nodes; a float
  value was reset to 1.0. Nodes now use it (default 1.0 unchanged).
- GPDC/GPDCtorch: the distance correlation is computed by the new module
  `independence_tests/distance_correlation.py` (O(n log^2 n), numpy only)
  instead of the `dcor` package, which also pulled in numba. Values equal
  `dcor.distance_correlation` up to floating point rounding (~1e-14).
- `Graphs._check_path` computes mediators only for causal / non-causal
  path searches, not for `path_type='any'` (used in the search for the
  optimal adjustment set). This makes the search faster.
- CMIknn `null_fit='gamma'`: the three-parameter Gamma is fitted to the
  surrogates by the method of moments instead of maximum likelihood. The
  maximum-likelihood fit is unbounded as `loc` approaches the smallest
  surrogate and could return large p-values for statistics far above all
  surrogates. A null without right skew is fitted by a normal.
- GPDC/GPDCtorch model selection (`get_model_selection_criterion`, used to
  optimise `pc_alpha`): an empty parent set scored `inf`, so a `pc_alpha`
  that left any variable without parents could never be selected. It now
  gets the log marginal likelihood of the white-noise GP. GPDCtorch
  evaluated its score in eval mode, i.e. the fit of the posterior to the
  training data rather than the marginal likelihood, which under-penalised
  additional parents; it now uses the marginal likelihood like GPDC.
- LPCMCI verbose output: the message for removing an ancestor in the
  contemporaneous ancestry update printed the wrong variables.

- `RPCMCI` (Regime-PCMCI): the `verbosity` argument was reset to 0 by the
  PCMCI constructor. With missing values every annealing failed and the
  run returned None; missing values now raise a `ValueError`, as the
  regime assignment needs residuals at all time steps. When no annealing
  finishes without error, a warning explains the usual causes (it was a
  printed line); it is issued for every such run.

### Documentation and code quality

- **Spelling and grammar** corrected in docstrings, comments, error
  messages and the tutorials.
- **One implementation per function.** Code that existed in several
  copies now exists once, and the other places call it (results are
  bit-identical; checked on the functions, the tests and PCMCI+, LPCMCI,
  SVAR-FCI and SVAR-RFCI end to end): `get_acf` / `get_block_length`
  (`data_processing`; also used by the CI tests and re-exported by
  `toymodels.surrogate_generator`), link reversal, `links_to_graph` /
  `get_graph_from_dict` and the lag range of a links dictionary (new private
  module `tigramite/_link_utils.py`; `toymodels.structural_causal_processes`
  re-exports `links_to_graph` and `_get_minmax_lag`), the regression
  residuals of ParCorr, RobustParCorr and ParCorrMult, the t-test of ParCorr
  and RobustParCorr, the restricted permutation of CMIknn and CMIknnMixed,
  the null distributions, significance tests and model selection score of
  GPDC and GPDCtorch (`independence_tests/_gpdc_common.py`), and OracleCI's
  time series DAG. Copies of inherited methods were removed
  (`_reverse_link` in LPCMCI, SVARFCI, SVARRFCI; `_dict_to_matrix` in
  SVARFCI, SVARRFCI; `_get_p_value` in CMIknnMixed). Small differences
  between copies were resolved in favour of the more careful one: a failed
  block-length fit warns instead of printing, zero coefficients of any
  numeric type count as absent links, and the restricted permutation of
  CMIknnMixed no longer indexes past a neighbour list shorter than
  `shuffle_neighbors`.
- **Shared graph helpers of LPCMCI, SVAR-FCI and SVAR-RFCI.** The 20 helper
  methods that were identical in at least two of the three (links and
  separating sets, triples and quadruples, discriminating paths, link
  assumption checks, graph initialisation) are now in the mixin
  `tigramite/_pag_common.py`, and the 9 methods identical in SVAR-FCI and
  SVAR-RFCI (link assumptions, bookkeeping of test statistics and p-values)
  in `further_methods/_svar_common.py`. Methods that differ between the
  algorithms (removal phases, orientation rules) stay in their classes. The
  three modules shrink from 8600 to 6300 lines plus 900 shared lines; the
  outputs are bit-identical (checked over many configurations of tau_min,
  pc_alpha, latent variables, link assumptions, algorithm options and
  oracle tests).
- Migration guide `docs/upgrading_to_6.md` (*Upgrading from 5.2 to 6.0*).
- API documentation for `PCMCIbase`, `CMIknnMixed`, `PairwiseMultCI` and the
  projection module `time_series_graph_projection`. Every documented public
  function has a numpydoc Parameters section; the `LPCMCI.run_lpcmci`
  parameters moved from the class docstring to the method. Attributes
  render as instance variables (`napoleon_use_ivar`), which removes the
  ambiguous cross-reference warnings. `scripts/check_docstring_params.py`
  audits docstrings against signatures; the manually triggered Docs
  workflow runs it with `--strict`.
- The docstrings of `check_stationarity`, `generate_structural_causal_process`
  and `structural_causal_process` state when the analytic stationarity test
  applies (functions that behave like the identity for large `|x|`, e.g.
  with `linear_tail_threshold`) and that `nonvalid=False` does not prove
  stationarity.
- The `links_coeffs` format in the `fit_wright_effect` docstring is
  corrected (triples as in the toy-model `links`; block matrices for
  `vector_vars`).
- PCMCI+ citation: the docstrings refer to the corrected version of the
  paper, https://arxiv.org/abs/2003.03685v3, which describes the algorithm
  as implemented.
- J-PCMCI+ citation: Günther, Ninad, Runge, UAI 2023, PMLR 216:766-776.
- `run_bootstrap_of` and the bootstrap aggregation cite Debeire et al.,
  CLeaR 2024, PMLR 236:979-1007 (Bagged-PCMCI+); also in the README.
- New tutorial on `pc_alpha` optimisation (`run_optimize_alpha_of`); the
  PCMCI+ tutorial explains the CPDAG (`get_cpdag_from_dag`). New tutorials on
  population statistics of
  `OracleCI` (`noise_variances`, `get_adjustment_information`), the exact
  projection of stationary graphs, Wright's method for vector-valued
  variables, frequency domain causal effects, and suggestions for `tau_max`
  and the conditional independence test (`tigramite.autoconfig`), which is
  also mentioned in the causal discovery overview tutorial, PCMCI-Omega
  for semi-stationary time series, a tutorial on GLDF (parts ported
  from the reference implementation), and causal discovery with
  endogenous context variables (PAC-PCMCI+, SAC-PCMCI+).
- Removed unused imports and local variables throughout the package, and a
  commented-out legacy block in `Graphs._get_latent_projection_graph`.
- Removed the `if __name__ == '__main__':` test blocks at the end of the
  modules (examples are in the tutorials), the unused private class
  `toymodels.structural_causal_processes._Logger`, and resolved or removed
  the TODO and FIXME comments. File headers name the authors of each module
  and no longer contain e-mail addresses (please use GitHub issues).
- `DataFrame` checks `vector_vars`: keys 0, ..., N-1, at least one
  component per key, components (i, lag) with a column index i of the data
  and lag <= 0. Invalid entries raise a `ValueError`. A list of component
  lists is read as the dictionary with keys 0, ..., N-1.

### Packaging / repository

- Version `6.0.0.0`, available as `tigramite.__version__`; `setup.py`
  `INSTALL_REQUIRES = numpy>=1.26, scipy>=1.10.0, six, joblib>=1.2.0` (tested with NumPy
  1.26 and 2.x); extras no longer list numba; `python_requires=">=3.10"`,
  so pip does not install 6.0 on older Python versions; classifiers for
  Python 3.10-3.13 and "Development Status :: 5 - Production/Stable". The license is declared as
  the SPDX expression `GPL-3.0-or-later` (PEP 639); the unused custom
  `build_ext` command and the `test_suite`/`tests_require` options were
  removed from `setup.py`. `license.txt` is included in the sdist and the
  wheel (`license_files`). A `pyproject.toml` declares the build system
  (setuptools 77 or newer, needed for the SPDX license); the package
  metadata stay in `setup.py`.
- `.github/workflows/pypi.yml` builds the sdist and wheel and uploads them to
  PyPI (trusted publishing) when a GitHub release is published. Pre-releases
  are skipped, the release tag must match the version in `setup.py`, and a
  version already on PyPI is skipped. Uploads by hand with
  `scripts/release_on_pip.sh` are unaffected.
- Sphinx documentation build via GitHub Actions (`.github/workflows/
  docs.yml`, `.readthedocs.yaml`, `docs/requirements.txt`); committed build
  artefacts removed from `docs/`. Travis CI configuration removed.
- The documentation at https://jakobrunge.github.io/tigramite/ is built and
  deployed by `.github/workflows/pages.yml` on pushes to `master` (GitHub
  Pages source: GitHub Actions) instead of from committed HTML.
- Zenodo metadata (`.zenodo.json`) for archiving releases with a DOI.
- README links to the migration guide, changelog and tutorials are absolute,
  so they also work on PyPI.
- Tutorial files lost the prefix `tigramite_tutorial_` (for example
  `tutorials/causal_discovery/pcmciplus.ipynb`). All links in the README,
  the tutorials and the code point to the new names; three links that
  pointed to old paths (the removed basics tutorial, and the PCMCI+ and
  missing-values tutorials before they moved into folders) are fixed.
- The tutorials and the README no longer say "high-quality plots".
- The Jupyter widget GUI (`gui/`, PCMCI and PCMCI+ only) is removed; the
  new GUI is `tigramite.gui` (see New features). `setup.py` has the extra
  `gui` and the command `tigramite-gui`; the Pages workflow also builds the
  browser GUI.

### Tests added

`test_results_and_warning_codes.py`,
`test_conflict_resolution_automatic.py`, `test_pc1_phase_convergence.py`,
`test_distance_correlation.py`, `test_gpdc_model_selection.py`,
`test_model_selection.py`, `test_autoconfig.py`, `test_cmiknn_null.py`,
`test_dag_from_cpdag.py`, `test_regressions_ci_tests_and_wrappers.py`,
`test_regressions_discovery_methods.py`,
`test_regressions_models_and_effects.py`, `test_regressions_pag_methods.py`,
`test_plotting_regressions.py`, `test_lag_zero_links_intervals_descendants.py`,
`test_lpcmci_background_knowledge.py`, `test_svarrfci_corrections.py`,
`test_adjustment_validity_graph_order_contexts.py`,
`test_robust_parcorr_scores.py`, `test_mag_construction_reachability.py`,
`test_oracle_window_on_demand.py`, `test_collider_rule_none.py`,
`test_max_conds_dim_collider_phase.py`, `test_pcmci_omega.py`,
`test_gldf.py`, `test_gui.py` (every method through the GUI core, the
downloaded script reproduces the run, file formats, link assumptions,
ensembles, graph editing and drawing, causal effects, app tests with Streamlit's
AppTest), `test_endogenous_contexts.py` (context-specific graphs,
the samples of the context-specific tests, selection bias of a naive split,
several context variables, missing values), `test_total_effect_vector.py` (vector-valued X, several
nodes in X, both together, and vector-valued conditions), the same cases
for Wright's method in `test_wright_vector.py` (all three methods, lagged
mediation, several Y, bootstrap), `test_causal_mediation_vector.py`
(vector-valued X, M, Z and Y in `CausalMediation`),
`test_provable_projection.py` (OracleCI d-separation, VAR reachability,
set-valued queries with hidden variables and contemporaneous links,
common ancestors in ts-DAGs and ts-ADMGs including long-period graphs,
window marginals with unobserved components, and stationary-MAG
ancestrality, all against an explicit unrolling of the infinite graph),
`test_amenability.py`, `test_oracle_population.py`,
`test_oracle_adjustment_info.py`, `test_oracle_vector_vars.py`,
`test_wright_vector.py`, `test_model_selection_cutoff.py`,
`test_generate_scp_stationarity.py`, `test_density_categorical.py`,
`test_construct_array.py`, `test_regressions_parcorr_and_graph_helpers.py`,
`test_generate_scp_link_budget.py`, `test_get_cpdag_from_dag.py`,
`test_jpcmciplus_context_context_lag0.py`, `test_frequency_domain_effects.py`
(OLS, path functions, finite-difference delta method, brute-force norm
range over ellipsoids, spectral density against the autocovariances, trek
rule, Monte Carlo size and coverage), `test_optimality_runge2021.py`
(`check_optimality` on the graphs of Fig. 2 of Runge, NeurIPS 2021, and on
random ADMGs against the asymptotic variances of all valid adjustment sets), a J-PCMCI+ `pc_alpha`
optimisation test, a GPDCtorch L-BFGS `polyinterp` NumPy-2 test, and
`test_method_classes.py` (class layout, equivalence of the deprecated
`PCMCI` entry points with the new classes, wrapper errors).
