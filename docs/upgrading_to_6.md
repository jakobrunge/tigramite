# Upgrading from 5.2 to 6.0

Tigramite 6.0 changes several defaults and fixes bugs that affected results.
**Analyses run with 5.2 are not expected to reproduce exactly with 6.0**, even
with the same data, parameters and random seed. This page lists every change
that can alter your results or break existing code, who is affected, and how
to get the previous behaviour back where that is possible. The full list of
changes is in the [changelog](https://github.com/jakobrunge/tigramite/blob/master/CHANGELOG.md).

## At a glance

| Change | Affects | Previous behaviour |
| :-- | :-- | :-- |
| Default significance level 0.01 for all discovery methods | `alpha_level` of `run_pcmci`, `run_mci`, FullCI, BivCI and the print helpers; `pc_alpha` of LPCMCI | 0.05: pass `alpha_level=0.05` / `pc_alpha=0.05` |
| `pc_alpha` optimisation scores with BIC | `run_optimize_alpha_of`, PCMCI+ / J-PCMCI+ with `pc_alpha=None` or a list | AIC: pass `criterion='aic'` to `run_optimize_alpha_of` |
| `corrected_aic` argument removed | `get_model_selection_criterion` of ParCorrMult, ParCorrWLS, RobustParCorr | use `criterion='corrected_aic'` or `'aic'` |
| CMIknn default `knn=0.1` | all uses of `CMIknn` without an explicit `knn` | 0.2: pass `knn=0.2` |
| Empty Z in CMIknn / CMIknnMixed: plain permutation | p-values of tests without conditions (e.g. the first PC1 step) | block shuffle: pass an integer `sig_blocklength` |
| Default `conflict_resolution='automatic'` | PCMCI+, J-PCMCI+, `run_pcalg`, `run_pcalg_non_timeseries_data` | `conflict_resolution=True` |
| `contemp_collider_rule='none'` with the default warns and uses `conflict_resolution=True` | same methods | unchanged results; pass `conflict_resolution=True` to silence the warning |
| PC1 convergence fix | every method that runs `run_pc1_phase` (PCMCI, PCMCI+, J-PCMCI+, RPCMCI) | not restorable (bug) |
| CMIknn `null_fit='gamma'` fitted by the method of moments | p-values with `null_fit='gamma'` | not restorable (the maximum-likelihood fit was unreliable) |
| New random-number scheme for shuffle tests and bootstrap | p-values and confidence intervals of shuffle/bootstrap tests | not restorable |
| ParCorrWLS weights and regression | all uses of `ParCorrWLS` | not restorable (bugs) |
| `construct_array` raises for lags beyond the cut-off; missing-value removal in time steps | direct calls of `construct_array`; `remove_missing_upto_maxlag=True` with non-consecutive `reference_points` or bootstrap | not restorable (bugs) |
| `get_graph_from_pmatrix` honours `link_assumptions` | users of `get_graph_from_pmatrix` | not restorable (bug) |
| Contemporaneous links decided on the symmetrised p-value | lag-0 links of BivCI (PCMCI only with different `max_conds_py` / `max_conds_px`) | not restorable (the graph contradicted the returned p-values) |
| Fisher z confidence intervals | `conf_matrix` of ParCorr, RobustParCorr, ParCorrWLS with `confidence='analytic'` | not restorable (the previous intervals were too narrow); `confidence='bootstrap'` is unchanged |
| Nodes of Y that are not descendants of X are removed | `CausalEffects` with several nodes in Y: `listY`, shape of predicted effects | pass only descendants of X as Y |
| LPCMCI collider rules with background knowledge | `run_lpcmci` with `link_assumptions` or `tau_min > 0` (a few edge marks) | not restorable (wrong heads were possible) |
| RobustParCorr normal scores from ranks / (n + 1) | all values, p-values and scores of `RobustParCorr`; `ParCorrWLS(robustify=True)` | not restorable (the largest sample of every variable was an outlier; too many false positives) |
| Adjustment sets checked for forbidden nodes and given S | `fit_total_effect(adjustment_set=...)` with a set that contains a mediator or a descendant of Y | `ignore_identifiability=True` |
| `order` of time series graph plots applied as documented | `plot_time_series_graph`, `plot_mediation_time_series_graph` with an `order` that is not a swap of pairs | pass the inverse permutation |
| Contexts act during the transient | data of `structural_causal_process_ensemble(..., node_classification=...)` | not restorable |
| `max_conds_dim` also limits the collider phase | PCMCI+, J-PCMCI+, PC algorithm with a finite `max_conds_dim` and the collider rule `'majority'` or `'conservative'`: orientations of contemporaneous links (fewer tests, `p_matrix` and `val_matrix` unchanged) | not restorable; with `max_conds_dim=None` nothing changes |
| Collider rule `'none'` with pairs that were never tested | PCMCI+, PC algorithm, J-PCMCI+ with `contemp_collider_rule='none'` and absent links in `link_assumptions`; J-PCMCI+ with `'none'` | not restorable (false colliders) |
| RegressionCI degrees of freedom | p-values of `RegressionCI` with categorical variables | not restorable (bug: true independences were rejected too rarely for a binary variable and too often for two categorical variables) |
| Tests with fewer than one degree of freedom (T - dim < 1) return p = nan | all tests other than ParCorr, RobustParCorr, ParCorrWLS, ParCorrMult and PairwiseMultCI (which did so before); links tested with too few samples are removed and listed in `results['untestable_links']`, with a `TooFewSamplesWarning` | not restorable (some tests returned spurious small p-values) |
| Model selection scores of saturated models are inf | `get_model_selection_criterion`, `pc_alpha` optimisation and TS-BOSS for very short time series | not restorable (saturated models won) |
| RegressionCI: F-test for a continuous dependent variable | p-values of `RegressionCI` with a continuous X or Y (slightly for many samples, strongly for few) | not restorable (the chi-square approximation rejected true independences far too often for few samples) |
| `'<--'`, `'<?-'` or an invalid type for a lagged link in `link_assumptions` raise | PCMCI, PCMCI+, PC algorithm, J-PCMCI+, TS-BOSS, PCMCI-Omega, PAC-/SAC-PCMCI+ | not restorable (5.2 silently used the opposite direction); write `'-->'` / `'-?>'` under the effect variable |
| `run_sliding_window_of` includes the last window that fits | number of windows, summary results | not restorable (bug); to get the previous windows drop the last one |
| Exact projection of stationary graphs | `Graphs` / `CausalEffects` with stationary graph types, `OracleCI` | not restorable (heuristic was unsound) |
| `OracleCI` answers on exact finite graphs | `OracleCI` queries deeper than `2 * tau_max` (5.2 used a heuristic that could be wrong) | not restorable; such queries are answered exactly, on a graph built on first use |
| `OracleCI` returns population statistics as values | `val_matrix` of oracle runs with links given with coefficients and linear functions (graphs and p-values unchanged) | pass structure-only links `{j: [(i, -tau), ...]}` for 0/1 values |
| `check_stationarity` reduces contemporaneous links | processes with contemporaneous links | not restorable (bug) |
| Link budget of `generate_structural_causal_process` | toy models with `L > N(N-1)/2` | not restorable |
| One class per discovery method | `PCMCI.run_pcmciplus`, `run_pcalg`, `run_pcalg_non_timeseries_data`, `run_fullci`, `run_bivci` | still works, with a `DeprecationWarning`; use `PCMCIplus`, `PCalg`, `FullCI`, `BivCI` |
| `run_pcalg_non_timeseries_data` replaced | calls of `run_pcalg_non_timeseries_data` (on `PCMCI` or `PCalg`) | still works, with a `DeprecationWarning`; use `PCalg(...).run_non_timeseries_version_of('run_pcalg', dict(pc_alpha=...))`, which also runs the other methods on data without time order |
| `run_pc_stable` renamed to `run_pc1_phase` | calls of `run_pc_stable` | still works, with a `DeprecationWarning` |
| `toymodels.context_model.ContextModel` removed | code generating J-PCMCI+ context models | use `structural_causal_process_ensemble(..., node_classification=...)` |
| `data_processing.var_process` and `data_processing.structural_causal_process` removed | old imports of the toy models (in 5.2 they only printed a pointer and returned `None`) | import from `tigramite.toymodels.structural_causal_processes` |
| Wright's method fits an intercept | `predict_wright_effect` values (effects, i.e. differences of predictions, unchanged) | not restorable; use the difference of the predictions for x = 1 and x = 0 as the effect |
| Prediction without a causal path is E[Y] (or E[Y \| S]) | `predict_total_effect`, `predict_wright_effect` when X has no causal path to Y | not restorable (zero was not the interventional prediction) |
| Warning messages start with a code, e.g. `[TG201]` | `warnings.filterwarnings(message=...)` that match the start of a message; new warnings TG101, TG102, TG201, TG202, TG203, TG301 | filter by category, or by code: `message=r'\[TG201\]'` |
| Discovery results are `CausalDiscoveryResult` objects (a `dict` subclass, same keys and values) | code that checks `type(results) is dict` | use `isinstance(results, dict)` |
| Removed private helpers, new dependencies | code calling private methods; installation | see below |

## Causal discovery

### One default significance level

The final significance level now defaults to 0.01 for every discovery
method. This changes the default `alpha_level` of `run_pcmci`, `run_mci`,
`get_lagged_dependencies`, `run_fullci`, `run_bivci` and of the helpers
`print_significant_links`, `return_significant_links` and `print_results`,
and the default `pc_alpha` of `run_lpcmci` (all previously 0.05). PCMCI+,
J-PCMCI+, the PC algorithm and RPCMCI already used 0.01. With the lower
level, PCMCI, FullCI, BivCI and LPCMCI report fewer links. To reproduce
results obtained with the old default, pass it explicitly:

```python
results = PCMCI(dataframe, cond_ind_test).run_pcmci(
    tau_max=tau_max, alpha_level=0.05)
```

The condition-selection level `pc_alpha=0.2` of `run_pcmci` and
`run_pc1_phase` is a different quantity (a liberal pre-selection) and is
unchanged.

### `pc_alpha` optimisation scores with BIC

With `pc_alpha=None` or a list of values, PCMCI+, J-PCMCI+ and
`run_optimize_alpha_of` choose `pc_alpha` by the model selection score of the
resulting graph. This score is now BIC (previously AIC). AIC rewards
additional links and in numerical experiments almost always chose the
largest value offered. To get the previous choice:

```python
results = pcmciplus.run_optimize_alpha_of(method='run_pcmciplus',
                                          pc_alpha=None, tau_max=tau_max,
                                          criterion='aic')
```

`get_model_selection_criterion` of all tests now has the signature
`(j, parents, tau_max=0, criterion='bic', cut_off='2xtau_max')`. ParCorr's
default criterion changed from AIC to BIC, and the argument `corrected_aic`
of ParCorrMult, ParCorrWLS and RobustParCorr was removed (use
`criterion='corrected_aic'` or `criterion='aic'`). The per-variable
optimisation in the condition selection of PCMCI (`run_pcmci` with
`pc_alpha=None`) still uses AIC.

### Automatic conflict resolution is the new default

PCMCI+, J-PCMCI+, `run_pcalg` and `run_pcalg_non_timeseries_data` now default
to `conflict_resolution='automatic'` (5.2: `True`). With finite samples or
violated assumptions, the collider and orientation rules can propose
contradictory orientations for a contemporaneous link. 5.2 marked such links
as `x-x`. 6.0 resolves the conflict by reliability:

- **Collider confidence.** A collider `X --> Z <-- Y` is supported by the
  accepted separating sets of `X` and `Y` that exclude `Z`. Its confidence is
  the largest p-value among these tests, i.e. the strongest separation. This
  is the collider ordering of PC-Max (Ramsey, 2016). The p-values come from
  the tests that the `'majority'` and `'conservative'` collider rules run
  anyway, so no additional tests are run.
- **Rule confidence.** An orientation by rules R1–R4 inherits the smallest
  confidence among its premise arrowheads (the weakest link). Lagged
  arrowheads are certain by time order.
- **Resolution.** Orientations are committed in decreasing order of
  confidence, and an orientation never overrides a more confident one. This
  is the ordering principle of the BCCD algorithm (Claassen & Heskes, 2012).
  The rules are applied in passes over all rule instances found on the
  current graph, as in the order-independent rule application of Colombo &
  Maathuis (2014).

Guarantees:

- With a conditional independence oracle, all collider and rule decisions are
  correct (Meek, 1995; Runge, 2020), so no conflicts arise and the
  confidences are never used. `'automatic'` then returns the same graph as
  `True`; for PCMCI+ this is the CPDAG (Runge, 2020, Theorem 2).
- With the `'majority'` or `'conservative'` collider rule, the output does not
  depend on the order of the variables, as for `True` (Runge, 2020,
  Theorem 3). The orientation of each link depends only on the largest
  confidence proposed for each direction, a symmetric function of test
  p-values.
- `x-x` remains only when two contradictory orientations have exactly equal
  confidence, because such a tie cannot be broken without reference to the
  variable order. In practice these are two rule conclusions whose premises
  are all lagged. With `significance='fixed_thres'` all p-values are 0 or 1,
  so collider conflicts tie and are marked `x-x` as in 5.2.

What to expect: fewer `x-x` links and more directed contemporaneous links. In
numerical experiments with random linear Gaussian time series models
(`ParCorr`, majority rule), `'automatic'` recovered more of the directed
links of the true CPDAG than `True`, and counting `x-x` as an error it was
also more precise. Of the true links that `True` marked `x-x`, `'automatic'`
oriented most correctly, but a part wrongly. The precision of the directed
links alone is therefore slightly lower: `True` abstains on exactly the
hardest links. Whether an undecided link or a possibly wrong direction is
more costly depends on the application. With the conservative rule,
conflicts are rare, and in our experiments resolving them was not more
accurate than chance.

To reproduce 5.2 graphs:

```python
results = pcmci.run_pcmciplus(tau_max=tau_max, pc_alpha=pc_alpha,
                              conflict_resolution=True)
```

Automatic resolution needs the p-values computed by the `'majority'` or
`'conservative'` collider rules. With `contemp_collider_rule='none'` and the
default `conflict_resolution`, these methods issue a `UserWarning` and fall
back to `conflict_resolution=True`, so results for the `'none'` rule are the
same as in 5.2. Pass `conflict_resolution=True` (mark conflicts) or `False`
explicitly to avoid the warning:

```python
results = pcmci.run_pcmciplus(tau_max=tau_max, contemp_collider_rule='none',
                              conflict_resolution=True)
```

References:

- T. Claassen and T. Heskes. A Bayesian approach to constraint based causal
  inference. In *Proceedings of UAI*, 2012. arXiv:1210.4866.
- D. Colombo and M. H. Maathuis. Order-independent constraint-based causal
  structure learning. *Journal of Machine Learning Research*, 15:3921–3962,
  2014.
- C. Meek. Causal inference and causal explanation with background knowledge.
  In *Proceedings of UAI*, 1995.
- J. D. Ramsey. Improving accuracy and scalability of the PC algorithm by
  maximizing p-value. arXiv:1610.00378, 2016.
- J. Runge. Discovering contemporaneous and lagged causal relations in
  autocorrelated nonlinear time series datasets. In *Proceedings of UAI*,
  PMLR 124, 2020. Corrected version: https://arxiv.org/abs/2003.03685v3

### PC1 convergence fix

`run_pc1_phase` (Step 1 of PCMCI and PCMCI+, also used by J-PCMCI+ and RPCMCI)
could stop too early in 5.2: after a sweep that removed candidate parents, it
could declare convergence before re-testing the remaining candidates against
each other. A spurious lagged parent could then survive. 6.0 only stops after
a sweep that removes nothing.

Parent sets, and therefore the conditioning sets of the MCI tests, p-values and
graphs, can differ from 5.2. The old behaviour was a bug and cannot be
switched back on.

### One class per discovery method

In 5.2 `PCMCI` was a single class with PCMCI, PCMCI+, the PC algorithm,
FullCI and BivCI as methods. In 6.0 each method has its own class:

| 5.2 | 6.0 |
| :-- | :-- |
| `PCMCI(...).run_pcmci(...)` | unchanged (`tigramite.pcmci.PCMCI`) |
| `PCMCI(...).run_pcmciplus(...)` | `tigramite.pcmciplus.PCMCIplus(...).run_pcmciplus(...)` |
| `PCMCI(...).run_pcalg(...)` | `tigramite.pcalg.PCalg(...).run_pcalg(...)` |
| `PCMCI(...).run_pcalg_non_timeseries_data(...)` | `tigramite.pcalg.PCalg(...).run_non_timeseries_version_of('run_pcalg', dict(...))` |
| `PCMCI(...).run_fullci(...)` | `tigramite.pcmci.FullCI(...).run_fullci(...)` |
| `PCMCI(...).run_bivci(...)` | `tigramite.pcmci.BivCI(...).run_bivci(...)` |
| `PCMCI(...).run_pc_stable(...)` | `PCMCI(...).run_pc1_phase(...)` (renamed; also on `PCMCIplus` and `PCalg`) |

The constructor arguments (`dataframe`, `cond_ind_test`, `verbosity`), the
method signatures, the results and the random number streams are the same, so
switching the class is the only change. `run_pc1_phase`, `run_mci`,
`get_lagged_dependencies`, `get_graph_from_pmatrix`, `return_parents_dict`,
`return_significant_links`, `print_significant_links` and `print_results` keep
working on the classes where they apply (`run_mci` and
`get_lagged_dependencies` only on `PCMCI`, `FullCI`, `BivCI`). `JPCMCIplus`
now derives from `PCMCIplus` instead of `PCMCI`; `RPCMCI` still derives
from `PCMCI`. `Prediction` no longer derives from `PCMCI`: it selects
predictors with an internal `PCMCI` object (`Prediction.pcmci`), as before.
The PCMCI methods it inherited (`run_pcmci`, `run_mci`, ...) never worked on a
`Prediction` object; run them on a `PCMCI` object instead.

**Existing code keeps working.** The five methods above remain on `PCMCI` as
deprecated entry points. They run the method of the new class on the same
object, so results and attributes such as `all_parents` or `iterations` are
the same as before, and emit a `DeprecationWarning`. They will be removed in
a future release.

The wrappers `run_sliding_window_of`, `run_bootstrap_of` and
`run_optimize_alpha_of` run a method of the class they are called on. If the
method belongs to another class (e.g. `run_pcmciplus` on a `PCalg` object),
they raise a `ValueError` naming the class that implements it.

The private shared code of the PC-type methods now lives in
`tigramite.pcalg_engine.PCalgEngine`. The private helpers
`_create_nested_dictionary`, `_nested_to_normal` and `_separation_confidence`
moved there as well and are still importable from `tigramite.pcmci`.

### Result objects and coded warnings

The discovery methods return a `CausalDiscoveryResult`. It is the results
dictionary as before, with the same keys and values, so existing code keeps
working. It adds attributes and methods for programs that read results:

```python
results = PCMCIplus(dataframe, ParCorr()).run_pcmciplus(tau_max=3)
results['graph']            # as before
results.graph_type          # 'ts-cpdag': how to read the edge marks
results.links()             # one record per link: mark, val, pval, conf
results.settings            # parameters as used, e.g. the selected pc_alpha
results.warnings            # coded warnings of this run
results.to_json('run.json') # exact round trip with CausalDiscoveryResult.from_json
print(results.summary())
```

Warnings now start with a code and end with a remedy, e.g. `[TG201]
Adjacencies at the largest lag tau_max=3 ... Remedy: Increase tau_max ...`.
Filter them by code or by category:

```python
import warnings
from tigramite.warning_codes import ParameterWarning
warnings.filterwarnings('ignore', message=r'\[TG201\]')
warnings.filterwarnings('ignore', category=ParameterWarning)
```

A filter on the start of a message text written for 5.2 must now start with
the code. The page *Warning codes* lists all codes. Some checks are new and
can warn in runs that were silent before, e.g. links at the lag `tau_max`
(TG201) or a constant variable (TG101). They only read data and results.

### `get_graph_from_pmatrix` honours `link_assumptions`

In 5.2, `PCMCI.get_graph_from_pmatrix` ignored `link_assumptions`: links
declared absent could still appear in the returned graph if their p-value was
below `alpha_level`. They are now excluded. The function also no longer
modifies the `p_matrix` you pass in.

### Removed private method `_optimize_pcmciplus_alpha`

`PCMCI._optimize_pcmciplus_alpha` was replaced by the public
`PCMCIbase.run_optimize_alpha_of`. Calling `run_pcmciplus` or `run_jpcmciplus`
with `pc_alpha=None` or a list of values works as before and dispatches to it
automatically. If you called the private method directly:

```python
results = pcmci.run_optimize_alpha_of(method='run_pcmciplus',
                                      pc_alpha=[0.001, 0.01, 0.05],
                                      tau_max=tau_max)
optimal_alpha = results['optimal_alpha']
```

`run_jpcmciplus` with a list of `pc_alpha` values previously re-ran plain
PCMCI+ for each value; it now runs J-PCMCI+, so its results change.

The score of each `pc_alpha` is computed on one DAG of the resulting graph.
Conflicting (`x-x`) links and the links of a non-chordal undirected part
used to be left out of that DAG; they are now oriented, so every adjacency
enters the score. The optimal `pc_alpha` can change if results contain such
links.

## Conditional independence tests

### CMIknn default `knn=0.1`

`CMIknn` now uses `knn=0.1` (a tenth of the samples) instead of 0.2 for the
size of the nearest-neighbour neighbourhoods. In numerical experiments it had
equal or slightly higher power and was faster. For strongly autocorrelated
time series it rejects
true conditional independences more often than the nominal level, and more
often than 0.2. If the false positive rate matters most for such data, or to reproduce 5.2 results, pass the previous
value:

```python
cmi = CMIknn(knn=0.2)
```

With `significance='fixed_thres'` the threshold is compared to the CMI
estimate itself, and the estimates are larger at `knn=0.1` than at 0.2
(less bias towards zero). The same threshold then admits more links: raise
it, or pass `knn=0.2`.

`CMIknnMixed` keeps `knn=0.2`.

### CMIknn and CMIknnMixed without conditions

With an empty conditioning set, CMIknn and CMIknnMixed now shuffle X by a
plain random permutation; 5.2 used a block shuffle with an automatically
chosen block length. For strongly autocorrelated series the plain
permutation rejects true independences far too often. Then pass a block
length, which restores a block shuffle:

```python
cmi = CMIknn(significance='shuffle_test', sig_blocklength=20)
```

### Shuffle tests and bootstrap confidence intervals

Resampling now draws one seed per surrogate (or bootstrap sample) from the
test's `seed`. This affects `get_shuffle_significance`,
`get_bootstrap_confidence` and the shuffle loops of `CMIknn`, `CMIknnMixed`
and `CMIsymb`. Results are reproducible for a fixed `seed` and identical for
any `n_jobs`, but they are **not** identical to 5.2 results for the same
`seed`.

In addition, `CMIknn` now starts every surrogate from the original neighbour
lists (5.2 shuffled them cumulatively across surrogates), and `CMIknn` and
`CMIknnMixed` no longer modify the array passed to `get_dependence_measure`.

The resampling loops can now run in parallel with `n_jobs` (default `1`,
serial). Set `n_jobs=-1` to use all cores when a single test is the
bottleneck; keep the default when the test runs inside an already parallel
loop such as `run_bootstrap_of`.

### `OracleCI` and its time window

`OracleCI` now evaluates d-separation exactly on a finite window of
`max_condition_lag` time steps (default `2 * tau_max`); 5.2 answered deep
queries with a heuristic that could be wrong. A query or condition deeper
than the window is answered on the exact graph of the window that contains
it, which is built on first use. No change of your code is needed. If you
create `OracleCI(links=links)` without `tau_max`, `tau_max` defaults to the
maximum lag in `links`. When most queries of a run are deeper than that,
it is faster to pass the window at initialisation:

```python
oracle = OracleCI(links=links, tau_max=tau_max)
# or, for a custom window:
oracle = OracleCI(links=links, max_condition_lag=3 * tau_max)
```

### ParCorrWLS

Several defects of ParCorrWLS were fixed. Each could make the test reject a
true independence far more often than the significance level, so p-values and
graphs obtained with ParCorrWLS can change:

- The weighted regression of X and Y on Z now includes an intercept. Before,
  a nonzero mean of X and Y stayed in the weighted residuals and made them
  correlated.
- With a heteroskedasticity-inducing parent `(var, lag)` in
  `expert_knowledge`, the parent values were aligned with the residuals only
  when X or Y was at lag 0. They are now aligned for every lag.
- The standard deviations are estimated from the `window_size` samples
  closest in time or in the parent value (a centred window). Before, the
  window trailed the sample and lagged behind a trend in the variance. With
  several datasets, missing values or masks the windows stay within one
  dataset and follow the time order.
- With `robustify=True` the weights are estimated on the data after the
  transformation to normal marginals, i.e. on the scale on which they are
  applied. `robustify=True` cannot be combined with `gt_std_matrix` any
  more and raises a `ValueError`.

In numerical experiments with heteroskedastic data the false positive rate
is now close to the nominal level.

`GPDCtorch.get_model_selection_criterion` now returns a Python float instead
of a 0-dimensional torch tensor.

### Tests with too few samples

A test of X and Y given Z on T samples has T - dim degrees of freedom, where
dim is the number of variables in X, Y and Z. Below one, no test is
possible. Every test now returns the p-value nan in this case, which the
methods count as independence: the link is removed. Before, only the
ParCorr-type tests did so; the others returned a p-value, for RegressionCI
and the shuffle tests sometimes a very small one.

The causal discovery methods list the links concerned in
`results['untestable_links']` (`(i, j, tau)` as in `p_matrix[i, j, tau]`)
and warn once with a `TooFewSamplesWarning`. If you get this warning,
reduce `tau_max` or the conditioning set sizes (`max_conds_dim`,
`max_conds_px`, `max_conds_py`), or use more samples.

If you get a `PrecisionWarning`, the data are too ill-conditioned for double
precision, for example because variances multiply along chains of strongly
persistent processes. Scores and p-values are then rounding noise; results
from such data should not be used.

Model selection scores of saturated models (no residual degree of freedom)
are now inf, and `Models` / `CausalEffects` warn when a regression has
fewer than one degree of freedom (TG108). A regularised estimator can still
fit such a model, so this is only a warning.

## Causal effects and graphs

### Predictions of `CausalEffects`

Wright's method now fits an intercept, as adjustment does.
`predict_wright_effect(x)` returns E[Y] + B (x - E[X]), where B holds the
path coefficients and the means come from the samples of the fit. Before, it
returned B x. Effects, the difference of two predictions, are unchanged; the
predictions of Wright's method and of linear adjustment now agree. Code that
used the prediction for x = 1 as the effect (with x = 0 as the implicit
baseline) must now take the difference of the predictions for x = 1 and
x = 0; for a bootstrap interval of the effect, take this difference for each
bootstrap sample (`predict_bootstrap_of(...,
return_individual_bootstrap_results=True)`).

Without a causal path from X to Y, `predict_total_effect` and
`predict_wright_effect` return the mean of Y, E[Y], and with conditions S
the conditional mean E[Y | S = s]. Before, they returned zero.

### Stationary graphs are projected exactly

For `graph_type` in `{'stationary_dag', 'stationary_admg', 'stationary_mag'}`,
`Graphs` and `CausalEffects` now construct the exact finite graph on the time
window `[t - tau_max, t]`, including all bidirected edges induced by hidden
confounders before the window. 5.2 searched paths only up to
`10 * tau_max` lags and could miss such edges. As a result, adjustment sets
returned by `get_optimal_set`, validity checks and `check_optimality` can
differ from 5.2 for stationary graphs.

`CausalEffects` has a new `tau_max` argument that sets this window for
stationary graph types. If it is `None`, the previous default (maximum lag of
X, Y, S plus the lag dimension of the graph) is used. If no valid adjustment
set is found, a larger `tau_max` can help.

### `check_stationarity` and contemporaneous links

`toymodels.structural_causal_processes.check_stationarity` now reduces the
contemporaneous links before testing stationarity. Its verdict can change for
processes with contemporaneous links; it is now correct for them.

### Toy model generator link budget

`generate_structural_causal_process` now allows one cross-link per *directed*
pair of variables, so up to `N(N-1)` links (5.2: `N(N-1)/2`). Contemporaneous
links are still capped at `N(N-1)/2` to stay acyclic; requested
contemporaneous links beyond that cap are dropped rather than turned into
lagged links. Generated models are unchanged for a given seed whenever
`L <= N(N-1)/2`, `contemp_fraction == 0` or `max_lag == 0`.

### Context models: `structural_causal_process_ensemble`

The module `toymodels.context_model` with the class `ContextModel` is
removed; importing it raises `ImportError`. The same models are generated by
`structural_causal_process_ensemble` with the new argument
`node_classification`, which returns the datasets as an array of shape
`(M, T, N)` instead of a dictionary:

```python
# 5.2
data, nonvalid = ContextModel(links=links, node_classification=node_classification,
                              noises=noises, seed=seed).generate_data(M, T)
# 6.0
data, nonvalid = toys.structural_causal_process_ensemble(
    realizations=M, ensemble_seed=seed, node_classification=node_classification,
    links=links, T=T, noises=noises)
```

For code that indexes the datasets as a dictionary, `dict(enumerate(data))`
gives the previous format. The data differ from 5.2 for the same seed: the
context variables now also act during the transient, so that the system
variables are at the level of their contexts from the first returned time
step on, and with `noises=None` each dataset has its own system noise (5.2
used the same in every dataset). Noises given as arrays are no longer
accepted (they raised an error in 5.2 for the documented shapes).

## Removed private helpers

These were never part of the documented API: `Graphs._get_mediators_stationary_graph`,
`Graphs._get_descendants_stationary_graph`, `Graphs._get_adjacents_stationary_graph`,
`Graphs._get_maximum_possible_lag`, the `stationary`, `stationary_graph` and
`hidden_by_taumax` arguments of `Graphs._get_latent_projection_graph` and
`Graphs._check_path`, `OracleCI.check_shortest_path`, `OracleCI._has_any_path`,
`OracleCI._get_non_blocked_ancestors`, the selection-variable support of
`OracleCI`, and `PCMCI._optimize_pcmciplus_alpha` (see above). Helpers that
existed in several copies now exist once; they remain available under their
old names (for example `CondIndTest._get_block_length`,
`toymodels.surrogate_generator.get_block_length`,
`toymodels.structural_causal_processes._get_minmax_lag`).

## Installation and dependencies

- Python 3.10 or newer is required, and NumPy 1.26 or newer. NumPy 2 is
  supported.
- `tigramite.__version__` gives the installed version.
- `joblib` is now a required dependency.
- `numba`, `networkx` and `dcor` are no longer used and need not be
  installed. GPDC computes the distance correlation itself.
- Install with `pip install tigramite`, or `pip install ".[all]"` from a clone
  for all optional dependencies. `python setup.py install` is deprecated and
  no longer needed: a `pyproject.toml` declares the build system, so pip
  builds tigramite the standard way.
