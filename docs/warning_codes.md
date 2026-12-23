# Warning codes

Generated from `tigramite/warning_codes.py`; do not edit.

Tigramite's warnings start with a code in brackets, e.g. `[TG201]`. Filter them by code or by category:

```python
import warnings
from tigramite.warning_codes import ParameterWarning
warnings.filterwarnings('error', message=r'\[TG201\]')
warnings.filterwarnings('ignore', category=ParameterWarning)
```

The causal discovery methods also return the coded warnings of a run in `results.warnings`. The TG4xx codes are only recorded there: they are hints for reading the graph. Warnings raised in joblib worker processes (bootstrap samples, CI tests with `n_jobs > 1`) are not collected.

Codes are stable and never reused.

(tg101)=
## TG101

Category: `DataWarning`

Message: Constant variable(s) {names}: their values do not vary within the data (excluding missing and masked samples). Tests with them as X or Y return p = 1 and they are removed from conditioning sets.

Remedy: Drop the variable(s) or check the preprocessing.

(tg102)=
## TG102

Category: `DataWarning`

Message: Infinite values in variable(s) {names}. Tests involving them give nan or meaningless statistics, or fail with an error.

Remedy: Replace them, e.g. by missing values with missing_flag, or clean the data.

(tg103)=
## TG103

Category: `TooFewSamplesWarning`

Message: {n_tests} conditional independence tests had too few samples for their conditioning sets (fewer than one degree of freedom). Their p-values are nan and they counted as independent, i.e., the links were removed. Affected links (i, j, tau): {links_text}.

Remedy: Reduce tau_max or the conditioning set sizes, or use more samples.

(tg104)=
## TG104

Category: `TooFewSamplesWarning`

Message: Too few samples for a conditional independence test: the number of samples does not exceed the dimension of X, Y and Z. The p-value is nan and the test counts as independent.

Remedy: Use more samples or a smaller conditioning set.

(tg105)=
## TG105

Category: `PrecisionWarning`

Message: {n_regressions} regressions of the conditional independence tests or model selection scores were too ill-conditioned for double precision: the data are too ill-conditioned (e.g. variances that differ by many orders of magnitude, as along chains of strongly persistent processes), or a variable is an exact function of the conditions (e.g. a temporal context given the time dummies of J-PCMCI+). Scores and p-values of such regressions are rounding noise, and results can change with the memory layout or the last digits of the data.

Remedy: Check the scaling of the data and exact relations between variables, e.g. drop variables that are functions of others.

(tg106)=
## TG106

Category: `PrecisionWarning`

Message: Regression on data too ill-conditioned for double precision: the data are too ill-conditioned (e.g. variances that differ by many orders of magnitude, as along chains of strongly persistent processes), or a variable is an exact function of the conditions (e.g. a temporal context given the time dummies of J-PCMCI+). Scores and p-values of such regressions are rounding noise, and results can change with the memory layout or the last digits of the data.

Remedy: Check the scaling of the data and exact relations between variables, e.g. drop variables that are functions of others.

(tg107)=
## TG107

Category: `PrecisionWarning`

Message: TS-BOSS: the data window (condition number {condition:.1e}) is too ill-conditioned for double precision: the data are too ill-conditioned (e.g. variances that differ by many orders of magnitude, as along chains of strongly persistent processes), or a variable is an exact function of the conditions (e.g. a temporal context given the time dummies of J-PCMCI+). Scores and p-values of such regressions are rounding noise, and results can change with the memory layout or the last digits of the data.

Remedy: Check the scaling of the data and exact relations between variables, e.g. drop variables that are functions of others.

(tg108)=
## TG108

Category: `TooFewSamplesWarning`

Message: The regression has {n_regressors} regressors and only {n_samples} samples (fewer than one degree of freedom). An unregularised estimator such as LinearRegression then fits the data exactly and the estimates are not meaningful.

Remedy: Use more samples, a smaller adjustment set or a regularised estimator.

(tg109)=
## TG109

Category: `TooFewSamplesWarning`

Message: In {n_untestable} of {boot_samples} bootstrap samples, some conditional independence tests had too few samples for their conditioning sets; they counted as independent. See boot_results['untestable_links'].

Remedy: Reduce tau_max or the conditioning set sizes, or use more samples.

(tg201)=
## TG201

Category: `ParameterWarning`

Message: Adjacencies at the largest lag tau_max={tau_max} ({n_links}): {links_text}. Links at larger lags may be missing.

Remedy: Increase tau_max (see get_lagged_dependencies), unless the largest lag of the process is known to be tau_max.

(tg202)=
## TG202

Category: `ParameterWarning`

Message: The pc_alpha optimization selected pc_alpha={optimal_alpha}, the {edge} value of the grid {grid} (checked for grids of at least three values).

Remedy: Widen the pc_alpha grid beyond this value.

(tg203)=
## TG203

Category: `ParameterWarning`

Message: With significance='fixed_thres' all orientation conflicts tie under conflict_resolution='automatic', so conflicts remain 'x-x' as with conflict_resolution=True ({n_links}): {links_text}.

Remedy: This is expected for fixed thresholds. For automatic conflict resolution use a test with p-values (significance='analytic' or 'shuffle_test').

(tg301)=
## TG301

Category: `AssumptionWarning`

Message: Conditional independence tests returned a nan p-value or test statistic ({n_tests} tests), e.g. because X or Y is (numerically) a function of the conditions. They counted as independent. Affected links (i, j, tau): {links_text}.

Remedy: Check for deterministic relations or near-duplicate variables.

(tg401)=
## TG401

Category: `InterpretationWarning`

Message: Contemporaneous adjacencies 'o-o' ({n_links}): PCMCI-type methods do not orient contemporaneous links ('o-o' means that both directed tests were significant): {links_text}.

Remedy: Read them as unoriented adjacencies. PCMCIplus orients contemporaneous links.

(tg402)=
## TG402

Category: `InterpretationWarning`

Message: Links with conflicting orientations ('x' marks, {n_links}): {links_text}.

Remedy: The adjacency is supported, the orientation is not. See the conflict_resolution parameter.

(tg403)=
## TG403

Category: `InterpretationWarning`

Message: Links that are not fully oriented ({marks}; {n_links}): {links_text}.

Remedy: These marks are not causal directions: 'o-o' in a CPDAG means that both orientations occur among Markov equivalent graphs, an 'o' mark in a PAG means that the mark is not determined.

(tg901)=
## TG901

Category: `TigramiteDeprecationWarning`

Message: {old} is deprecated since Tigramite 6.0 and will be removed in a future release.

Remedy: Use {new} instead.

