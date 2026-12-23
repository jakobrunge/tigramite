"""Data-driven suggestions for tau_max and the conditional independence test.

Two informative helpers that can be run BEFORE a causal discovery method is
configured:

``probe_tau_max``
    Suggests the maximum time lag from the lagged PC1 skeleton and reports
    the lag profile it is based on.

``choose_ci_test``
    Two-stage residual specification screen that suggests one of
    ``ParCorr``, ``GPDC`` or ``CMIknn`` and reports the evidence.

Both return a suggestion together with a diagnostics dictionary. They are
heuristics meant to inform the user's choice, not to replace it; read the
caveats below and inspect the diagnostics.

Recommended order
-----------------
1. ``tau_max_hat, d = probe_tau_max(dataframe, CMIknn(), tau_max_probe)``
2. ``ci_test, s = choose_ci_test(dataframe, d['parents'], tau_max_hat)``
3. Run the discovery method with ``tau_max=tau_max_hat`` and ``ci_test``.

Why the probe can use a nonparametric test: the probe's only job is to
recover conditioning sets without under-selecting. A linear test can drop
parents whose dependence is purely nonlinear, which would leave structure in
the residuals that ``choose_ci_test`` examines. The linearity/additivity
decision is taken by the residual tests in ``choose_ci_test``, not inherited
from the probe test. With ParCorr as probe test, both steps are much faster.

Caveats
-------
* Assumptions: stationarity, causal sufficiency, faithfulness and finite
  memory. Under hidden confounding the suggested horizon need not suffice to
  block confounded paths.
* ``probe_tau_max`` can miss a weak long-lag parent (then tau_max_hat is too
  small) and can be inflated by a false positive at a long lag; both are
  rare in simulations with the default rule (see its docstring), but check
  ``diagnostics['lag_profile']``.
* The choice of tau_max and of the test depend on each other: the probe
  needs a test that does not miss nonlinear parents, but a general test
  such as CMIknn has less power and can miss weak long-lag parents for that
  reason. There is no general solution. In practice, probe with ParCorr and
  with a nonlinear test and use the larger suggestion, and compare it with
  the lag functions (``PCMCI.get_lagged_dependencies``).
* ``choose_ci_test`` uses the same data that the chosen test is then applied
  to, so the subsequent p-values are not adjusted for this choice. Its
  permutation tests assume exchangeable residuals; serially dependent
  residuals make them anti-conservative, which pushes the suggestion towards
  the more general tests. It only considers ParCorr, GPDC and CMIknn; see
  ``diagnostics['notes']`` for alternatives.
* The thresholds (e.g. ``T_per_dim_min``) are not calibrated over a wide
  range of processes.
"""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

import warnings

import numpy as np
from scipy import stats


# =====================================================================
# tau_max
# =====================================================================
def probe_tau_max(dataframe, cond_ind_test, tau_max_probe,
                  pc_alpha=None,
                  alpha_horizon=0.05,
                  horizon_correction='lag',
                  pad_autodep=True,
                  add_one=True,
                  max_conds_dim=None,
                  max_combinations=1,
                  verbosity=0):
    """Suggest tau_max from the lagged PC1 skeleton.

    Runs ``PCMCI.run_pc1_phase`` once at a generous probe horizon
    ``tau_max_probe``. Two objects are read off this run:

    * ``parents`` (in the diagnostics, input to ``choose_ci_test``): the PC1
      parents at ``pc_alpha``, truncated to lags <= tau_max_hat. With the
      default ``pc_alpha=None`` the level is chosen per variable by the CI
      test's model selection criterion. A liberal superset is what the
      residual screen needs.

    * The HORIZON: the largest lag of a PC1 parent whose PC1 p-value
      (``pval_max``, the maximum over the tested conditioning sets) passes
      the horizon threshold, plus one if ``add_one``. As a maximum over many
      links, the horizon is sensitive to single false positives at long
      lags, so the liberal PC1 level is not used for it. With the default
      ``horizon_correction='lag'`` the threshold is ``alpha_horizon / N**2``
      (Bonferroni per lag, i.e. over the N**2 links of one lag, not over
      all N**2 * tau_max_probe links): for every lag beyond the true
      horizon, the probability that it inflates the estimate is at most
      ``alpha_horizon``. In total, the probability of a too large suggestion
      can therefore grow with tau_max_probe. ``'global'`` divides by all
      N**2 * tau_max_probe links and bounds it by ``alpha_horizon``, but its
      threshold gets stricter with tau_max_probe, so it misses weak parents
      at long lags more often, and a too small tau_max is the more costly
      error. ``'none'`` uses ``alpha_horizon`` per link.

    The suggestion is meant to err on the large side: a too small tau_max
    misses links, a too large one costs power and run time. In numerical
    experiments with random linear processes (ParCorr), the default mostly
    gave the true maximum lag or one more. It was rarely smaller than the
    true maximum lag (more often for short time series) and somewhat more
    often larger than the true maximum lag plus one. Bonferroni over all
    lags gave too small values more often and too large values less often;
    no correction (at 0.01) gave too large values much more often.

    Permutation tests (``significance='shuffle_test'``, e.g. CMIknn) have a
    p-value floor ``1 / (sig_samples + 1)``. If it exceeds the threshold, no
    link could pass; then the floor is used as the per-link threshold, i.e.
    the horizon is reported without multiplicity correction
    (``diagnostics['horizon_correction'] = 'none'``), and a warning is
    issued. Increase ``sig_samples`` for a corrected horizon.

    Parameters
    ----------
    dataframe : tigramite DataFrame
        Data; all datasets it holds are used.
    cond_ind_test : conditional independence test object
        Test used for the probe. ParCorr can miss parents with purely
        nonlinear dependencies. CMIknn does not in principle, but it is
        much slower and has less power, in particular with the large
        conditioning sets of a generous tau_max_probe, so it can also miss
        weak parents at long lags. The choice of tau_max and of the test
        depend on each other; see the module docstring.
    tau_max_probe : int
        Probe horizon. Must exceed the true memory; check
        ``diagnostics['censored']``.
    pc_alpha : float, list or None, optional (default: None)
        Level of the PC1 phase for the returned parent sets. None selects it
        per variable by model selection.
    alpha_horizon : float, optional (default: 0.05)
        Level of the horizon threshold, see ``horizon_correction``.
    horizon_correction : {'lag', 'global', 'none'}, optional (default: 'lag')
        Multiplicity correction of the horizon threshold: Bonferroni over
        the links of one lag, over all lagged links, or none.
    pad_autodep : bool, optional (default: True)
        Include auto-dependency lags in the horizon.
    add_one : bool, optional (default: True)
        Add a one-lag safety margin.
    max_conds_dim : int or None, optional (default: None)
        Passed to ``run_pc1_phase``.
    max_combinations : int, optional (default: 1)
        Passed to ``run_pc1_phase``.
    verbosity : int, optional (default: 0)
        Verbosity of the PC1 phase.

    Returns
    -------
    tau_max_hat : int
        Suggested tau_max.
    diagnostics : dict
        With the keys:

        - ``parents``: dict j -> [(i, -tau), ...], PC1 parents at pc_alpha
          with lag <= tau_max_hat, usable as
          ``choose_ci_test(dataframe, parents, tau_max_hat)``.
        - ``parents_all``: all PC1 parents up to tau_max_probe.
        - ``horizon_threshold``: per-link p-value threshold of the horizon.
        - ``horizon_correction``: correction actually used ('lag', 'global'
          or 'none').
        - ``horizon_pvalues``: {(i, j, tau): p} for every lagged PC1 parent.
        - ``lag_profile``: {tau: smallest PC1 p-value of a link at lag tau}
          (1.0 if no PC1 parent has this lag).
        - ``max_lag_at_level``: {level: largest lag with a PC1 parent of
          p-value <= level} for the per-link levels 0.05, 0.01 and 0.001.
        - ``count_at_lag``: number of horizon links per lag.
        - ``count_at_lag_all``: number of PC1 parents per lag.
        - ``max_cross``, ``max_auto``: largest cross / auto lag among
          horizon links.
        - ``binding_term``: 'auto' or 'cross', whichever sets the horizon.
        - ``censored``: True if a horizon link exists at tau_max_probe; then
          the true horizon may be larger and tau_max_probe should be raised.
        - ``isolated_lags``: horizon lags preceded by a lag without horizon
          links (for inspection only; true long lags and false positives
          look the same here).
        - ``tau_max_probe``: the probe horizon.
    """
    from tigramite.pcmci import PCMCI

    if tau_max_probe < 1:
        raise ValueError("tau_max_probe must be >= 1")
    if horizon_correction not in ('lag', 'global', 'none'):
        raise ValueError("horizon_correction must be 'lag', 'global' or "
                         "'none'.")

    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test,
                  verbosity=verbosity)
    parents = pcmci.run_pc1_phase(tau_min=1, tau_max=tau_max_probe,
                                  pc_alpha=pc_alpha,
                                  max_conds_dim=max_conds_dim,
                                  max_combinations=max_combinations)
    N = pcmci.N

    correction = horizon_correction
    if correction == 'lag':
        thr = alpha_horizon / float(N * N)
    elif correction == 'global':
        thr = alpha_horizon / float(N * N * tau_max_probe)
    else:
        thr = alpha_horizon

    # Permutation p-values cannot fall below 1 / (sig_samples + 1). If this
    # floor is above the threshold, no link could count; report the lags at
    # the floor instead, without multiplicity correction.
    sig_samples = getattr(cond_ind_test, 'sig_samples', None)
    if (getattr(cond_ind_test, 'significance', None) == 'shuffle_test'
            and sig_samples is not None):
        floor = 1. / (sig_samples + 1.)
        if floor > thr:
            warnings.warn(
                "probe_tau_max: the permutation p-values (floor %.2g with "
                "sig_samples=%d) cannot reach the corrected horizon threshold "
                "%.2g; the horizon is reported without multiplicity "
                "correction at the floor. Increase sig_samples for a "
                "corrected horizon." % (floor, sig_samples, thr))
            thr = floor
            correction = 'none'

    count_at_lag = {t: 0 for t in range(1, tau_max_probe + 1)}
    count_at_lag_all = {t: 0 for t in range(1, tau_max_probe + 1)}
    lag_profile = {t: 1. for t in range(1, tau_max_probe + 1)}
    horizon_pvalues = {}
    max_cross = 0
    max_auto = 0
    for j, plist in parents.items():
        for (i, lag) in plist:
            tau = -int(lag)
            if tau < 1:
                continue
            p = float(pcmci.pval_max[j][(i, int(lag))])
            horizon_pvalues[(i, j, tau)] = p
            count_at_lag_all[tau] += 1
            lag_profile[tau] = min(lag_profile[tau], p)
            if not p <= thr:
                continue
            count_at_lag[tau] += 1
            if i == j:
                max_auto = max(max_auto, tau)
            else:
                max_cross = max(max_cross, tau)

    horizon = max(max_cross, max_auto if pad_autodep else 0)
    tau_max_hat = max(horizon + (1 if add_one else 0), 1)

    max_lag_at_level = {}
    for level in (0.05, 0.01, 0.001):
        lags = [tau for (i, j, tau), p in horizon_pvalues.items()
                if p <= level and (pad_autodep or i != j)]
        max_lag_at_level[level] = max(lags) if lags else 0

    censored = count_at_lag[tau_max_probe] > 0
    isolated = [t for t in range(2, tau_max_probe + 1)
                if count_at_lag[t] > 0 and count_at_lag[t - 1] == 0]

    diagnostics = {
        'parents': {j: [q for q in p if -int(q[1]) <= tau_max_hat]
                    for j, p in parents.items()},
        'parents_all': {j: list(p) for j, p in parents.items()},
        'horizon_threshold': thr,
        'horizon_correction': correction,
        'horizon_pvalues': horizon_pvalues,
        'lag_profile': lag_profile,
        'max_lag_at_level': max_lag_at_level,
        'count_at_lag': count_at_lag,
        'count_at_lag_all': count_at_lag_all,
        'max_cross': max_cross,
        'max_auto': max_auto,
        'binding_term': 'auto' if max_auto >= max_cross else 'cross',
        'censored': censored,
        'isolated_lags': isolated,
        'tau_max_probe': tau_max_probe,
    }
    if censored:
        warnings.warn(
            "probe_tau_max: horizon links exist at the probe horizon "
            "tau_max_probe=%d, so the true horizon may be larger. "
            "tau_max_hat=%d is not valid; raise tau_max_probe and rerun."
            % (tau_max_probe, tau_max_hat))
    return tau_max_hat, diagnostics


# =====================================================================
# CI test choice
# =====================================================================
def _screen_targets(dataframe, parents, tau_max, mask_type):
    """(target, parents, y, Z) for every component of every target with a
    nonempty parent set, aligned by DataFrame.construct_array (all datasets
    pooled; missing values and, with mask_type, masked samples removed)."""
    targets = []
    for j, plist in parents.items():
        ps = [(int(i), int(lag)) for (i, lag) in plist
              if not (int(i) == j and int(lag) == 0)]
        if not ps:
            continue
        array, xyz, _ = dataframe.construct_array(
            X=[(j, 0)], Y=[(j, 0)], Z=ps, tau_max=tau_max,
            mask_type=mask_type, return_cleaned_xyz=False,
            do_checks=True, cut_off='tau_max', verbosity=0)
        Z = array[xyz == 2].T.astype(float)
        if Z.shape[1] == 0:
            continue
        for row in np.where(xyz == 1)[0]:
            targets.append((j, ps, array[row].astype(float), Z))
    return targets


def _standardize(a):
    a = a - a.mean(axis=0)
    std = a.std(axis=0)
    return a / np.where(std > 0., std, 1.)


def _linear_residuals(y, Z):
    """OLS residuals of y on [1, Z]."""
    X = np.column_stack([np.ones(len(y)), Z])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return y - X @ beta


def _gp_residuals(y, Z):
    """Residuals of a Gaussian process regression of y on Z with the model
    used by GPDC (standardized data, RBF + white noise kernel)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    y = _standardize(y)
    Z = _standardize(Z)
    gp = GaussianProcessRegressor(kernel=RBF() + WhiteKernel(), alpha=0.)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.fit(Z, y)
    return y - gp.predict(Z)


def _dependence_pvalue(test, r, Z):
    """Permutation p-value for r _||_ Z (r one-dimensional, Z the parent
    block) from the test's array-level run_test_raw."""
    _, p = test.run_test_raw(r.reshape(-1, 1), Z)
    return float(p)


def _binom_reject(pvalues, alpha_screen, alpha_stage):
    """Stage verdict: more per-target rejections than expected under the
    null, Binomial(n, alpha_screen)? Upper-tail test at level alpha_stage,
    so the stage error rate does not grow with n.

    With few targets even n rejections at alpha_screen are not significant
    at alpha_stage (alpha_screen**n > alpha_stage, e.g. for a single
    target). The targets are then screened at the level
    alpha_stage**(1/n), at which n rejections are.

    Returns the verdict, the binomial p-value and the number of rejections.
    """
    n = len(pvalues)
    if n == 0:
        return False, 1.0, 0
    screen = min(alpha_screen, alpha_stage ** (1. / n))
    n_reject = int(sum(p < screen for p in pvalues))
    if n_reject == 0:
        return False, 1.0, 0
    p = float(stats.binom.sf(n_reject - 1, n, screen))
    # <= with a tolerance: for a single target p equals the level exactly
    return p <= alpha_stage * (1. + 1e-9), p, n_reject


def _underpowered_note(T_eff):
    """Note for a non-rejection with few samples per conditioning dimension."""
    return ("Few samples per conditioning dimension (T_eff=%.1f): the check "
            "had little power, and a violation may have been missed. A more "
            "general test would have even less power here; consider fewer "
            "conditions (smaller tau_max or fewer variables)." % T_eff)


def choose_ci_test(dataframe, parents, tau_max,
                   alpha_screen=0.05,
                   alpha_stage=0.05,
                   T_per_dim_min=10,
                   min_rows=20,
                   max_edges=None,
                   sig_samples=200,
                   knn=0.05,
                   mask_type=None,
                   seed=42):
    """Two-stage residual specification screen suggesting ParCorr, GPDC or
    CMIknn.

    Each target with a nonempty parent set (each component of a vector
    variable separately) is regressed on its parents. The residual tests
    need the conditioning sets, so ``parents`` should not miss nonlinear
    parents, e.g. ``diagnostics['parents']`` of
    ``probe_tau_max(..., CMIknn(), ...)``.

    Each residual test is one permutation test (CMIknn) of the mutual
    information between the residual and all parents of the target
    jointly, not one test per parent.

    Stage 1: OLS residuals are tested for dependence on the parents. Under a
    linear conditional mean with noise independent of the parents they are
    independent. No excess rejection -> ParCorr.

    Stage 2: residuals of a Gaussian process regression (the model of GPDC)
    are tested for dependence on the parents, raw and squared. In theory the
    raw test suffices, since mutual information detects any dependence. In
    finite samples, however, a dependence of the noise variance on the
    parents (heteroskedastic or multiplicative noise) is much easier to
    detect after squaring, which turns it into a dependence of the mean.
    Excess rejection -> CMIknn. No excess rejection -> GPDC; this does not
    certify additive noise, it only means no violation was detected.

    With few samples per conditioning dimension (fewer than
    ``T_per_dim_min``) the checks have little power and a violation may be
    missed. A non-rejection is then still followed (ParCorr after Stage 1,
    GPDC after Stage 2), since a more general test would have even less
    power, and ``diagnostics['notes']`` says so.

    Per stage, the per-target rejections at ``alpha_screen`` are aggregated
    by a binomial upper-tail test at ``alpha_stage``, so the verdict does not
    drift towards rejection as the number of targets grows. With very few
    targets (e.g. one), for which even rejections of all targets at
    ``alpha_screen`` would not be significant at ``alpha_stage``, the
    targets are screened at the stricter level ``alpha_stage**(1/n)``.

    This is an informative heuristic; see the caveats in the module
    docstring. In particular, the subsequent analysis uses the same data,
    and permutation tests on serially dependent residuals are
    anti-conservative.

    Parameters
    ----------
    dataframe : tigramite DataFrame
        Continuous data. All datasets are pooled; missing values and, with
        ``mask_type``, masked samples are removed as in
        ``DataFrame.construct_array``.
    parents : dict
        Parent sets ``{j: [(i, lag), ...]}`` with lag <= 0, e.g.
        ``diagnostics['parents']`` of ``probe_tau_max`` or the output of
        ``run_pc1_phase``.
    tau_max : int
        Maximum lag; must be at least the largest ``-lag`` in ``parents``.
    alpha_screen : float, optional (default: 0.05)
        Level of the per-target residual tests.
    alpha_stage : float, optional (default: 0.05)
        Level of each stage's aggregate verdict (Stage 2 splits it over its
        two tests).
    T_per_dim_min : int, optional (default: 10)
        Samples per conditioning dimension below which the checks are
        considered underpowered (``diagnostics['underpowered']`` and a note).
    min_rows : int, optional (default: 20)
        Targets with fewer usable samples are skipped.
    max_edges : int or None, optional (default: None)
        Optional cap on the number of screened targets (largest parent sets
        first).
    sig_samples : int, optional (default: 200)
        Permutations per residual test.
    knn : int or float, optional (default: 0.05)
        Neighbourhood of the CMIknn residual tests (fraction of the samples
        if < 1). Smaller than CMIknn's default 0.1: with 0.2 the screen
        smoothed away localised nonlinear structure in the residuals.
    mask_type : str or None, optional (default: None)
        Passed to ``DataFrame.construct_array``.
    seed : int, optional (default: 42)
        Seed of the permutation tests.

    Returns
    -------
    ci_test : conditional independence test object
        Instance of ParCorr, GPDC or CMIknn.
    diagnostics : dict
        Stage results (numbers of rejections, binomial p-values, per-target
        p-values), ``ci_test`` (name), ``underpowered``, ``T_eff`` and
        ``notes`` (list of strings with alternatives and practical hints).
    """
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.independence_tests.cmiknn import CMIknn

    data_type = getattr(dataframe, 'data_type', None)
    if data_type is not None and np.any(np.concatenate(
            [np.asarray(v).ravel() for v in data_type.values()])):
        raise NotImplementedError(
            "choose_ci_test screens continuous data only. For discrete data "
            "consider Gsquared or CMIsymb, for mixed data RegressionCI or "
            "CMIknnMixed.")

    for j, plist in parents.items():
        for (i, lag) in plist:
            lag = int(lag)
            if lag > 0 or -lag > tau_max:
                raise ValueError(
                    "parent (%d, %d) of %d outside [-tau_max, 0] with "
                    "tau_max=%d; parents must use the tigramite convention "
                    "(lag <= 0)." % (i, lag, j, tau_max))

    edges = [e for e in _screen_targets(dataframe, parents, tau_max, mask_type)
             if len(e[2]) >= min_rows]

    base = {'tau_max': tau_max, 'alpha_screen': alpha_screen,
            'alpha_stage': alpha_stage, 'notes': []}
    if not edges:
        diag = dict(base, ci_test='ParCorr', n_edges=0,
                    reason='no target with a nonempty parent set')
        diag['notes'].append("Nothing to screen; ParCorr is returned as the "
                             "default, not as a finding.")
        return ParCorr(), diag

    edges.sort(key=lambda e: -e[3].shape[1])
    if max_edges is not None:
        edges = edges[:max_edges]
    n = len(edges)

    dims = [e[3].shape[1] for e in edges]
    rows = [len(e[2]) for e in edges]
    T_eff = float(np.median(rows)) / max(float(np.median(dims)), 1.)
    underpowered = T_eff < T_per_dim_min

    engine = CMIknn(knn=knn, significance='shuffle_test',
                    sig_samples=sig_samples, seed=seed)

    # Stage 1: linear conditional mean and noise independent of the parents?
    p1_list = []
    for (j, ps, y, Z) in edges:
        p1_list.append(_dependence_pvalue(engine, _linear_residuals(y, Z), Z))
    stage1_reject, stage1_p, r1 = _binom_reject(p1_list, alpha_screen,
                                                alpha_stage)

    diag = dict(base, n_edges=n, T_eff=T_eff, underpowered=underpowered,
                stage1_n_reject=r1, stage1_frac_reject=r1 / n,
                stage1_binom_p=stage1_p, stage1_reject=stage1_reject,
                stage1_pvalues=[(e[0], p) for e, p in zip(edges, p1_list)])

    if not stage1_reject:
        diag.update(ci_test='ParCorr', stage2_run=False)
        diag['notes'].append(
            "No evidence against a linear mean with independent noise. If "
            "the marginals are strongly non-Gaussian, RobustParCorr is an "
            "alternative.")
        if underpowered:
            diag['notes'].append(_underpowered_note(T_eff))
        return ParCorr(), diag

    # Stage 2: additive noise around a nonlinear mean?
    try:
        from tigramite.independence_tests.gpdc import GPDC
    except ImportError as exc:
        warnings.warn("choose_ci_test: GPDC unavailable (%s); Stage 2 cannot "
                      "run, returning the more general CMIknn." % exc)
        diag.update(ci_test='CMIknn', stage2_run=False,
                    reason='GPDC import failed')
        return CMIknn(significance='shuffle_test'), diag

    pv_list, pc_list = [], []
    gp_failures = []
    for (j, ps, y, Z) in edges:
        try:
            e = _gp_residuals(y, Z)
        except Exception as exc:  # counted, conservative fallback
            warnings.warn("choose_ci_test: GP fit failed for target %d (%s); "
                          "using OLS residuals for this target." % (j, exc))
            gp_failures.append(j)
            e = _linear_residuals(y, Z)
        pv_list.append(_dependence_pvalue(engine, e ** 2, Z))
        pc_list.append(_dependence_pvalue(engine, e, Z))

    var_reject, var_p, rv = _binom_reject(pv_list, alpha_screen,
                                          alpha_stage / 2.)
    gen_reject, gen_p, rc = _binom_reject(pc_list, alpha_screen,
                                          alpha_stage / 2.)
    nonadditive = var_reject or gen_reject

    # With few samples per conditioning dimension a non-rejection is still
    # followed: CMIknn would have even less power than GPDC (see the note).
    if nonadditive:
        name = 'CMIknn'
    else:
        name = 'GPDC'

    if var_reject:
        diag['notes'].append(
            "The noise variance depends on the parents (heteroskedastic or "
            "multiplicative noise). If the conditional mean is linear, "
            "ParCorrWLS is a faster alternative to CMIknn.")
    if underpowered and not nonadditive:
        diag['notes'].append(_underpowered_note(T_eff))
    if name == 'GPDC' and float(np.median(rows)) > 2000:
        diag['notes'].append(
            "GPDC's Gaussian process scales as O(T^3); for long time series "
            "consider GPDCtorch or CMIknn.")

    diag.update(stage2_run=True,
                stage2_var_n_reject=rv, stage2_var_binom_p=var_p,
                stage2_gen_n_reject=rc, stage2_gen_binom_p=gen_p,
                nonadditive=nonadditive, gp_failures=gp_failures,
                ci_test=name)
    if name == 'CMIknn':
        return CMIknn(significance='shuffle_test'), diag
    return GPDC(), diag
