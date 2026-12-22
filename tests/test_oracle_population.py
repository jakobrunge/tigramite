"""Tests for the linear-SVAR population test statistic in OracleCI.

Validation tiers:
(1) analytic closed-form covariances (AR(1), contemporaneous SCMs, latent
    confounder, collider selection),
(2) simulation ground truth via toymodels.structural_causal_processes with
    matching coefficients and noise variances,
(3) backward compatibility (plain links -> 0/1 oracle unchanged),
(4) edge cases and validation errors (non-diagonal noise, nonstationarity,
    cyclic contemporaneous links, nonlinear functions),
(5) deliberate faithfulness violation (path cancellation): pval and val
    disagree by design.
"""
import numpy as np
import pytest

from tigramite.independence_tests.oracle_conditional_independence import \
    OracleCI
from tigramite.toymodels import structural_causal_processes as toys


def lin_f(x):
    return x


def empirical_residuals(data, target_idx, cond_idx):
    """Residuals of data[:, target_idx] regressed on data[:, cond_idx]."""
    y = data[:, target_idx]
    if len(cond_idx) == 0:
        return y - y.mean(axis=0)
    Zd = data[:, cond_idx]
    Zd = np.column_stack([Zd, np.ones(len(Zd))])
    beta, *_ = np.linalg.lstsq(Zd, y, rcond=None)
    return y - Zd @ beta


def empirical_parcorr(data, x, y, z):
    rx = empirical_residuals(data, [x], list(z))[:, 0]
    ry = empirical_residuals(data, [y], list(z))[:, 0]
    return np.corrcoef(rx, ry)[0, 1]


def empirical_max_abs_parcorr(data, x_idx, y_idx, z_idx):
    """Signed partial correlation of maximum absolute value among the
    (X_a, Y_b) component pairs (matches OracleCI's 'parcorr' / ParCorrMult
    'max_corr')."""
    Rx = empirical_residuals(data, list(x_idx), list(z_idx))
    Ry = empirical_residuals(data, list(y_idx), list(z_idx))
    best = 0.
    for a in range(Rx.shape[1]):
        for b in range(Ry.shape[1]):
            r = np.corrcoef(Rx[:, a], Ry[:, b])[0, 1]
            if abs(r) > abs(best):
                best = r
    return best


def time_section(data, nodes, max_abs_lag):
    """Stacks lagged columns: returns array with one column per (var, lag)."""
    T = data.shape[0]
    cols = [data[max_abs_lag + lag: T + lag, var] for (var, lag) in nodes]
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# Tier 1: analytic checks
# ---------------------------------------------------------------------------

def test_ar1_autocorrelation_beyond_tau_max():
    """AR(1): corr(X_t, X_{t-k}) = a^k exactly, including k >> tau_max."""
    a = 0.7
    links = {0: [((0, -1), a, lin_f)]}
    # Queries reach lag 17, beyond the default 2*tau_max window. The window
    # is set here so that one finite graph serves all queries (a deeper
    # query would be answered as well, on a graph built on demand).
    oracle = OracleCI(links=links, noise_variances=[2.5], max_condition_lag=20,
                      measure_type='parcorr')
    for k in (1, 2, 5, 8, 17):
        val, pval = oracle.run_test(X=[(0, -k)], Y=[(0, 0)], Z=[])
        assert pval == 0.
        assert np.isclose(val, a ** k, atol=1e-10)
    # Conditioning on the intermediate value renders them independent
    val, pval = oracle.run_test(X=[(0, -2)], Y=[(0, 0)], Z=[(0, -1)])
    assert pval == 1. and np.isclose(val, 0., atol=1e-10)


def test_contemporaneous_reduced_form():
    """Lag-0 link on an autocorrelated driver: requires (I-A0)^{-1}."""
    a, c = 0.6, 0.8
    s0, s1 = 1.3, 0.7
    links = {0: [((0, -1), a, lin_f)],
             1: [((0, 0), c, lin_f)]}
    oracle = OracleCI(links=links, noise_variances=[s0, s1],
                      measure_type='parcorr')
    var0 = s0 / (1. - a ** 2)
    # X1 = c X0 + e1: corr(X0_t, X1_t) = c var0 / sqrt(var0 (c^2 var0 + s1))
    rho = c * var0 / np.sqrt(var0 * (c ** 2 * var0 + s1))
    val, pval = oracle.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[])
    assert pval == 0. and np.isclose(val, rho, atol=1e-10)
    # corr(X0_{t-1}, X1_t) = c * a * var0 / sqrt(...) (only via X0_t)
    rho_lag = c * a * var0 / np.sqrt(var0 * (c ** 2 * var0 + s1))
    val, _ = oracle.run_test(X=[(0, -1)], Y=[(1, 0)], Z=[])
    assert np.isclose(val, rho_lag, atol=1e-10)
    # and zero given X0_t
    val, pval = oracle.run_test(X=[(0, -1)], Y=[(1, 0)], Z=[(0, 0)])
    assert pval == 1. and np.isclose(val, 0., atol=1e-10)


def test_latent_confounder_marginalization():
    """Hidden L -> X, L -> Y: marginal corr = 1/sqrt((1+vx)(1+vy))."""
    vx, vy = 0.5, 2.0
    links = {0: [],                       # L, var 1
             1: [((0, 0), 1., lin_f)],    # X
             2: [((0, 0), 1., lin_f)]}    # Y
    oracle = OracleCI(links=links, observed_vars=[1, 2],
                      noise_variances=[1., vx, vy], measure_type='parcorr')
    rho = 1. / np.sqrt((1. + vx) * (1. + vy))
    # Indices below are in observed_vars space: 0 -> X, 1 -> Y
    val, pval = oracle.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[])
    assert pval == 0. and np.isclose(val, rho, atol=1e-10)


def test_collider_explicit_conditioning():
    """X -> S <- Y. Explicitly conditioning on the collider S induces the
    analytic negative partial correlation. (Selection-variable support was
    removed from OracleCI, so only explicit conditioning is tested.)"""
    ve = 0.5
    links = {0: [], 1: [],
             2: [((0, 0), 1., lin_f), ((1, 0), 1., lin_f)]}
    # parcorr(X, Y | S) for S = X + Y + e, unit X,Y variances:
    # precision-based: rho = -1 / sqrt((1+ve)(1+ve)) ... compute directly
    S = np.array([[1., 0., 1.],
                  [0., 1., 1.],
                  [1., 1., 2. + ve]])
    P = np.linalg.inv(S)
    rho = -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])

    oracle = OracleCI(links=links, noise_variances=[1., 1., ve],
                      measure_type='parcorr')
    val, pval = oracle.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[(2, 0)])
    assert pval == 0. and np.isclose(val, rho, atol=1e-10)


def test_unfaithful_path_cancellation():
    """Coefficients chosen to cancel: d-connected (pval=0) but val ~ 0."""
    a, b = 0.6, 0.5
    links = {0: [],
             1: [((0, 0), a, lin_f)],
             2: [((1, 0), b, lin_f), ((0, 0), -a * b, lin_f)]}
    oracle = OracleCI(links=links)
    val, pval = oracle.run_test(X=[(0, 0)], Y=[(2, 0)], Z=[])
    assert pval == 0.            # graphically dependent
    assert np.isclose(val, 0., atol=1e-12)   # population-cancelled


# ---------------------------------------------------------------------------
# Tier 2: simulation ground truth
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def svar_model():
    links = {0: [((0, -1), 0.5, lin_f), ((1, -2), 0.4, lin_f)],
             1: [((1, -1), 0.4, lin_f)],
             2: [((2, -1), 0.3, lin_f), ((0, 0), 0.7, lin_f),
                 ((1, -1), -0.5, lin_f)],
             3: [((3, -1), 0.2, lin_f), ((2, -2), 0.6, lin_f)]}
    sigma2 = np.array([1.0, 0.8, 1.5, 0.5])
    seed = 42
    random_state = np.random.RandomState(seed)
    noises = [
        (lambda s: (lambda T: np.sqrt(s) * random_state.standard_normal(T)))(
            s) for s in sigma2]
    data, nonstat = toys.structural_causal_process(
        links, T=300000, noises=noises, seed=seed)
    assert not nonstat
    return links, sigma2, data


QUERIES = [
    # (X, Y, Z) in (var, lag) form; includes lags beyond tau_max = 2
    ([(0, -1)], [(2, 0)], []),
    ([(0, -1)], [(2, 0)], [(0, 0), (1, -1)]),
    ([(1, -3)], [(0, 0)], []),
    ([(1, -3)], [(0, 0)], [(1, -2)]),
    ([(0, -5)], [(3, 0)], []),
    ([(2, -4)], [(3, 0)], [(2, -1), (2, -2)]),
    ([(0, 0)], [(3, 0)], [(2, -2), (2, -1), (2, 0)]),
]


@pytest.mark.parametrize("X,Y,Z", QUERIES)
def test_population_vs_empirical_parcorr(svar_model, X, Y, Z):
    links, sigma2, data = svar_model
    max_abs_lag = max(abs(l) for (_, l) in X + Y + Z)
    # Window of the query (a deeper query would be answered as well).
    oracle = OracleCI(links=links, noise_variances=sigma2,
                      max_condition_lag=max_abs_lag, measure_type='parcorr')
    val, pval = oracle.run_test(X=X, Y=Y, Z=Z)

    arr = time_section(data, X + Y + Z, max_abs_lag)
    emp = empirical_parcorr(arr, 0, 1, range(2, arr.shape[1]))
    assert np.isclose(val, emp, atol=0.01), (val, emp)
    # d-sep pval consistent with population val (generic coefficients)
    if pval == 1.:
        assert abs(val) < 1e-8
    else:
        assert abs(emp) > 0.005 or abs(val) > 1e-8


def test_multivariate_parcorr_signed_max_abs_vs_empirical(svar_model):
    """Multivariate 'parcorr' is the SIGNED partial correlation of maximum
    absolute value over component pairs (ParCorrMult 'max_corr'), matching the
    empirical estimate."""
    links, sigma2, data = svar_model
    oracle = OracleCI(links=links, noise_variances=sigma2,
                      measure_type='parcorr')

    X = [(0, -1), (1, -1)]
    Y = [(2, 0), (3, 0)]
    Z = [(2, -1)]
    val, pval = oracle.run_test(X=X, Y=Y, Z=Z)
    assert pval == 0.
    assert -1. <= val <= 1.

    max_abs_lag = max(abs(l) for (_, l) in X + Y + Z)
    arr = time_section(data, X + Y + Z, max_abs_lag)
    emp = empirical_max_abs_parcorr(arr, [0, 1], [2, 3], [4])
    assert np.isclose(val, emp, atol=0.01), (val, emp)


def test_multivariate_duplicate_reduces_to_univariate(svar_model):
    links, sigma2, _ = svar_model
    oracle = OracleCI(links=links, noise_variances=sigma2,
                      measure_type='parcorr')
    X, Y, Z = [(0, -1)], [(2, 0)], [(1, -1)]
    rho = oracle.get_measure(X=X, Y=Y, Z=Z)
    # A redundant duplicate of X dedups to the univariate case, so the signed
    # value is preserved exactly (not its absolute value).
    val_dup, _ = oracle.run_test(X=[(0, -1), (0, -1)], Y=Y, Z=Z)
    assert np.isclose(val_dup, rho, atol=1e-10)


def test_multivariate_parcorr_signed_picks_max_abs_pair():
    """2-dim X vs 1-dim Y: 'parcorr' returns the signed pairwise partial
    correlation of maximum magnitude (here negative)."""
    links = {0: [], 1: [],
             2: [((0, 0), 0.8, lin_f), ((1, 0), -0.6, lin_f)]}
    sigma2 = np.array([1., 2., 0.7])
    oracle = OracleCI(links=links, noise_variances=sigma2,
                      measure_type='parcorr')
    var_y = 0.8 ** 2 * 1. + 0.6 ** 2 * 2. + 0.7
    r0 = 0.8 * 1. / np.sqrt(1. * var_y)            # corr(X0, Y)
    r1 = -0.6 * 2. / np.sqrt(2. * var_y)           # corr(X1, Y), negative
    expected = r1 if abs(r1) > abs(r0) else r0     # signed max-abs
    val, _ = oracle.run_test(X=[(0, 0), (1, 0)], Y=[(2, 0)], Z=[])
    assert np.isclose(val, expected, atol=1e-10)
    assert val < 0.                                # signed, multivariate


# ---------------------------------------------------------------------------
# Tier 3: backward compatibility
# ---------------------------------------------------------------------------

def test_plain_links_unchanged():
    links = {0: [(0, -1)],
             1: [(0, -1), (1, -1)],
             2: [(1, 0)]}
    oracle = OracleCI(links=links)
    assert not oracle.population_version
    val, pval = oracle.run_test(X=[(0, -2)], Y=[(1, 0)], Z=[])
    assert (val, pval) == (1., 0.)
    val, pval = oracle.run_test(X=[(0, -2)], Y=[(2, 0)], Z=[(1, 0)])
    assert (val, pval) == (0., 1.)
    assert oracle.get_measure(X=[(0, -2)], Y=[(1, 0)], Z=[]) == 1.


def test_graph_input_unchanged():
    links = {0: [((0, -1), 0.5, lin_f)], 1: [((0, -1), 0.5, lin_f)]}
    graph = OracleCI(links=links).graph
    oracle = OracleCI(graph=graph)
    assert not oracle.population_version
    val, pval = oracle.run_test(X=[(0, -1)], Y=[(1, 0)], Z=[])
    assert (val, pval) == (1., 0.)


def test_coefficient_zero_links_consistent():
    """coeff == 0 links are absent from the graph and from the SVAR."""
    links = {0: [], 1: [((0, 0), 0., lin_f)]}
    oracle = OracleCI(links=links)
    val, pval = oracle.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[])
    assert pval == 1. and val == 0.


def test_run_test_alpha_or_thres_dependent_flag():
    links = {0: [((0, -1), 0.5, lin_f)], 1: [((0, -1), 0.5, lin_f)]}
    oracle = OracleCI(links=links)
    val, pval, dependent = oracle.run_test(
        X=[(0, -1)], Y=[(1, 0)], Z=[], alpha_or_thres=0.05)
    assert dependent and pval == 0. and abs(val) > 0.


# ---------------------------------------------------------------------------
# Tier 4: validation and edge cases
# ---------------------------------------------------------------------------

def test_non_diagonal_noise_raises():
    links = {0: [], 1: []}
    cov = np.array([[1., 0.3], [0.3, 1.]])
    with pytest.raises(ValueError, match="diagonal"):
        OracleCI(links=links, noise_variances=cov)


def test_diagonal_matrix_equals_vector():
    links = {0: [((0, -1), 0.5, lin_f)], 1: [((0, 0), 0.7, lin_f)]}
    o1 = OracleCI(links=links, noise_variances=[1.2, 0.4])
    o2 = OracleCI(links=links, noise_variances=np.diag([1.2, 0.4]))
    v1 = o1.get_measure(X=[(0, -1)], Y=[(1, 0)], Z=[])
    v2 = o2.get_measure(X=[(0, -1)], Y=[(1, 0)], Z=[])
    assert np.isclose(v1, v2, atol=1e-14)


def test_nonpositive_variance_raises():
    with pytest.raises(ValueError, match="strictly positive"):
        OracleCI(links={0: []}, noise_variances=[0.])


def test_nonstationary_explicit_raises_implicit_falls_back():
    links = {0: [((0, -1), 1.05, lin_f)]}
    # Explicit request for population statistics -> error
    with pytest.raises(ValueError, match="not stationary"):
        OracleCI(links=links, noise_variances=[1.])
    # Implicit (structure-only backward compatibility) -> warn + 0/1 oracle
    with pytest.warns(UserWarning, match="not stationary"):
        oracle = OracleCI(links=links)
    assert not oracle.population_version
    val, pval = oracle.run_test(X=[(0, -1)], Y=[(0, 0)], Z=[])
    assert (val, pval) == (1., 0.)


def test_nonstationary_only_via_contemporaneous_caught():
    """Lagged matrices alone stable, but reduced form unstable: the
    (I - A0)^{-1} reduction must catch it."""
    links = {0: [((0, -1), 0.7, lin_f), ((1, 0), 0.9, lin_f)],
             1: [((0, 0), 0.9, lin_f), ((1, -1), 0.7, lin_f)]}
    with pytest.raises(ValueError):
        OracleCI(links=links, noise_variances=[1., 1.])


def test_cyclic_contemporaneous_raises():
    links = {0: [((1, 0), 0.5, lin_f)], 1: [((0, 0), 0.5, lin_f)]}
    with pytest.raises(ValueError, match="[Cc]yclic"):
        OracleCI(links=links)


def test_nonlinear_func_falls_back_or_raises():
    links = {0: [], 1: [((0, 0), 0.5, np.sin)]}
    # Without noise_variances: silently structure-only (backward compatible)
    oracle = OracleCI(links=links)
    assert not oracle.population_version
    val, pval = oracle.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[])
    assert (val, pval) == (1., 0.)
    # With noise_variances: explicit request for population stats -> error
    with pytest.raises(ValueError, match="linear"):
        OracleCI(links=links, noise_variances=[1., 1.])


def test_get_measure_regression_no_nameerror():
    """Regression test for the missing self. in get_measure (master bug)."""
    links = {0: [(0, -1)], 1: [(0, -1)]}
    oracle = OracleCI(links=links)
    assert oracle.get_measure(X=[(0, -1)], Y=[(1, 0)], Z=[]) == 1.


def test_contemporaneous_only_process():
    """p = 0: covariance is M Sigma M^T, Gamma(k > 0) = 0."""
    links = {0: [], 1: [((0, 0), 2., lin_f)]}
    # tau_max=0 -> default window 0; set the window of the lag-1 query below.
    oracle = OracleCI(links=links, noise_variances=[1., 1.], max_condition_lag=1,
                      measure_type='parcorr')
    rho = 2. / np.sqrt(1. * (4. + 1.))
    val, _ = oracle.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[])
    assert np.isclose(val, rho, atol=1e-12)
    val, pval = oracle.run_test(X=[(0, -1)], Y=[(1, 0)], Z=[])
    assert pval == 1. and np.isclose(val, 0., atol=1e-12)


def test_val_cached_and_pval_semantics(svar_model):
    links, sigma2, _ = svar_model
    oracle = OracleCI(links=links, noise_variances=sigma2)
    v1, p1 = oracle.run_test(X=[(0, -1)], Y=[(2, 0)], Z=[])
    v2, p2 = oracle.run_test(X=[(0, -1)], Y=[(2, 0)], Z=[])
    assert (v1, p1) == (v2, p2)
    assert p1 in (0., 1.)


# ---------------------------------------------------------------------------
# measure_type default and get_dependence_measure
# ---------------------------------------------------------------------------

def test_default_measure_type_is_cmi():
    """When link functions are supplied, the default population statistic is
    the Gaussian CMI."""
    links = {0: [], 1: [((0, 0), 0.8, lin_f)]}
    oracle = OracleCI(links=links, noise_variances=[1., 1.])
    assert oracle.measure_type == 'cmi'
    val, pval = oracle.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[])
    assert pval == 0.
    assert np.isclose(val, oracle.get_population_cmi([(0, 0)], [(1, 0)], []),
                      atol=1e-12)
    assert val > 0.


def test_get_dependence_measure_matches_get_measure():
    """get_dependence_measure returns the chosen measure_type, equal to
    get_measure and run_test's val."""
    links = {0: [], 1: [((0, 0), -0.7, lin_f)]}
    for mt in ('cmi', 'parcorr'):
        oracle = OracleCI(links=links, noise_variances=[1., 1.],
                          measure_type=mt)
        gm = oracle.get_measure(X=[(0, 0)], Y=[(1, 0)], Z=[])
        gd = oracle.get_dependence_measure(X=[(0, 0)], Y=[(1, 0)], Z=[])
        val = oracle.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[])[0]
        assert np.isclose(gd, gm, atol=1e-12)
        assert np.isclose(gd, val, atol=1e-12)
    # parcorr keeps the sign of the (negative) link
    op = OracleCI(links=links, noise_variances=[1., 1.], measure_type='parcorr')
    assert op.get_dependence_measure(X=[(0, 0)], Y=[(1, 0)], Z=[]) < 0.


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
