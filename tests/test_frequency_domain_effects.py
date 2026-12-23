"""Tests for tigramite.frequency_domain_effects.

All references are written independently of the module under test:
OLS by numpy least squares on hand-built lagged designs, path functions from
their definitions, delta-method Jacobians by central finite differences,
population autocovariances via scipy's discrete Lyapunov solver, the norm
range over an ellipsoid by dense boundary sampling, the spectral density by a
Fourier sum of autocovariances, and the sampling distribution by Monte Carlo.
"""
import itertools

import numpy as np
import pytest
import scipy.linalg as sla
from scipy.stats import chi2

import tigramite.data_processing as pp
from tigramite.frequency_domain_effects import FrequencyDomainEffects


# ----------------------------------------------------------------------
# Independent reference implementations
# ----------------------------------------------------------------------

def phi_from_coeffs(coeffs, N, p):
    """coeffs: {j: {(i, -k): c}} -> phi[k, j, i]."""
    phi = np.zeros((p + 1, N, N))
    for j, d in coeffs.items():
        for (i, lag), c in d.items():
            phi[-lag, j, i] = c
    return phi


def simulate(phi, omega, T, rng, n_rep=None, burn=300):
    """Simulate an SVAR with contemporaneous links (lag-0 DAG in phi[0])."""
    p1, N, _ = phi.shape
    B0inv = np.linalg.inv(np.eye(N) - phi[0])
    shape = (T + burn, N) if n_rep is None else (n_rep, T + burn, N)
    eta = rng.standard_normal(shape) * np.sqrt(omega)
    X = np.zeros(shape)
    for t in range(p1 - 1, T + burn):
        if n_rep is None:
            rhs = eta[t] + sum(phi[k] @ X[t - k] for k in range(1, p1))
            X[t] = B0inv @ rhs
        else:
            rhs = eta[:, t] + sum(X[:, t - k] @ phi[k].T for k in range(1, p1))
            X[:, t] = rhs @ B0inv.T
    return X[burn:] if n_rep is None else X[:, burn:]


def ols_reference(data, parents, cut):
    """Per node OLS with intercept on rows t = cut..T-1."""
    T = data.shape[0]
    out = {}
    for j, regs in parents.items():
        y = data[cut:, j]
        cols = [data[cut + lag:T + lag, i] for (i, lag) in regs]
        D = np.column_stack(cols + [np.ones(T - cut)])
        coef, *_ = np.linalg.lstsq(D, y, rcond=None)
        resid = y - D @ coef
        n, d = len(y), len(regs)
        omega = resid @ resid / (n - d - 1)
        Zc = D[:, :-1] - D[:, :-1].mean(axis=0)
        cov = omega * np.linalg.inv(Zc.T @ Zc) if d else np.zeros((0, 0))
        out[j] = (coef[:-1], cov, omega)
    return out


class PlugIn:
    """Path functions as explicit functions of the stacked coefficients."""

    def __init__(self, parents):
        self.parents = parents
        self.offsets = {}
        o = 0
        for j in sorted(parents):
            self.offsets[j] = o
            o += len(parents[j])
        self.dim = o

    def stack(self, per_node):
        th = np.zeros(self.dim)
        for j, vec in per_node.items():
            th[self.offsets[j]:self.offsets[j] + len(vec)] = vec
        return th

    def poly(self, th, i, j, z):
        o = self.offsets[j]
        return sum(th[o + r] * z ** (-lag)
                   for r, (ii, lag) in enumerate(self.parents[j]) if ii == i)

    def f(self, th, j, z):
        return 1. / (1. - self.poly(th, j, j, z))

    def h(self, th, i, j, z):
        return self.poly(th, i, j, z) * self.f(th, j, z)

    def path(self, th, path, z, weighted=False):
        val = self.f(th, path[0], z) if weighted else 1. + 0j
        for a, b in zip(path[:-1], path[1:]):
            val = val * self.h(th, a, b, z)
        return val


def fd_cov(fun, th, C, eps=1e-6):
    """Delta-method covariance of (Re, Im) of complex vector fun(th)."""
    y0 = np.atleast_1d(fun(th))
    J = np.zeros((2 * len(y0), len(th)))
    for k in range(len(th)):
        e = np.zeros_like(th)
        e[k] = eps
        d = (np.atleast_1d(fun(th + e)) - np.atleast_1d(fun(th - e))) / (2 * eps)
        J[0::2, k] = d.real
        J[1::2, k] = d.imag
    return J @ C @ J.T


def population_acs(phi, omega, maxlag):
    """Gamma(k) = E[X(t) X(t-k)^T] via the companion Lyapunov equation."""
    p1, N, _ = phi.shape
    p = max(p1 - 1, 1)
    B0inv = np.linalg.inv(np.eye(N) - phi[0])
    A = [B0inv @ (phi[k] if k < p1 else np.zeros((N, N))) for k in range(1, p + 1)]
    Su = B0inv @ np.diag(omega) @ B0inv.T
    C = np.zeros((N * p, N * p))
    C[:N, :] = np.hstack(A)
    C[N:, :-N] = np.eye(N * (p - 1))
    Q = np.zeros((N * p, N * p))
    Q[:N, :N] = Su
    G = sla.solve_discrete_lyapunov(C, Q)
    gam = [G[:N, k * N:(k + 1) * N] for k in range(p)]
    while len(gam) <= maxlag:
        k = len(gam)
        gam.append(sum(A[l] @ gam[k - 1 - l] for l in range(p)))
    return np.array(gam[:maxlag + 1])


def norm_range_bruteforce(mu, cov, gamma, n=400000, rng=None):
    """min/max ||x|| over {x: (x-mu)^T cov^+ (x-mu) <= gamma} by sampling the
    boundary of the (possibly degenerate) ellipsoid."""
    rng = np.random.default_rng(0) if rng is None else rng
    lam, U = np.linalg.eigh(cov)
    keep = lam > lam.max() * 1e-10
    lam, U = lam[keep], U[:, keep]
    r = len(lam)
    s = rng.standard_normal((n, r))
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    pts = mu[None, :] + (s * np.sqrt(gamma * lam)[None, :]) @ U.T
    norms = np.linalg.norm(pts, axis=1)
    # The point of the affine hull mu + range(cov) closest to the origin is
    # the global minimiser if it lies in the ellipsoid (interior minimum).
    a = U.T @ mu
    if np.sum(a ** 2 / lam) <= gamma:
        return np.linalg.norm(mu - U @ a), norms.max()
    return norms.min(), norms.max()


def lin_f(x):
    return x


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

# Process graph 0 -> 2, 1 -> 2, 2 -> 3, 2 -> 4, 3 -> 4 (as in [2]),
# plus a contemporaneous link 1 -> 2.
TRUE = {0: {(0, -1): 0.5},
        1: {(1, -1): 0.5},
        2: {(2, -3): -0.5, (2, -1): 0.3, (1, -1): 0.5, (1, 0): 0.3,
            (0, -2): -0.25},
        3: {(3, -1): 0.5, (2, -1): 0.5, (2, -2): 0.6},
        4: {(4, -2): 0.5, (3, -3): -0.3, (2, -2): 0.4}}
N, P = 5, 3
OMEGA = np.array([1., 0.8, 1.2, 1., 0.7])
PARENTS = {0: [(0, -1), (0, -2)],
           1: [(1, -1), (1, -2)],
           2: [(2, -1), (2, -2), (2, -3), (0, -1), (0, -2), (1, 0), (1, -1)],
           3: [(3, -1), (3, -2), (2, -1), (2, -2), (2, -3)],
           4: [(4, -1), (4, -2), (2, -1), (2, -2), (3, -1), (3, -2), (3, -3)]}
NU = np.array([0., 0.03, 0.11, 0.25, 0.37, 0.5])


@pytest.fixture(scope='module')
def fitted():
    phi = phi_from_coeffs(TRUE, N, P)
    data = simulate(phi, OMEGA, 1500, np.random.default_rng(42))
    fde = FrequencyDomainEffects(pp.DataFrame(data))
    fde.fit_model(PARENTS)
    return data, fde


# ----------------------------------------------------------------------
# Estimation
# ----------------------------------------------------------------------

def test_ols_against_reference(fitted):
    data, fde = fitted
    ref = ols_reference(data, PARENTS, cut=3)
    for j in range(N):
        coef, cov, omega = ref[j]
        got = np.array([fde.coefficients[j][par] for par in PARENTS[j]])
        np.testing.assert_allclose(got, coef, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(fde.coefficient_covariance[j], cov,
                                   rtol=1e-8, atol=1e-14)
        assert np.isclose(fde.noise_variances[j], omega, rtol=1e-9)
        assert fde.n_samples[j] == data.shape[0] - 3
    assert fde.process_parents == {0: [], 1: [], 2: [0, 1], 3: [2], 4: [2, 3]}
    for j in range(N):
        for (i, lag), c in fde.coefficients[j].items():
            assert fde.phi[-lag, j, i] == c


def test_functions_against_definitions(fitted):
    data, fde = fitted
    ref = ols_reference(data, PARENTS, cut=3)
    pi = PlugIn(PARENTS)
    th = pi.stack({j: ref[j][0] for j in range(N)})
    z = np.exp(-2j * np.pi * NU)
    for j in range(N):
        np.testing.assert_allclose(fde.get_internal_function(j, NU),
                                   pi.f(th, j, z), rtol=1e-9)
        for i in range(N):
            if i != j:
                np.testing.assert_allclose(fde.get_link_function(i, j, NU),
                                           pi.h(th, i, j, z) + 0 * z,
                                           rtol=1e-9, atol=1e-14)
    paths = [[0, 2, 4], [0, 2, 3, 4], [1, 2], [3]]
    got = fde.get_path_functions(paths, NU, weighted=True)
    for q, path in enumerate(paths):
        np.testing.assert_allclose(got[:, q], pi.path(th, path, z, True),
                                   rtol=1e-9)
    np.testing.assert_allclose(
        fde.get_path_functions(paths[:2], NU, sum_paths=True),
        pi.path(th, paths[0], z) + pi.path(th, paths[1], z), rtol=1e-9)
    # Trivial path has path function one
    np.testing.assert_allclose(fde.get_path_functions([[2]], NU)[:, 0], 1.)


@pytest.mark.parametrize("weighted,sum_paths", [(False, False), (True, False),
                                                (False, True), (True, True)])
def test_covariance_against_finite_difference_delta_method(fitted, weighted,
                                                           sum_paths):
    data, fde = fitted
    ref = ols_reference(data, PARENTS, cut=3)
    pi = PlugIn(PARENTS)
    th = pi.stack({j: ref[j][0] for j in range(N)})
    C = sla.block_diag(*[ref[j][1] for j in range(N)])
    # Paths sharing nodes and links, of different starts, and a trivial path
    paths = [[0, 2, 4], [0, 2, 3, 4], [1, 2, 4], [2, 4], [4]]
    got = fde.get_path_functions_covariance(paths, NU, weighted=weighted,
                                            sum_paths=sum_paths)
    for k, nu in enumerate(NU):
        z = np.exp(-2j * np.pi * nu)
        if sum_paths:
            fun = lambda t: sum(pi.path(t, pth, z, weighted) for pth in paths)
        else:
            fun = lambda t: np.array([pi.path(t, pth, z, weighted)
                                      for pth in paths])
        expected = fd_cov(fun, th, C)
        np.testing.assert_allclose(got[k], expected, rtol=1e-5,
                                   atol=1e-7 * np.abs(expected).max())


def test_covariance_on_cyclic_process_graph():
    # Lagged feedback 0 <-> 1: explicit path functions are still well defined
    true = {0: {(0, -1): 0.4, (1, -2): 0.3}, 1: {(1, -1): 0.3, (0, -1): 0.5}}
    parents = {0: [(0, -1), (0, -2), (1, -1), (1, -2)],
               1: [(1, -1), (1, -2), (0, -1), (0, -2)]}
    phi = phi_from_coeffs(true, 2, 2)
    data = simulate(phi, np.ones(2), 800, np.random.default_rng(3))
    fde = FrequencyDomainEffects(pp.DataFrame(data)).fit_model(parents)
    ref = ols_reference(data, parents, cut=2)
    pi = PlugIn(parents)
    th = pi.stack({j: ref[j][0] for j in range(2)})
    C = sla.block_diag(*[ref[j][1] for j in range(2)])
    walks = [[0, 1], [0, 1, 0, 1]]  # second walk repeats both links
    got = fde.get_path_functions_covariance(walks, NU[1:5], weighted=True)
    for k, nu in enumerate(NU[1:5]):
        z = np.exp(-2j * np.pi * nu)
        expected = fd_cov(lambda t: np.array(
            [pi.path(t, w, z, True) for w in walks]), th, C)
        np.testing.assert_allclose(got[k], expected, rtol=1e-5,
                                   atol=1e-7 * np.abs(expected).max())
    with pytest.raises(ValueError, match="cycle"):
        fde.get_causal_paths(0, 1)


# ----------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------

def test_wald_statistic_and_degrees_of_freedom(fitted):
    _, fde = fitted
    paths = [[0, 2, 4], [2, 4]]
    for sum_paths in (False, True):
        stat, pval, dof = fde.get_wald_test(paths, NU, sum_paths=sum_paths)
        vals = fde.get_path_functions(paths, NU, sum_paths=sum_paths)
        vals = vals.reshape(len(NU), -1)
        cov = fde.get_path_functions_covariance(paths, NU, sum_paths=sum_paths)
        m = vals.shape[1]
        for k, nu in enumerate(NU):
            x = np.empty(2 * m)
            x[0::2], x[1::2] = vals[k].real, vals[k].imag
            # Functions are real at nu = 0 and 0.5
            expected_dof = m if nu in (0., 0.5) else 2 * m
            assert dof[k] == expected_dof
            if expected_dof == 2 * m:
                expected = x @ np.linalg.solve(cov[k], x)
            else:
                xr = x[0::2]
                expected = xr @ np.linalg.solve(cov[k][0::2, 0::2], xr)
            assert np.isclose(stat[k], expected, rtol=1e-6)
            assert np.isclose(pval[k], chi2.sf(expected, expected_dof),
                              rtol=1e-6, atol=1e-300)


def test_single_coefficient_link_has_rank_one():
    # 0 -> 1 with a single lag and no autodependence of 1 (AL2 violated):
    # h_{0,1}(z) = phi z^2 has one real degree of freedom.
    rng = np.random.default_rng(5)
    x0 = rng.standard_normal(600)
    x1 = np.zeros(600)
    x1[2:] = 0.4 * x0[:-2]
    x1 += rng.standard_normal(600)
    fde = FrequencyDomainEffects(pp.DataFrame(np.column_stack([x0, x1])))
    fde.fit_model({0: [], 1: [(0, -2)]})
    stat, pval, dof = fde.get_wald_test([[0, 1]], [0.1, 0.2, 0.3])
    assert np.all(dof == 1)
    c = fde.coefficients[1][(0, -2)]
    v = fde.coefficient_covariance[1][0, 0]
    np.testing.assert_allclose(stat, c ** 2 / v, rtol=1e-8)


@pytest.mark.parametrize("seed", range(12))
def test_norm_range_on_ellipsoid_bruteforce(seed):
    rng = np.random.default_rng(seed)
    dim = [2, 2, 3, 4][seed % 4]
    A = rng.standard_normal((dim, dim))
    cov = A @ A.T * 10 ** rng.uniform(-3, 0)
    if seed % 3 == 0:  # rank deficient
        lam, U = np.linalg.eigh(cov)
        lam[0] = 0.
        cov = U @ np.diag(lam) @ U.T
    mu = rng.standard_normal(dim) * rng.choice([0.01, 0.3, 2.])
    if seed % 5 == 0:  # hard case: mu orthogonal to the largest axis
        lam, U = np.linalg.eigh(cov)
        mu = mu - U[:, -1] * (U[:, -1] @ mu)
    gamma = chi2.ppf(0.9, df=dim)
    lam, U = FrequencyDomainEffects._eig_psd(cov)
    a = U.T @ mu
    perp2 = max(mu @ mu - a @ a, 0.)
    dmin, dmax = FrequencyDomainEffects._norm_range_on_ellipsoid(a, lam, gamma)
    got = np.sqrt(perp2 + np.array([dmin, dmax]) ** 2)
    bmin, bmax = norm_range_bruteforce(mu, cov, gamma, rng=rng)
    # Sampling can only underestimate the max and overestimate the min.
    assert got[1] >= bmax - 1e-9 and got[1] <= bmax * (1 + 2e-3) + 1e-9
    assert got[0] <= bmin + 1e-9 and got[0] >= bmin - 2e-3 * bmax - 1e-9


def test_confidence_interval_contains_estimate_and_squares(fitted):
    _, fde = fitted
    paths = [[2, 3, 4]]
    ci = fde.get_confidence_interval(paths, NU)
    est = np.abs(fde.get_path_functions(paths, NU)[:, 0])
    assert np.all(ci[0] <= est + 1e-12) and np.all(est <= ci[1] + 1e-12)
    ci2 = fde.get_confidence_interval(paths, NU, squared=True)
    np.testing.assert_allclose(ci2, ci ** 2)
    wide = fde.get_confidence_interval(paths, NU, conf_lev=0.99)
    assert np.all(wide[0] <= ci[0] + 1e-12) and np.all(wide[1] >= ci[1] - 1e-12)


def test_monte_carlo_covariance_size_and_coverage():
    """Sampling distribution: empirical covariance of the estimates equals the
    population delta-method covariance, the Wald test holds its size under a
    null link, and the modulus confidence interval covers."""
    true = {0: {(0, -1): 0.5},
            1: {(1, -1): 0.4, (0, -1): 0.5, (0, -2): 0.3},
            2: {(2, -2): 0.4}}  # 1 -> 2 is in the model but has zero effect
    parents = {0: [(0, -1), (0, -2)],
               1: [(1, -1), (1, -2), (0, -1), (0, -2)],
               2: [(2, -1), (2, -2), (1, -1), (1, -2)]}
    n, p = 3, 2
    phi = phi_from_coeffs(true, n, p)
    omega = np.ones(n)
    T, R = 800, 400
    nu = np.array([0.07, 0.2, 0.41])
    X = simulate(phi, omega, T, np.random.default_rng(11), n_rep=R)

    pi = PlugIn(parents)
    th0 = pi.stack({j: np.array([true[j].get(par, 0.) for par in parents[j]])
                    for j in range(n)})
    gam = population_acs(phi, omega, p + 2)
    def regcov(regs):
        S = np.empty((len(regs), len(regs)))
        for r1, (a, l1) in enumerate(regs):
            for r2, (b, l2) in enumerate(regs):
                d = l1 - l2  # E[X_a(t+l1) X_b(t+l2)]
                S[r1, r2] = gam[d][a, b] if d >= 0 else gam[-d][b, a]
        return S
    T_eff = T - p
    C0 = sla.block_diag(*[omega[j] * np.linalg.inv(regcov(parents[j])) / T_eff
                          for j in range(n)])

    est = np.empty((R, len(nu)), complex)
    pnull = np.empty((R, len(nu)))
    cover = np.empty((R, len(nu)), bool)
    est_cov = np.zeros((len(nu), 2, 2))
    true_h01 = np.abs([pi.h(th0, 0, 1, np.exp(-2j * np.pi * v)) for v in nu])
    for r in range(R):
        fde = FrequencyDomainEffects(pp.DataFrame(X[r])).fit_model(parents)
        est[r] = fde.get_link_function(0, 1, nu)
        est_cov += fde.get_path_functions_covariance([[0, 1]], nu) / R
        pnull[r] = fde.get_wald_test([[1, 2]], nu)[1]
        ci = fde.get_confidence_interval([[0, 1]], nu)
        cover[r] = (ci[0] <= true_h01) & (true_h01 <= ci[1])
    for k, v in enumerate(nu):
        z = np.exp(-2j * np.pi * v)
        pop = fd_cov(lambda t: pi.h(t, 0, 1, z), th0, C0)
        emp = np.cov(np.vstack([est[:, k].real, est[:, k].imag]))
        # Empirical vs population (MC error ~ sqrt(2/R) = 7%)
        np.testing.assert_allclose(np.diag(emp), np.diag(pop), rtol=0.25)
        np.testing.assert_allclose(np.diag(est_cov[k]), np.diag(pop), rtol=0.1)
    size = np.mean(pnull < 0.05, axis=0)
    assert np.all(size > 0.015) and np.all(size < 0.095), size
    coverage = np.mean(cover, axis=0)
    assert np.all(coverage >= 0.92), coverage


# ----------------------------------------------------------------------
# Spectral quantities and graph helpers
# ----------------------------------------------------------------------

def test_spectral_density_against_autocovariance_and_trek_rule(fitted):
    _, fde = fitted
    S = fde.get_spectral_density(NU)
    gam = population_acs(fde.phi, fde.noise_variances, 400)
    for k, nu in enumerate(NU):
        z = np.exp(-2j * np.pi * nu)
        fourier = gam[0] + sum(gam[l] * z ** l + gam[l].T * z ** (-l)
                               for l in range(1, 401))
        np.testing.assert_allclose(S[k], fourier, rtol=1e-8, atol=1e-10)
    # Trek rule on the acyclic process graph: S_v = sum_u |h^{P(u,v)}|^2 S^I_u
    for v in range(N):
        total = np.zeros(len(NU))
        for u in range(N):
            try:
                paths = fde.get_causal_paths(u, v)
            except ValueError:
                raise
            if not paths:
                continue
            h = fde.get_path_functions(paths, NU, sum_paths=True)
            f = fde.get_internal_function(u, NU)
            total += np.abs(h) ** 2 * fde.noise_variances[u] * np.abs(f) ** 2
        np.testing.assert_allclose(S[:, v, v].real, total, rtol=1e-9)


def test_spectral_contribution_decomposition(fitted):
    _, fde = fitted
    paths = [[2, 4], [2, 3, 4]]
    total = fde.get_spectral_contribution(paths, NU)
    parts = sum(fde.get_spectral_contribution(paths, NU, origin=u)
                for u in range(N))
    np.testing.assert_allclose(parts, total, rtol=1e-9)
    # Contribution paths: P(u, 2) + paths
    assert fde.get_contribution_paths(0, paths) == [[0, 2, 4], [0, 2, 3, 4]]
    assert fde.get_contribution_paths(4, paths) == []
    np.testing.assert_allclose(
        fde.get_spectral_contribution(paths, NU, origin=3), 0.)


def test_causal_paths_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(30):
        n = 6
        order = rng.permutation(n)
        adj = np.zeros((n, n), bool)
        for a, b in itertools.combinations(range(n), 2):
            if rng.random() < 0.45:
                adj[order[a], order[b]] = True
        parents = {j: [(i, -1) for i in range(n) if adj[i, j]] + [(j, -1)]
                   for j in range(n)}
        data = rng.standard_normal((60, n))
        fde = FrequencyDomainEffects(pp.DataFrame(data)).fit_model(parents)
        for s, t in itertools.permutations(range(n), 2):
            expected = []
            for r in range(0, n - 1):
                for mid in itertools.permutations(
                        [v for v in range(n) if v not in (s, t)], r):
                    seq = [s, *mid, t]
                    if all(adj[a, b] for a, b in zip(seq[:-1], seq[1:])):
                        expected.append(seq)
            got = fde.get_causal_paths(s, t)
            assert sorted(got) == sorted(expected)


def test_multiple_datasets_pooled():
    phi = phi_from_coeffs({0: {(0, -1): 0.5}, 1: {(0, -1): 0.6}}, 2, 1)
    rng = np.random.default_rng(9)
    d1 = simulate(phi, np.ones(2), 300, rng)
    d2 = simulate(phi, np.ones(2), 200, rng)
    parents = {0: [(0, -1)], 1: [(1, -1), (0, -1)]}
    fde = FrequencyDomainEffects(pp.DataFrame({0: d1, 1: d2},
                                              analysis_mode='multiple'))
    fde.fit_model(parents)
    # Reference: stacked designs of both datasets, common intercept
    y = np.concatenate([d1[1:, 1], d2[1:, 1]])
    D = np.column_stack([np.concatenate([d1[:-1, 1], d2[:-1, 1]]),
                         np.concatenate([d1[:-1, 0], d2[:-1, 0]]),
                         np.ones(len(y))])
    coef = np.linalg.lstsq(D, y, rcond=None)[0]
    np.testing.assert_allclose(
        [fde.coefficients[1][(1, -1)], fde.coefficients[1][(0, -1)]],
        coef[:2], rtol=1e-9)
    assert fde.n_samples[1] == len(y)


# ----------------------------------------------------------------------
# Input validation (no silent wrong answers)
# ----------------------------------------------------------------------

def test_input_validation(fitted):
    data, fde = fitted
    with pytest.raises(ValueError, match="0 <= nu <= 0.5"):
        fde.get_path_functions([[0, 2]], [0.6])
    with pytest.raises(ValueError, match="not a link"):
        fde.get_path_functions([[0, 4]], NU)
    with pytest.raises(ValueError, match="not a link"):
        fde.get_wald_test([[4, 2]], NU)
    with pytest.raises(ValueError, match="same start and end"):
        fde.get_spectral_contribution([[0, 2], [1, 2]], NU)
    with pytest.raises(ValueError, match="internal"):
        fde.get_link_function(2, 2, NU)
    df = pp.DataFrame(data)
    with pytest.raises(ValueError, match="cycle"):
        FrequencyDomainEffects(df).fit_model(
            {0: [(1, 0)], 1: [(0, 0)], 2: [], 3: [], 4: []})
    with pytest.raises(ValueError, match="each of the N"):
        FrequencyDomainEffects(df).fit_model({0: []})
    with pytest.raises(ValueError, match="listed twice"):
        FrequencyDomainEffects(df).fit_model(
            {0: [(0, -1), (0, -1)], 1: [], 2: [], 3: [], 4: []})
    with pytest.raises(ValueError, match="fit_model"):
        FrequencyDomainEffects(df).get_link_function(0, 2, NU)
    vdf = pp.DataFrame(data, vector_vars={0: [(0, 0), (1, 0)], 1: [(2, 0)]})
    with pytest.raises(ValueError, match="vector"):
        FrequencyDomainEffects(vdf)
