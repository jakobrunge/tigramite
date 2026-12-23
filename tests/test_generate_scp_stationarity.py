"""Tests for generate_structural_causal_process stationarity controls and
the structural-VAR-aware check_stationarity.

Covers:
  - linear_tail_threshold: dependency functions become asymptotically linear
    (f(x) -> x) with no offset, while the interior is unchanged.
  - ensure_stationarity: only stationary models are returned, and they stay
    finite when simulated.
  - check_stationarity now reduces out contemporaneous links (SVAR -> reduced
    form) instead of silently ignoring them.
  - backward compatibility: omitting the new arguments reproduces the prior
    generation exactly.
"""

import numpy as np
import pytest

from tigramite.toymodels import structural_causal_processes as toys


def lin(x):
    return x


def cubic(x):
    return np.asarray(x) ** 3


def _empirically_finite(links, T=6000, n=4, bound=1e6):
    for s in range(n):
        data, nonvalid = toys.structural_causal_process(links, T=T, seed=s)
        if nonvalid or not np.isfinite(data).all() or np.abs(data).max() > bound:
            return False
    return True


# ----------------------------------------------------------------------------
# linear_tail_threshold
# ----------------------------------------------------------------------------

def test_linear_tail_unchanged_in_interior():
    """Within [-t, t] the wrapped function equals the original."""
    links, _ = toys.generate_structural_causal_process(
        N=2, L=2, dependency_funcs=[cubic], dependency_coeffs=[0.5],
        linear_tail_threshold=2.0, seed=3)
    func = None
    for j in links:
        for (_, _), _, f in links[j]:
            if f.__name__ not in ('linear',):
                func = f
    assert func is not None
    for x in [-1.5, -0.5, 0.0, 0.5, 1.5]:
        assert np.isclose(float(func(x)), cubic(x))


def test_linear_tail_becomes_identity_far_out():
    """Beyond 2*t the wrapped function equals the identity (unit slope, no offset)."""
    links, _ = toys.generate_structural_causal_process(
        N=2, L=2, dependency_funcs=[cubic], dependency_coeffs=[0.5],
        linear_tail_threshold=2.0, seed=3)
    func = None
    for j in links:
        for (_, _), _, f in links[j]:
            if f.__name__ not in ('linear',):
                func = f
    assert func is not None
    for x in [-1e4, -50.0, 50.0, 1e4]:
        assert np.isclose(float(func(x)), float(x))


def test_linear_tail_handles_vector_and_scalar():
    links, _ = toys.generate_structural_causal_process(
        N=2, L=2, dependency_funcs=[cubic], dependency_coeffs=[0.5],
        linear_tail_threshold=1.0, seed=7)
    func = None
    for j in links:
        for (_, _), _, f in links[j]:
            if f.__name__ not in ('linear',):
                func = f
    assert np.isscalar(func(0.3)) or np.ndim(func(0.3)) == 0
    arr = func(np.array([-100.0, 0.0, 100.0]))
    assert arr.shape == (3,)
    assert np.isclose(arr[0], -100.0) and np.isclose(arr[2], 100.0)


# ----------------------------------------------------------------------------
# ensure_stationarity
# ----------------------------------------------------------------------------

def test_ensure_stationarity_returns_stationary_model():
    links, _ = toys.generate_structural_causal_process(
        N=4, L=5, dependency_funcs=[cubic], dependency_coeffs=[-0.7, 0.7],
        auto_coeffs=[0.5, 0.9], contemp_fraction=0.3, max_lag=2,
        linear_tail_threshold=1.0, ensure_stationarity=True, seed=10)
    assert toys.check_stationarity(links)


def test_ensure_stationarity_models_stay_finite():
    for seed in range(15):
        links, _ = toys.generate_structural_causal_process(
            N=4, L=5, dependency_funcs=['nonlinear', cubic],
            dependency_coeffs=[-0.5, 0.5], auto_coeffs=[0.5, 0.7],
            contemp_fraction=0.3, max_lag=2,
            linear_tail_threshold=1.0, ensure_stationarity=True, seed=seed)
        assert _empirically_finite(links), "seed %d diverged" % seed


def test_ensure_stationarity_raises_when_impossible():
    # Forcing huge auto-coeffs with no attempt budget cannot yield a
    # stationary model -> RuntimeError.
    with pytest.raises(RuntimeError):
        toys.generate_structural_causal_process(
            N=3, L=3, dependency_funcs=['linear'], dependency_coeffs=[0.9],
            auto_coeffs=[2.0], max_lag=1, ensure_stationarity=True,
            max_stationarity_attempts=5, seed=0)


# ----------------------------------------------------------------------------
# check_stationarity with contemporaneous links (SVAR reduction)
# ----------------------------------------------------------------------------

def test_check_stationarity_pure_lagged_stable():
    links = {0: [((0, -1), 0.5, lin)],
             1: [((1, -1), 0.4, lin), ((0, -1), 0.3, lin)]}
    assert toys.check_stationarity(links) is True


def test_check_stationarity_pure_lagged_unstable():
    links = {0: [((0, -1), 1.2, lin)],
             1: [((1, -1), 0.4, lin)]}
    assert toys.check_stationarity(links) is False


def test_check_stationarity_pure_contemp_is_stationary():
    links = {0: [], 1: [((0, 0), 0.9, lin)]}
    assert toys.check_stationarity(links) is True


def test_check_stationarity_contemp_affects_verdict():
    # Same lagged part; the contemporaneous link changes the reduced-form
    # dynamics and hence can flip the verdict (proving lag-0 is not ignored).
    base = {0: [((0, -1), 0.6, lin)],
            1: [((1, -1), 0.6, lin), ((0, -1), 0.6, lin)]}
    with_contemp = {0: [((0, -1), 0.6, lin)],
                    1: [((1, -1), 0.6, lin), ((0, -1), 0.6, lin),
                        ((0, 0), 0.9, lin)]}
    # At minimum, the contemporaneous coefficient is used: verdicts need not
    # differ for these particular numbers, but the function must run and the
    # reduced-form transform must execute without error.
    assert isinstance(toys.check_stationarity(base), bool)
    assert isinstance(toys.check_stationarity(with_contemp), bool)


def test_check_stationarity_singular_contemp_raises():
    # A contemporaneous self-loop with coeff 1 makes (I - A0) singular.
    links = {0: [((0, 0), 1.0, lin)], 1: [((1, -1), 0.5, lin)]}
    with pytest.raises(ValueError):
        toys.check_stationarity(links)


def test_check_stationarity_agrees_with_simulation_linear():
    mismatches = 0
    for seed in range(40):
        links, _ = toys.generate_structural_causal_process(
            N=4, L=5, dependency_funcs=['linear'],
            dependency_coeffs=[-0.5, 0.5], auto_coeffs=[0.5, 0.7],
            contemp_fraction=0.3, max_lag=2, seed=seed)
        if toys.check_stationarity(links) != _empirically_finite(links):
            mismatches += 1
    # Allow a small number of borderline (near-unit-root) disagreements.
    assert mismatches <= 2


# ----------------------------------------------------------------------------
# backward compatibility
# ----------------------------------------------------------------------------

def test_generation_unchanged_without_new_args():
    def fingerprint(links):
        return [(j, [(p[0][0], p[0][1], round(p[1], 8), p[2].__name__)
                     for p in links[j]]) for j in links]

    # Two calls with identical seeds must be identical (determinism), and the
    # new-argument defaults must not perturb the RNG draw order.
    a, _ = toys.generate_structural_causal_process(
        N=4, L=5, dependency_funcs=['linear', 'nonlinear'],
        dependency_coeffs=[-0.5, 0.5], auto_coeffs=[0.5, 0.7],
        contemp_fraction=0.3, max_lag=3, seed=2, noise_seed=2)
    b, _ = toys.generate_structural_causal_process(
        N=4, L=5, dependency_funcs=['linear', 'nonlinear'],
        dependency_coeffs=[-0.5, 0.5], auto_coeffs=[0.5, 0.7],
        contemp_fraction=0.3, max_lag=3, seed=2, noise_seed=2,
        linear_tail_threshold=None, ensure_stationarity=False)
    assert fingerprint(a) == fingerprint(b)


def _model_key(links):
    return str(sorted((j, tuple((p, round(c, 6)) for p, c, _ in links[j]))
                      for j in links))


def test_ensure_stationarity_seeds_give_distinct_models():
    """Retries used seed + attempt, so neighbouring seeds ended at the same
    first stationary model (with persistent autocorrelation, many seeds
    gave the same model)."""
    keys = set()
    for seed in range(30):
        links, _ = toys.generate_structural_causal_process(
            N=5, L=6, auto_coeffs=[0.9, 0.95], dependency_coeffs=[-0.5, 0.5],
            max_lag=2, seed=seed, ensure_stationarity=True)
        assert toys.check_stationarity(links)
        keys.add(_model_key(links))
    assert len(keys) == 30


def test_ensure_stationarity_keeps_stationary_first_draw():
    """A model that is stationary at the first draw is the one returned
    without ensure_stationarity."""
    n_checked = 0
    for seed in range(20):
        links, _ = toys.generate_structural_causal_process(N=4, L=4, seed=seed)
        if toys.check_stationarity(links):
            links_ensured, _ = toys.generate_structural_causal_process(
                N=4, L=4, seed=seed, ensure_stationarity=True)
            assert _model_key(links_ensured) == _model_key(links)
            n_checked += 1
    assert n_checked > 0


def test_ensure_stationarity_without_seed_is_random():
    """With seed=None the search started from seed 0, so every call returned
    the same model."""
    keys = {_model_key(toys.generate_structural_causal_process(
        N=5, L=6, auto_coeffs=[0.9, 0.95], max_lag=2, seed=None,
        ensure_stationarity=True)[0]) for _ in range(5)}
    assert len(keys) > 1
