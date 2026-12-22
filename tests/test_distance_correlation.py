"""Tests of the numpy distance correlation used by GPDC and GPDCtorch."""
import numpy as np
import pytest

from tigramite.independence_tests.distance_correlation import distance_correlation


def _naive_distance_correlation(x, y):
    """O(n^2) reference: double-centred distance matrices (Szekely et al. 2007)."""
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    A = a - a.mean(axis=0) - a.mean(axis=1)[:, None] + a.mean()
    B = b - b.mean(axis=0) - b.mean(axis=1)[:, None] + b.mean()
    dcov = (A * B).mean()
    dvar = (A * A).mean() * (B * B).mean()
    if dvar <= 0:
        return 0.
    return np.sqrt(max(dcov, 0.) / np.sqrt(dvar))


@pytest.mark.parametrize("kind", ["continuous", "ties", "identical", "discrete", "small"])
def test_matches_naive(kind):
    rng = np.random.default_rng(42)
    for _ in range(20):
        n = 4 if kind == "small" else int(rng.integers(5, 300))
        x = rng.standard_normal(n)
        y = 0.5 * x**2 + rng.standard_normal(n)
        if kind == "ties":
            x, y = np.round(x), np.round(y)
        elif kind == "identical":
            y = x.copy()
        elif kind == "discrete":
            x = rng.integers(0, 3, n).astype(float)
            y = rng.integers(0, 2, n).astype(float)
        np.testing.assert_allclose(distance_correlation(x, y),
                                   _naive_distance_correlation(x, y),
                                   rtol=0, atol=1e-12)


def test_constant_and_identical():
    x = np.arange(50.)
    assert distance_correlation(np.ones(50), x) == 0.
    assert distance_correlation(x, x) == pytest.approx(1.)
    assert distance_correlation(x, -3 * x + 1) == pytest.approx(1.)
