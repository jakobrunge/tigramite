"""The ``dispersed_lags`` option of ``generate_structural_causal_process``.

With ``dispersed_lags=True`` each cross-link is spread over all its lags
(lagged links 1..max_lag, contemporaneous links 0..max_lag), each lag with the
drawn coefficient divided by the number of lags. The default draws one lag
per link and is unchanged.
"""
import numpy as np
import pytest

from tigramite.toymodels import structural_causal_processes as toys


def _cross_links(links):
    """{(i, j): [(lag, coeff), ...]} of the cross-links (i != j)."""
    out = {}
    for j, props in links.items():
        for ((i, lag), c, _) in props:
            if i != j:
                out.setdefault((i, j), []).append((abs(lag), c))
    return {key: sorted(val) for key, val in out.items()}


def test_default_is_one_lag_per_link():
    links, _ = toys.generate_structural_causal_process(
        N=3, L=3, max_lag=3, seed=4, noise_seed=4)
    cross = _cross_links(links)
    assert cross and all(len(v) == 1 for v in cross.values())
    links_false, _ = toys.generate_structural_causal_process(
        N=3, L=3, max_lag=3, seed=4, noise_seed=4, dispersed_lags=False)
    assert _cross_links(links_false) == cross


def test_lagged_links_spread_over_all_lags():
    max_lag = 3
    coeffs = [-0.6, 0.6]
    links, _ = toys.generate_structural_causal_process(
        N=3, L=3, max_lag=max_lag, seed=4, noise_seed=4,
        dependency_coeffs=coeffs, dispersed_lags=True)
    cross = _cross_links(links)
    assert cross
    for entries in cross.values():
        assert [lag for lag, _ in entries] == list(range(1, max_lag + 1))
        cs = [c for _, c in entries]
        assert np.allclose(cs, cs[0])
        # the summed effect is one of the drawn coefficients
        assert np.isclose(sum(cs), coeffs).any()


def test_contemporaneous_links_include_lag_zero():
    max_lag = 2
    links, _ = toys.generate_structural_causal_process(
        N=4, L=6, contemp_fraction=1.0, max_lag=max_lag, seed=2, noise_seed=2,
        dispersed_lags=True)
    cross = _cross_links(links)
    assert cross
    for entries in cross.values():
        assert [lag for lag, _ in entries] == list(range(max_lag + 1))


def test_nonlinear_raises():
    with pytest.raises(ValueError, match="dispersed_lags"):
        toys.generate_structural_causal_process(
            N=3, L=3, max_lag=2, seed=1, noise_seed=1,
            dependency_funcs=['nonlinear'], dispersed_lags=True)


def test_with_ensure_stationarity():
    links, noises = toys.generate_structural_causal_process(
        N=3, L=3, max_lag=3, seed=5, noise_seed=5, dispersed_lags=True,
        ensure_stationarity=True, linear_tail_threshold=4.0,
        max_stationarity_attempts=2000)
    assert toys.check_stationarity(links) is True
    data, nonstationary = toys.structural_causal_process(
        links, T=500, noises=noises, seed=5)
    assert not nonstationary and np.isfinite(data).all()
