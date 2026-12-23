"""Regression tests for LPCMCI, SVAR-FCI and SVAR-RFCI."""
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.independence_tests.oracle_conditional_independence import OracleCI
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.lpcmci import LPCMCI
from tigramite.further_methods.svarfci import SVARFCI
from tigramite.further_methods.svarrfci import SVARRFCI

METHODS = [(LPCMCI, 'run_lpcmci'), (SVARFCI, 'run_svarfci'),
           (SVARRFCI, 'run_svarrfci')]


def nonlin(x):
    return 2. * x


def _noise(N, T=200, seed=1):
    return pp.DataFrame(np.random.RandomState(seed).randn(T, N))


@pytest.mark.parametrize("cls, method", METHODS)
def test_link_assumptions_without_directed_path_accepted(cls, method):
    """The check for almost directed cycles inverted a float matrix and
    compared the entries with zero: round-off (-1.1e-16) was taken for a
    directed path and these consistent assumptions were rejected."""
    link_assumptions = {
        0: {(0, -1): '-?>', (0, -2): '-?>', (1, 0): '<?-'},
        1: {(0, 0): '-?>', (0, -2): '-?>', (1, -1): 'o?>'}}
    results = getattr(cls(_noise(2), ParCorr()), method)(
        tau_max=2, link_assumptions=link_assumptions)
    assert results['graph'].shape == (2, 2, 3)


@pytest.mark.parametrize("cls, method", METHODS)
def test_link_assumptions_almost_directed_cycle_rejected(cls, method):
    """X0(t-1) --> X1(t-1) --> X2(t) is a directed path from X0(t-1) to
    X2(t), so X0(t-1) cannot be a non-ancestor of X2(t)."""
    link_assumptions = {
        0: {(1, 0): '<?-'},
        1: {(0, 0): '-?>', (2, -1): 'o?>'},
        2: {(1, 0): '-?>', (0, 0): '<?>', (0, -1): '<?>'}}
    link_assumptions[1][(2, 0)] = '<?-'
    link_assumptions[0][(2, 0)] = '<?>'
    with pytest.raises(ValueError, match="directed path"):
        getattr(cls(_noise(3), ParCorr()), method)(
            tau_max=1, link_assumptions=link_assumptions)


@pytest.mark.parametrize("cls, method", METHODS)
def test_absent_lag_zero_link_with_unspecified_mirror(cls, method):
    """A link that is not specified is absent, so '' on one side of a
    contemporaneous pair is consistent with no entry on the other side."""
    link_assumptions = {0: {(1, -1): 'o?>', (1, 0): ''},
                        1: {(0, -1): 'o?>'}}
    graph = getattr(cls(_noise(2), ParCorr()), method)(
        tau_max=1, link_assumptions=link_assumptions)['graph']
    assert graph[0, 1, 0] == '' and graph[1, 0, 0] == ''


def test_svarrfci_orients_known_links():
    """The orientation rules of SVAR-RFCI matched only links with middle
    mark '?', so links declared as known (middle mark '-') were never
    oriented."""
    links = {0: [((0, -1), 1., nonlin)],
             1: [((0, -1), 1., nonlin)],
             2: [((1, -1), 1., nonlin)]}
    tau_max = 2

    def run(link_assumptions=None):
        oracle = OracleCI(links=links, observed_vars=[0, 1, 2], tau_max=3)
        return SVARRFCI(_noise(3, T=30), oracle).run_svarrfci(
            tau_max=tau_max, link_assumptions=link_assumptions)['graph']

    graph = run()
    assert graph[0, 1, 1] == '-->' and graph[1, 2, 1] == '-->'
    # the true adjacencies are given as known, the orientations are left open
    link_assumptions = {j: {} for j in range(3)}
    for j in range(3):
        for i in range(3):
            for tau in range(tau_max + 1):
                if tau == 0 and i == j:
                    continue
                known = graph[i, j, tau] != ''
                if tau == 0:
                    link_assumptions[j][(i, 0)] = 'o-o' if known else 'o?o'
                else:
                    link_assumptions[j][(i, -tau)] = 'o->' if known else 'o?>'
    np.testing.assert_array_equal(run(link_assumptions), graph)


# Graph of the run below with the patterns of the original code (literal
# middle mark '?'); upper triangle at lag zero
REFERENCE = {(0, 0, 1): '-->', (0, 1, 1): '-->', (1, 1, 1): '-->',
             (1, 2, 0): '<-o', (1, 2, 1): 'o->', (1, 3, 1): '-->',
             (2, 2, 1): '<->', (2, 3, 0): '-->'}


@pytest.mark.parametrize("flag", [True, False])
def test_svarrfci_without_assumptions_unchanged(flag):
    """Without link assumptions all middle marks are '?' during the
    orientation phase, so the wildcard patterns give the same graph, with
    and without fix_all_edges_before_final_orientation."""
    rng = np.random.default_rng(0)
    T = 500
    data = rng.standard_normal((T, 5))
    for t in range(1, T):
        data[t, 4] += 0.5 * data[t - 1, 4]
        data[t, 0] += 0.5 * data[t - 1, 0]
        data[t, 1] += (0.4 * data[t - 1, 1] + 0.6 * data[t - 1, 0]
                       + 0.8 * data[t, 4])
        data[t, 2] += 0.4 * data[t - 1, 2] + 0.8 * data[t, 4]
        data[t, 3] += 0.6 * data[t, 2] + 0.5 * data[t - 1, 1]
    graph = SVARRFCI(pp.DataFrame(data[:, :4]), ParCorr()).run_svarrfci(
        tau_max=2, pc_alpha=0.05,
        fix_all_edges_before_final_orientation=flag)['graph']
    found = {(int(i), int(j), int(tau)): str(graph[i, j, tau])
             for i, j, tau in zip(*np.where(graph != ''))
             if tau > 0 or i < j}
    assert found == REFERENCE
