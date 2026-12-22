"""Tests of PCMCI-Omega (Gao et al., NeurIPS 2023) and of the semi-stationary
toy model."""
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.toymodels import structural_causal_processes as toys
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.further_methods import PCMCIOmega
from tigramite.pcmci import PCMCI


def lin(x):
    return x


# X0: periodicity 1; X1: periodicity 2 (X0 -> X1 only in phase 0);
# X2: periodicity 3 (X1 -> X2 at lag 2 only in phase 1)
LINKS = {0: [[((0, -1), 0.5, lin)]],
         1: [[((1, -1), 0.4, lin), ((0, -1), 0.8, lin)],
             [((1, -1), 0.4, lin)]],
         2: [[((2, -1), 0.5, lin)], [((1, -2), 0.7, lin)],
             [((2, -1), 0.5, lin)]]}

TRUE_PARENTS = {0: [[(0, -1)]],
                1: [[(0, -1), (1, -1)], [(1, -1)]],
                2: [[(2, -1)], [(1, -2)], [(2, -1)]]}


def _parents(results, j, k):
    N, tau_plus_one = results['graph'].shape[0], results['graph'].shape[2]
    return sorted((i, -tau) for i in range(N) for tau in range(tau_plus_one)
                  if results['phase_graph'][k, i, j, tau] == '-->')


@pytest.fixture(scope="module")
def results():
    data, nonvalid = toys.semi_stationary_process(LINKS, T=3000, seed=1)
    assert not nonvalid
    method = PCMCIOmega(pp.DataFrame(data), ParCorr())
    return method.run_pcmciomega(tau_max=2, omega_max=4)


def test_periodicities_and_phase_parents(results):
    np.testing.assert_array_equal(results['omega'], [1, 2, 3])
    for j, phases in TRUE_PARENTS.items():
        for k, parents in enumerate(phases):
            assert _parents(results, j, k) == sorted(parents)
    # entries beyond the estimated periodicity are empty
    assert (results['phase_graph'][2:, :, 1, :] == '').all()
    assert (results['phase_p_matrix'][2:, :, 1, :] == 1.).all()


def test_union_graph_and_p_matrix(results):
    union = (results['phase_graph'] == '-->').any(axis=0)
    np.testing.assert_array_equal(results['graph'] == '-->', union)
    np.testing.assert_array_equal(results['p_matrix'],
                                  results['phase_p_matrix'].min(axis=0))
    assert (results['graph'][:, :, 0] == '').all()


def test_omega_estimate_is_the_min_max_rule(results):
    scores = results['omega_scores']
    assert scores.shape == (3, 4)
    np.testing.assert_array_equal(results['omega'],
                                  np.argmin(scores, axis=1) + 1)


def test_graphs_over_period(results):
    graphs, p_matrices, _ = PCMCIOmega.get_graphs_over_period(results)
    assert graphs.shape == (6, 3, 3, 3)           # lcm(1, 2, 3) = 6
    for p in range(6):
        for j in range(3):
            k = p % results['omega'][j]
            np.testing.assert_array_equal(
                graphs[p, :, j, :], results['phase_graph'][k, :, j, :])
            np.testing.assert_array_equal(
                p_matrices[p, :, j, :], results['phase_p_matrix'][k, :, j, :])


def test_omega_one_equals_mci_with_the_supersets():
    data, _ = toys.semi_stationary_process(LINKS, T=1000, seed=2)
    method = PCMCIOmega(pp.DataFrame(data), ParCorr())
    res = method.run_pcmciomega(tau_max=2, omega_max=1)
    assert (res['omega'] == 1).all()
    pcmci = PCMCI(pp.DataFrame(data), ParCorr())
    superset = res['superset']
    mci = pcmci.run_mci(
        link_assumptions={j: {node: '-?>' for node in superset[j]}
                          for j in range(3)},
        tau_min=1, tau_max=2, parents=superset)
    np.testing.assert_array_equal(res['phase_p_matrix'][0], mci['p_matrix'])
    np.testing.assert_array_equal(res['graph'], mci['graph'])


def test_phases_follow_the_shared_time_axis():
    """Time step 0 of the shared time axis is phase 0. Dropping the first
    time step swaps the two phases of X1; with time_offsets the dataset
    keeps its phases."""
    data, _ = toys.semi_stationary_process(LINKS, T=3000, seed=1)
    res = PCMCIOmega(pp.DataFrame(data[1:]), ParCorr()).run_pcmciomega(
        tau_max=2, omega_max=3)
    assert res['omega'][1] == 2
    assert _parents(res, 1, 0) == [(1, -1)]
    assert _parents(res, 1, 1) == [(0, -1), (1, -1)]

    other, _ = toys.semi_stationary_process(LINKS, T=3000, seed=2)
    dataframe = pp.DataFrame({0: data, 1: other[1:]},
                             analysis_mode='multiple',
                             time_offsets={0: 0, 1: 1})
    res = PCMCIOmega(dataframe, ParCorr()).run_pcmciomega(tau_max=2,
                                                          omega_max=3)
    assert res['omega'][1] == 2
    assert _parents(res, 1, 0) == [(0, -1), (1, -1)]
    assert _parents(res, 1, 1) == [(1, -1)]


def test_reference_points_restored_after_error():
    data, _ = toys.semi_stationary_process(LINKS, T=200, seed=3)
    dataframe = pp.DataFrame(data)
    before = dataframe.reference_points.copy()
    method = PCMCIOmega(dataframe, ParCorr())

    def fail(*args, **kwargs):
        raise RuntimeError("test")
    method.run_mci = fail
    with pytest.raises(RuntimeError):
        method.run_pcmciomega(tau_max=2, omega_max=2)
    np.testing.assert_array_equal(dataframe.reference_points, before)


def test_bootstrap_and_sliding_windows():
    data, _ = toys.semi_stationary_process(LINKS, T=1200, seed=4)
    method = PCMCIOmega(pp.DataFrame(data), ParCorr())
    boot = method.run_bootstrap_of(
        method='run_pcmciomega',
        method_args={'tau_max': 2, 'omega_max': 3},
        boot_samples=3, boot_blocklength=1, seed=1)
    assert boot['boot_results']['omega'].shape == (3, 3)
    assert boot['summary_results']['most_frequent_links'].shape == (3, 3, 3)
    windows = method.run_sliding_window_of(
        method='run_pcmciomega',
        method_args={'tau_max': 2, 'omega_max': 2},
        window_step=600, window_length=600)
    assert len(windows['window_results']['omega']) == 2


@pytest.mark.parametrize("kwargs, match", [
    ({'tau_max': 0}, "tau_max"),
    ({'omega_max': 0}, "omega_max"),
    ({'link_assumptions': {0: {(1, 0): '-?>'}, 1: {}, 2: {}}},
     "contemporaneous"),
])
def test_invalid_arguments(kwargs, match):
    data, _ = toys.semi_stationary_process(LINKS, T=200, seed=5)
    method = PCMCIOmega(pp.DataFrame(data), ParCorr())
    with pytest.raises(ValueError, match=match):
        method.run_pcmciomega(**kwargs)


# Toy model

def test_semi_stationary_process_phases():
    """Without noise the phases of the returned time steps can be read off:
    X1_t = X0_{t-1} in phase 0 and 0 in phase 1."""
    links = {0: [[]], 1: [[((0, -1), 1., lin)], []]}
    noises = [lambda T: np.arange(T, dtype=float), lambda T: np.zeros(T)]
    data, nonvalid = toys.semi_stationary_process(links, T=10, noises=noises)
    assert not nonvalid
    for t in range(1, 10):
        expected = data[t - 1, 0] if t % 2 == 0 else 0.
        assert data[t, 1] == expected


def test_semi_stationary_process_reproducible():
    a, _ = toys.semi_stationary_process(LINKS, T=100, seed=7)
    b, _ = toys.semi_stationary_process(LINKS, T=100, seed=7)
    np.testing.assert_array_equal(a, b)


def test_check_semi_stationarity():
    assert toys.check_semi_stationarity(LINKS)
    # One phase alone would be unstable (1.5), the other is stable (0.5):
    # the product over the period (0.75) decides.
    links = {0: [[((0, -1), 1.5, lin)], [((0, -1), 0.5, lin)]]}
    assert toys.check_semi_stationarity(links)          # 0.75 < 1
    links = {0: [[((0, -1), 1.5, lin)], [((0, -1), 0.9, lin)]]}
    assert not toys.check_semi_stationarity(links)      # 1.35 > 1
    # agrees with check_stationarity for a single phase
    links = {0: [[((0, -1), 0.5, lin), ((1, -2), 0.3, lin)]],
             1: [[((1, -1), 0.6, lin)]]}
    stationary_links = {0: [((0, -1), 0.5, lin), ((1, -2), 0.3, lin)],
                        1: [((1, -1), 0.6, lin)]}
    assert toys.check_semi_stationarity(links) == \
        toys.check_stationarity(stationary_links)


@pytest.mark.parametrize("links, match", [
    ({0: [[((0, 0), 0.5, lin)]]}, "lagged"),
    ({0: []}, "non-empty"),
    ({0: [[((1, -1), 0.5, lin)]]}, "not a variable"),
    ({0: [[((0, -1), 0.5, 'lin')]]}, "callable"),
])
def test_semi_stationary_links_checked(links, match):
    with pytest.raises(ValueError, match=match):
        toys.semi_stationary_process(links, T=10)


def _phase_by_mask(data, phase_mask, missing_flag=None, remove=False):
    """Reference: the MCI p-values of one phase via a mask on Y."""
    mask = np.zeros(data.shape, dtype='bool')
    mask[~phase_mask] = True
    frame = pp.DataFrame(data, mask=mask, missing_flag=missing_flag,
                         remove_missing_upto_maxlag=remove)
    return frame


def test_missing_values_in_phases():
    """Missing values (also with remove_missing_upto_maxlag) are left out in
    the phases exactly as in a run on all time steps."""
    data, _ = toys.semi_stationary_process(LINKS, T=3000, seed=3)
    data = data.copy()
    data[np.random.default_rng(0).random(data.shape) < 0.02] = 999.
    for remove in (False, True):
        frame = pp.DataFrame(data, missing_flag=999., remove_missing_upto_maxlag=remove)
        res = PCMCIOmega(frame, ParCorr()).run_pcmciomega(tau_max=2, omega_max=3)
        np.testing.assert_array_equal(res['omega'], [1, 2, 3])
        # the phase tests use the samples of the full run that lie in the phase
        superset = res['superset']
        pcmci = PCMCI(pp.DataFrame(data, missing_flag=999., remove_missing_upto_maxlag=remove), ParCorr())
        full_points = np.arange(3000)
        pcmci.dataframe.reference_points = full_points[full_points % 2 == 1]
        pcmci.dataframe._missing_reference_points = full_points
        ref = pcmci.run_mci(tau_min=1, tau_max=2, parents=superset,
                            link_assumptions={j: {n: '-?>' for n in superset[j]} for j in range(3)})
        np.testing.assert_allclose(res['phase_p_matrix'][1, :, 1, :], ref['p_matrix'][:, 1, :])
        # without the full reference points, a missing value at an even time
        # step would not remove the odd time steps after it
        if remove:
            pcmci.dataframe._missing_reference_points = None
            other = pcmci.run_mci(tau_min=1, tau_max=2, parents=superset,
                                  link_assumptions={j: {n: '-?>' for n in superset[j]} for j in range(3)})
            assert not np.allclose(other['p_matrix'][:, 1, :], ref['p_matrix'][:, 1, :])


def test_masks_and_multiple_datasets():
    data, _ = toys.semi_stationary_process(LINKS, T=3000, seed=5)
    mask = np.zeros(data.shape, dtype='bool')
    mask[200:260] = True
    res = PCMCIOmega(pp.DataFrame(data, mask=mask), ParCorr(mask_type='y')).run_pcmciomega(
        tau_max=2, omega_max=3)
    np.testing.assert_array_equal(res['omega'], [1, 2, 3])
    # two datasets on one time axis: the second one starts at an odd time step
    data2, _ = toys.semi_stationary_process(LINKS, T=3000, seed=7)
    frame = pp.DataFrame({0: data, 1: data2[1:]}, analysis_mode='multiple',
                         time_offsets={0: 0, 1: 1})
    res = PCMCIOmega(frame, ParCorr()).run_pcmciomega(tau_max=2, omega_max=3,
                                                      fdr_method='fdr_bh')
    np.testing.assert_array_equal(res['omega'], [1, 2, 3])


def test_too_few_time_steps_per_phase():
    data, _ = toys.semi_stationary_process(LINKS, T=60, seed=0)
    with pytest.raises(ValueError, match="too few time steps"):
        PCMCIOmega(pp.DataFrame(data), ParCorr()).run_pcmciomega(tau_max=3, omega_max=12)


def test_link_assumptions_and_results_attribute():
    data, _ = toys.semi_stationary_process(LINKS, T=3000, seed=6)
    method = PCMCIOmega(pp.DataFrame(data), ParCorr())
    # absent contemporaneous links are accepted (they hold anyway)
    assumptions = {j: {(i, 0): '' for i in range(3) if i != j} for j in range(3)}
    for j in range(3):
        assumptions[j].update({(i, -tau): '-?>' for i in range(3) for tau in (1, 2)})
    res = method.run_pcmciomega(tau_max=2, omega_max=3, link_assumptions=assumptions)
    np.testing.assert_array_equal(res['omega'], [1, 2, 3])
    assert method.results is res
    with pytest.raises(ValueError, match="contemporaneous"):
        assumptions[1][(0, 0)] = '-?>'
        method.run_pcmciomega(tau_max=2, omega_max=3, link_assumptions=assumptions)
