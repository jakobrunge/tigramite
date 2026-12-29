"""Regression tests for the discovery methods and the conditional
independence tests."""
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.pcmciplus import PCMCIplus
from tigramite.pcalg import PCalg
from tigramite.lpcmci import LPCMCI
from tigramite.further_methods import SVARFCI, TSBOSS
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.parcorr_mult import ParCorrMult
from tigramite.independence_tests.cmiknn import CMIknn


def test_val_matrix_of_removed_contemporaneous_link():
    """A removed lag-0 link got the p-value of the test that removed it, but
    in one of its two entries kept the test statistic of an earlier test."""
    rng = np.random.default_rng(0)
    n_checked = 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        T = 500
        x3 = rng.standard_normal(T)
        x2 = rng.standard_normal(T)
        x1 = 0.7 * x3 + 0.7 * x2 + rng.standard_normal(T)
        x0 = 0.7 * x1 + 0.7 * x2 + rng.standard_normal(T)
        dataframe = pp.DataFrame(np.column_stack([x0, x1, x2, x3]))
        results = PCalg(dataframe, ParCorr()).run_pcalg(tau_max=0, pc_alpha=0.01)
        test = ParCorr()
        test.set_dataframe(dataframe)
        sepsets = results['sepsets']
        for i in range(4):
            for j in range(i + 1, 4):
                if results['graph'][i, j, 0] != '':
                    continue
                val, pval = test.run_test([(i, 0)], [(j, 0)],
                                          list(sepsets[((i, 0), j)]), tau_max=0)
                for (a, b) in ((i, j), (j, i)):
                    assert results['p_matrix'][a, b, 0] == pytest.approx(pval)
                    assert results['val_matrix'][a, b, 0] == pytest.approx(val)
                n_checked += 1
    assert n_checked > 20


def test_sliding_window_includes_last_window():
    data = np.random.default_rng(0).standard_normal((300, 2))
    pcmci = PCMCI(pp.DataFrame(data), ParCorr())
    results = pcmci.run_sliding_window_of('run_pcmci', dict(tau_max=1),
                                          window_step=100, window_length=100)
    assert results['window_results']['graph'].shape[0] == 3
    results = pcmci.run_sliding_window_of('run_pcmci', dict(tau_max=1),
                                          window_step=1, window_length=300)
    assert results['window_results']['graph'].shape[0] == 1
    np.testing.assert_array_equal(results['window_results']['val_matrix'][0],
                                  pcmci.run_pcmci(tau_max=1)['val_matrix'])
    with pytest.raises(ValueError, match="Empty list of windows"):
        pcmci.run_sliding_window_of('run_pcmci', dict(tau_max=1),
                                    window_step=1, window_length=301)


@pytest.mark.parametrize("rule", ['Majority', 'pc', 'max'])
def test_unknown_collider_rule_raises(rule):
    """An unknown rule was accepted and no collider was oriented."""
    data = np.random.default_rng(0).standard_normal((200, 3))
    data[:, 2] += data[:, 0] + data[:, 1]
    dataframe = pp.DataFrame(data)
    with pytest.raises(ValueError, match="contemp_collider_rule"):
        PCMCIplus(dataframe, ParCorr()).run_pcmciplus(
            tau_max=0, contemp_collider_rule=rule)
    with pytest.raises(ValueError, match="contemp_collider_rule"):
        PCalg(dataframe, ParCorr()).run_pcalg(
            tau_max=0, contemp_collider_rule=rule)


@pytest.mark.parametrize("method_class", [PCMCI, LPCMCI, SVARFCI, TSBOSS])
def test_corrected_pvalues_for_all_classes(method_class):
    dataframe = pp.DataFrame(np.random.default_rng(0).standard_normal((100, 3)))
    if method_class is TSBOSS:
        method = method_class(dataframe)
    else:
        method = method_class(dataframe, ParCorr())
    p_matrix = np.random.default_rng(1).random((3, 3, 3))
    reference = PCMCI(dataframe, ParCorr()).get_corrected_pvalues(
        p_matrix.copy(), tau_max=2)
    np.testing.assert_allclose(
        method.get_corrected_pvalues(p_matrix.copy(), tau_max=2), reference)


def test_bootstrap_of_pcalg_non_timeseries_data():
    data = np.random.default_rng(0).standard_normal((200, 3))
    data[:, 2] += data[:, 0] + data[:, 1]
    results = PCalg(pp.DataFrame(data), ParCorr()).run_bootstrap_of(
        'run_pcalg_non_timeseries_data', dict(pc_alpha=0.05), boot_samples=4,
        seed=1)
    assert results['summary_results']['most_frequent_links'].shape == (3, 3, 1)


def _integer_data():
    rng = np.random.default_rng(0)
    data = rng.integers(0, 10, (300, 3))
    data[1:, 1] += data[:-1, 0]
    return data


@pytest.mark.parametrize("test_class", [ParCorr, ParCorrMult])
def test_integer_data(test_class):
    """Standardizing in place failed for data of integer type."""
    data = _integer_data()
    results = PCMCI(pp.DataFrame(data), test_class()).run_pcmci(tau_max=1)
    reference = PCMCI(pp.DataFrame(data.astype('float64')), test_class()
                      ).run_pcmci(tau_max=1)
    assert results['graph'][0, 1, 1] == '-->'
    np.testing.assert_allclose(results['val_matrix'], reference['val_matrix'])
    assert data.dtype.kind == 'i'


def test_integer_data_gpdc():
    pytest.importorskip("sklearn")
    from tigramite.independence_tests.gpdc import GPDC
    data = _integer_data()[:100]
    test = GPDC()
    test.set_dataframe(pp.DataFrame(data))
    val = test.get_measure([(0, -1)], [(1, 0)], [(1, -1)], tau_max=1)
    assert 0. <= val <= 1.


def test_analytic_significance_not_implemented_message():
    data = np.random.default_rng(0).standard_normal((100, 2))
    with pytest.raises(NotImplementedError, match="Analytic significance"):
        CMIknn(significance='analytic').run_test_raw(data[:, :1], data[:, 1:])


def test_pairwise_mult_ci_default_test_not_shared():
    """The default inner test was one object for all instances, so that a
    setting of one instance changed the others."""
    from tigramite.independence_tests.pairwise_CI import PairwiseMultCI
    first = PairwiseMultCI(significance='fixed_thres')
    second = PairwiseMultCI()
    assert first.cond_ind_test is not second.cond_ind_test
    assert second.cond_ind_test.significance == 'analytic'
    assert second.significance == 'analytic'


@pytest.mark.parametrize("kx, ky, expected_dof", [
    (None, None, 1), (2, None, 1), (4, None, 3), (None, 3, 2), (3, 3, 4),
    (4, 4, 9), (2, 5, 4)])
def test_regression_ci_degrees_of_freedom(kx, ky, expected_dof):
    """The likelihood ratio statistic has as many degrees of freedom as free
    parameters are added: (m - 1)(k - 1) for two categorical variables with
    m and k categories. The number of one-hot columns was used instead."""
    pytest.importorskip("sklearn")
    from tigramite.independence_tests.regressionCI import RegressionCI
    rng = np.random.default_rng(0)
    T = 400

    def draw(k):
        values = rng.standard_normal(T)
        if k is None:
            return values
        edges = np.quantile(values, np.linspace(0, 1, k + 1)[1:-1])
        return np.digitize(values, edges).astype(float)

    array = np.array([draw(kx), draw(ky)])
    data_type = np.array([np.full(T, kx is not None, dtype=int),
                          np.full(T, ky is not None, dtype=int)])
    test = RegressionCI()
    test.get_dependence_measure(array, np.array([0, 1]), data_type=data_type)
    # ('F', dof, residual dof, T) for a continuous dependent variable,
    # ('chi2', dof) for two categorical variables
    assert test._temp_test[1] == expected_dof
    assert test._temp_test[0] == ('chi2' if kx and ky else 'F')


@pytest.mark.parametrize("make, run", [
    ("PCMCI", lambda m, la: m.run_pcmci(tau_max=1, link_assumptions=la)),
    ("PCMCIplus", lambda m, la: m.run_pcmciplus(tau_max=1, link_assumptions=la)),
    ("PCalg", lambda m, la: m.run_pcalg(tau_max=1, link_assumptions=la)),
    ("TSBOSS", lambda m, la: m.run_tsboss(tau_max=1, link_assumptions=la)),
])
def test_lagged_link_assumptions_pointing_backwards_raise(make, run):
    """A lagged link can only point forward in time. '<?-' and '<--' for a
    lagged link were silently turned into '-?>' and '-->', i.e., into the
    opposite of what was specified; invalid strings such as 'x-x' were turned
    into '-->'. Both now raise; 'o?o' is still oriented by time order."""
    from tigramite import data_processing as pp
    from tigramite.further_methods.tsboss import TSBOSS
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcalg import PCalg
    from tigramite.pcmci import PCMCI
    from tigramite.pcmciplus import PCMCIplus
    cls = {"PCMCI": PCMCI, "PCMCIplus": PCMCIplus, "PCalg": PCalg,
           "TSBOSS": TSBOSS}[make]
    data = np.random.default_rng(0).standard_normal((200, 2))

    def model():
        if cls is TSBOSS:
            return cls(pp.DataFrame(data))
        return cls(pp.DataFrame(data), ParCorr())

    for link_type, match in (('<?-', 'backwards in time'),
                             ('<--', 'backwards in time'),
                             ('x-x', 'not a valid link type')):
        la = {0: {(1, -1): link_type}, 1: {}}
        with pytest.raises(ValueError, match=match):
            run(model(), la)
    la = {0: {(1, -1): 'o?o'}, 1: {}}
    assert model()._set_link_assumptions(la, 0, 1)[0] == {(1, -1): '-?>'}
    run(model(), la)
    # 'o?>' and 'o->' (build_link_assumptions returns 'o?>' for lagged
    # links) mean '-?>' and '-->', as in 5.2; at lag 0 they stay invalid
    for link_type, oriented in (('o?>', '-?>'), ('o->', '-->')):
        la = {0: {(1, -1): link_type}, 1: {}}
        assert model()._set_link_assumptions(la, 0, 1)[0] == {
            (1, -1): oriented}
        run(model(), la)
    with pytest.raises(ValueError, match='not a valid link type'):
        model()._set_link_assumptions({0: {(1, 0): 'o?>'}, 1: {}}, 0, 1)
    la = PCMCI.build_link_assumptions({0: {(1, -1): ''}}, 2, 1)
    assert la[1][(0, -1)] == 'o?>'
    run(model(), la)


def test_build_link_assumptions_mirrors_contemporaneous_entries():
    """A contemporaneous entry also sets the entry of the other direction.
    '' at lag 0 only removes the parent; both '' remove the adjacency."""
    la = PCMCI.build_link_assumptions({0: {(1, 0): '', (2, 0): '', (1, -1): ''},
                                       1: {(2, 0): '-?>'},
                                       2: {(0, 0): ''}}, 3, 1, 0)
    assert la[0][(1, 0)] == '<?-' and la[1][(0, 0)] == '-?>'
    assert (2, 0) not in la[0] and (0, 0) not in la[2]
    assert (1, -1) not in la[0]
    assert la[1][(2, 0)] == '-?>' and la[2][(1, 0)] == '<?-'
    rng = np.random.default_rng(0)
    data = rng.standard_normal((500, 3))
    data[:, 1] += data[:, 0]
    results = PCMCIplus(pp.DataFrame(data), ParCorr()).run_pcmciplus(
        tau_max=1, link_assumptions=la)
    # The link 0 --> 1 is kept and oriented away from 0
    assert results['graph'][0, 1, 0] == '-->'
    assert results['graph'][1, 0, 0] == '<--'


def test_rpcmci_rejects_missing_values_and_keeps_verbosity():
    """RPCMCI failed in every annealing with missing values (and returned
    None); its verbosity was reset to 0 by the PCMCI constructor."""
    pytest.importorskip('ortools')
    from tigramite.rpcmci import RPCMCI
    from tigramite.data_processing import DataFrame
    data = np.random.default_rng(0).standard_normal((100, 2))
    data[10, 1] = 999.
    with pytest.raises(ValueError, match='missing values'):
        RPCMCI(DataFrame(data, missing_flag=999.))
    model = RPCMCI(DataFrame(data[20:]), verbosity=1)
    assert model.verbosity == 1


def test_rpcmci_warns_on_every_failed_run():
    """A failed run (no annealing without error) returns None. With
    warnings.warn and parallel annealings, only the first failed run of a
    process was announced."""
    pytest.importorskip('ortools')
    import warnings
    from tigramite.rpcmci import RPCMCI
    from tigramite.data_processing import DataFrame
    data = np.random.default_rng(0).standard_normal((30, 3))
    # Pin the seed: with a random seed this configuration occasionally
    # finishes an annealing without error (more often since residuals
    # are compared in data units, #508), so it is not a reliably
    # failing run unless the annealing seed is fixed.
    model = RPCMCI(DataFrame(data), seed=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('default')
        for _ in range(2):
            results = model.run_rpcmci(
                num_regimes=5, max_transitions=2, switch_thres=0.05,
                num_iterations=2, max_anneal=2, tau_min=1, tau_max=1,
                pc_alpha=0.2, alpha_level=0.01, n_jobs=2)
            assert results is None
    messages = [w for w in caught if 'no annealing finished'
                in str(w.message)]
    # one per run, attributed to the calling code
    assert len(messages) == 2
    assert all(w.filename == __file__ for w in messages)


def test_rpcmci_residuals_compared_in_data_units():
    """Issue #508: RPCMCI compared the regimes' residuals in units of
    each regime's own standard deviations, so the regime in which a
    variable has the larger spread attracted time steps of the other
    regime. Here x is AR(1) with coefficient 0.8 in the first half and
    0.1 in the second (same innovation variance, so x's spread differs
    between regimes); the recovered regimes must match the true ones.
    Before the fix this recovered only ~53% of time steps correctly."""
    pytest.importorskip('ortools')
    from tigramite.rpcmci import RPCMCI
    from tigramite.data_processing import DataFrame
    rng = np.random.default_rng(0)
    T = 400
    x = np.zeros(T)
    eps = rng.standard_normal(T)
    coef = np.where(np.arange(T) < T // 2, 0.8, 0.1)
    for t in range(1, T):
        x[t] = coef[t] * x[t - 1] + eps[t]
    data = np.column_stack([x, rng.standard_normal(T)])
    model = RPCMCI(DataFrame(data), seed=0)
    results = model.run_rpcmci(
        num_regimes=2, max_transitions=4, num_iterations=10,
        max_anneal=3, tau_min=1, tau_max=1, n_jobs=1)
    assert results is not None
    truth = (np.arange(T) >= T // 2).astype(int)
    pred = results['regimes'].argmax(axis=0)
    accuracy = max((pred == truth).mean(), (pred != truth).mean())
    assert accuracy > 0.9


def test_pc1_phase_single_without_link_assumptions():
    """Issue #485: the default link_assumptions_j=None raised a TypeError."""
    rng = np.random.default_rng(3)
    data = rng.standard_normal((300, 3))
    data[1:, 1] += 0.6 * data[:-1, 0]
    pcmci = PCMCI(dataframe=pp.DataFrame(data), cond_ind_test=ParCorr())
    single = pcmci._run_pc1_phase_single(1, tau_min=1, tau_max=2,
                                         pc_alpha=0.05)
    all_parents = pcmci.run_pc1_phase(tau_min=1, tau_max=2, pc_alpha=0.05)
    assert single['parents'] == all_parents[1]
    assert (0, -1) in single['parents']

