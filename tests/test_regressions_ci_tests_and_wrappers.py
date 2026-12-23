"""Regression tests for model selection scores, constant variables, OracleCI,
the bootstrap and sliding window wrappers, construct_array, the PC
algorithm, DAGs from CPDAGs, stationary graph arrays and CMIknn."""
import numpy as np
import pytest

import tigramite.data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.pcmciplus import PCMCIplus
from tigramite.pcalg import PCalg
from tigramite.graphs import Graphs
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.robust_parcorr import RobustParCorr
from tigramite.independence_tests.parcorr_mult import ParCorrMult
from tigramite.independence_tests.parcorr_wls import ParCorrWLS
from tigramite.independence_tests.cmiknn import CMIknn
from tigramite.independence_tests.oracle_conditional_independence import OracleCI
from tigramite.toymodels import structural_causal_processes as toys


def lin(x):
    return x


# --- Model selection score with different sample sizes -----------------------

@pytest.mark.parametrize("test_class", [ParCorr, RobustParCorr, ParCorrMult])
@pytest.mark.parametrize("criterion", ['bic', 'aic', 'corrected_aic'])
def test_score_not_biased_by_missing_values(test_class, criterion):
    """An irrelevant parent with missing values reduces the sample size. The
    score T log(RSS) then dropped by about log(T) per lost sample, so that
    the irrelevant parent was preferred over no parent. (ParCorrWLS is not
    included: its weighted RSS per sample is not below one.)"""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((1000, 3))
    data[rng.choice(1000, 100, replace=False), 2] = 999.
    test = test_class()
    test.set_dataframe(pp.DataFrame(data, missing_flag=999.))
    score = lambda parents: test.get_model_selection_criterion(
        0, parents, tau_max=1, criterion=criterion)
    assert score([(2, -1)]) > score([])
    assert score([(1, -1)]) > score([])
    # the penalty of one parameter, up to the difference of two almost
    # white-noise fits
    assert abs(score([(2, -1)]) - score([(1, -1)])) < 10.


def test_score_unchanged_ranking_for_equal_sample_size():
    """With the same samples for all parent sets, T log(RSS/T) and T log(RSS)
    differ by a constant, so the selected parent set is the same."""
    links = {0: [((0, -1), 0.5, lin)],
             1: [((1, -1), 0.5, lin), ((0, -1), 0.6, lin)],
             2: [((2, -1), 0.5, lin)]}
    data, _ = toys.structural_causal_process(links, T=500, seed=3)
    test = ParCorr()
    test.set_dataframe(pp.DataFrame(data))
    scores = {tuple(par): test.get_model_selection_criterion(1, par, tau_max=1)
              for par in ([], [(1, -1)], [(1, -1), (0, -1)],
                          [(1, -1), (0, -1), (2, -1)])}
    assert min(scores, key=scores.get) == ((1, -1), (0, -1))


# --- Constant variables -----------------------------------------------------

@pytest.mark.parametrize("value", [0., 0.3])
def test_fixed_thres_with_constant_variable(value):
    """run_test returned pval=None for a constant X or Y with
    significance='fixed_thres', and PCMCI+ failed on the comparison."""
    data = np.random.default_rng(1).standard_normal((200, 3))
    data[:, 0] = value
    dataframe = pp.DataFrame(data)
    test = ParCorr(significance='fixed_thres')
    test.set_dataframe(dataframe)
    assert test.run_test([(0, -1)], [(1, 0)], [], tau_max=1,
                         alpha_or_thres=0.1) == (0., 1., False)
    results = PCMCIplus(dataframe, ParCorr(significance='fixed_thres')
                        ).run_pcmciplus(tau_max=1, pc_alpha=0.1)
    assert np.all(results['graph'][0] == '') and np.all(results['graph'][:, 0] == '')
    results = PCMCI(dataframe, ParCorr(significance='fixed_thres')
                    ).run_pcmci(tau_max=1, pc_alpha=0.1, alpha_level=0.1)
    assert not np.any(np.isnan(results['p_matrix']))


def test_parcorr_wls_constant_variable_and_data_type():
    data = np.random.default_rng(3).standard_normal((200, 3))
    results = PCMCI(pp.DataFrame(data, data_type=np.zeros(data.shape, dtype=int)),
                    ParCorrWLS()).run_pcmci(tau_max=1, pc_alpha=0.2)
    assert results['graph'].shape == (3, 3, 2)
    data[:, 0] = 0.
    results = PCMCI(pp.DataFrame(data), ParCorrWLS()).run_pcmci(
        tau_max=1, pc_alpha=0.2)
    assert np.all(results['graph'][0] == '') and np.all(results['graph'][:, 0] == '')
    assert np.all(results['p_matrix'][0] == 1.)


# --- OracleCI ---------------------------------------------------------------

LINKS = {0: [((0, -1), 0.5, lin)],
         1: [((1, -1), 0.5, lin), ((0, -1), 0.5, lin)]}


def test_oracle_ci_in_pcmci():
    """run_pcmci read cond_ind_test.significance, which OracleCI lacked."""
    dataframe = pp.DataFrame(np.zeros((50, 2)))
    results = PCMCI(dataframe, OracleCI(links=LINKS, tau_max=2)).run_pcmci(tau_max=2)
    expected = toys.links_to_graph(LINKS, tau_max=2)
    np.testing.assert_array_equal(results['graph'], expected)


@pytest.mark.parametrize("observed_vars", [(0, 1), np.array([0, 1]), [0, 1]])
def test_oracle_ci_observed_vars_types(observed_vars):
    assert list(OracleCI(links=LINKS, observed_vars=observed_vars).observed_vars) == [0, 1]
    with pytest.raises(ValueError, match="ordered"):
        OracleCI(links=LINKS, observed_vars=[1, 0])


# --- Bootstrap and sliding windows -------------------------------------------

def test_wrappers_restore_dataframe_after_error():
    data = np.random.default_rng(2).standard_normal((200, 3))
    dataframe = pp.DataFrame(data)
    pcmci = PCMCI(dataframe, ParCorr())
    reference_points = dataframe.reference_points.copy()
    # tau_max is too large for the windows, so the method raises
    with pytest.raises(ValueError):
        pcmci.run_sliding_window_of('run_pcmci', dict(tau_max=60),
                                    window_step=50, window_length=50)
    np.testing.assert_array_equal(dataframe.reference_points, reference_points)
    with pytest.raises(Exception):
        pcmci.run_bootstrap_of('run_pcmci', dict(tau_max=1, pc_alpha='wrong'),
                               boot_samples=2)
    assert dataframe.bootstrap is None
    # further analyses work
    assert pcmci.run_pcmci(tau_max=1)['graph'].shape == (3, 3, 2)


@pytest.mark.parametrize("wrapper, kwargs", [
    ("run_bootstrap_of", dict(boot_samples=2)),
    ("run_sliding_window_of", dict(window_step=50, window_length=100))])
def test_wrappers_reject_pc1_phase(wrapper, kwargs):
    """run_pc1_phase returns parents, which the wrappers cannot summarize;
    it was listed as valid and failed with a KeyError after all runs."""
    pcmci = PCMCI(pp.DataFrame(np.random.default_rng(2).standard_normal((200, 3))),
                  ParCorr())
    with pytest.raises(ValueError, match="method must be one of"):
        getattr(pcmci, wrapper)('run_pc1_phase', dict(tau_max=1), **kwargs)


# --- construct_array --------------------------------------------------------

def test_construct_array_verbosity_with_data_type(capsys):
    data = np.random.default_rng(3).standard_normal((100, 3))
    data_type = np.zeros(data.shape, dtype=int)
    data_type[:, 0] = 1
    dataframe = pp.DataFrame(data, data_type=data_type)
    dataframe.construct_array([(0, -1)], [(1, 0)], [(2, -1)], tau_max=1,
                              verbosity=3)
    assert "33.3 % discrete values" in capsys.readouterr().out


@pytest.mark.parametrize("with_mask", [False, True])
def test_construct_array_fortran_order(with_mask):
    """Data that is not C-contiguous gives the same arrays."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((300, 4))
    mask = rng.random((300, 4)) < 0.1 if with_mask else None
    kwargs = dict(X=[(0, -1)], Y=[(1, 0)], Z=[(2, -2), (3, 0)], tau_max=2,
                  mask_type='y' if with_mask else None)
    reference = pp.DataFrame(np.ascontiguousarray(data), mask=mask
                             ).construct_array(**kwargs)
    for values in (np.asfortranarray(data), np.hstack([data, data])[:, ::2][:, :4]):
        fortran_mask = None if mask is None else np.asfortranarray(mask)
        dataframe = pp.DataFrame(values, mask=fortran_mask)
        result = dataframe.construct_array(**kwargs)
        if values.shape == data.shape and np.array_equal(values, data):
            np.testing.assert_array_equal(result[0], reference[0])
        np.testing.assert_array_equal(result[1], reference[1])
    # dictionary data is stored as given
    dataframe = pp.DataFrame({0: np.asfortranarray(data)}, analysis_mode='single',
                             mask=None if mask is None else {0: np.asfortranarray(mask)})
    np.testing.assert_array_equal(dataframe.construct_array(**kwargs)[0],
                                  reference[0])


# --- PC algorithm ------------------------------------------------------------

class _CountingParCorr(ParCorr):
    calls = []

    def run_test(self, X, Y, Z=None, **kwargs):
        type(self).calls.append((tuple(X), tuple(Y), tuple(sorted(Z or []))))
        return super().run_test(X, Y, Z, **kwargs)


@pytest.mark.parametrize("max_combinations", [1, 2])
def test_pcalg_max_combinations(max_combinations):
    """The skeleton phase tested max_combinations + 1 conditioning sets per
    pair and cardinality."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((300, 5))
    data += data[:, :1]     # all pairs dependent
    _CountingParCorr.calls = []
    PCalg(pp.DataFrame(data), _CountingParCorr()).run_pcalg(
        tau_max=0, pc_alpha=0.5, max_combinations=max_combinations,
        max_conds_dim=1, contemp_collider_rule='none')
    per_pair = {}
    for (X, Y, Z) in set(_CountingParCorr.calls):
        if len(Z) == 1:
            per_pair.setdefault((X, Y), set()).add(Z)
    assert len(per_pair) > 0
    assert max(len(sets) for sets in per_pair.values()) == max_combinations


# --- DAG member of a CPDAG with conflicting links -----------------------------

def test_dag_from_cpdag_with_conflicts_is_acyclic():
    graph = np.zeros((3, 3, 1), dtype='<U3')
    graph[0, 1, 0], graph[1, 0, 0] = '-->', '<--'
    graph[2, 0, 0], graph[0, 2, 0] = '-->', '<--'
    graph[1, 2, 0] = graph[2, 1, 0] = 'x-x'
    pcmci = PCMCI(pp.DataFrame(np.random.default_rng(0).standard_normal((20, 3))),
                  ParCorr())
    import itertools
    for order in itertools.permutations(range(3)):
        dag = pcmci._get_dag_from_cpdag(graph.copy(), variable_order=list(order))
        edges = {(i, j) for i in range(3) for j in range(3) if dag[i, j, 0] == '-->'}
        assert edges == {(0, 1), (2, 0), (2, 1)}
        for (i, j) in edges:
            assert dag[j, i, 0] == '<--'


# --- Stationary graph arrays -------------------------------------------------

def test_stationary_graph_array_is_validated():
    graph = np.zeros((2, 2, 2), dtype='<U3')
    graph[0, 1, 0] = graph[1, 0, 0] = '-->'
    with pytest.raises(ValueError, match="consistent contemporaneous"):
        Graphs(graph, graph_type='stationary_admg', tau_max=1)
    graph = np.zeros((2, 2, 2), dtype='<U3')
    graph[0, 1, 1] = '<--'
    with pytest.raises(ValueError, match="back in time"):
        Graphs(graph, graph_type='stationary_dag', tau_max=1)
    # the mirrored copy of a lagged link is accepted
    graph = np.zeros((2, 2, 2), dtype='<U3')
    graph[0, 1, 1] = '-->'
    reference = Graphs(graph, graph_type='stationary_dag', tau_max=1).graph
    graph[1, 0, 1] = '<--'
    np.testing.assert_array_equal(
        Graphs(graph, graph_type='stationary_dag', tau_max=1).graph, reference)


# --- CMIknn reproducibility --------------------------------------------------

def test_cmiknn_shuffle_independent_of_n_jobs():
    """Without conditions the tie-breaking noise of the surrogates came from
    the random state of the test, which advances differently in the serial
    and the parallel path; later tests then differed."""
    data = np.random.default_rng(0).standard_normal((150, 3))
    pvals = {}
    for n_jobs in (1, 2):
        test = CMIknn(sig_samples=40, seed=7, n_jobs=n_jobs)
        test.set_dataframe(pp.DataFrame(data))
        pvals[n_jobs] = []
        for Z in ([], [(2, 0)], []):
            test.cached_ci_results = {}
            pvals[n_jobs].append(test.run_test([(0, 0)], [(1, 0)], Z, tau_max=0)[1])
    assert pvals[1] == pvals[2]


def test_parcorrmult_wilks_lambda_matches_cca():
    """Wilks' lambda equals the product of 1 - squared canonical correlations,
    and the shuffle test counts small values of lambda as dependent."""
    import numpy as np
    from tigramite.independence_tests.parcorr_mult import ParCorrMult
    rng = np.random.default_rng(0)
    T = 500
    x = rng.standard_normal((T, 3))
    y = np.c_[x[:, 0] + rng.standard_normal(T),
              0.5 * x[:, 1] + rng.standard_normal(T)]

    def wilks_reference(a, b):
        qa, _ = np.linalg.qr(a - a.mean(0))
        qb, _ = np.linalg.qr(b - b.mean(0))
        s = np.linalg.svd(qa.T @ qb, compute_uv=False)
        return np.prod(1. - s**2)

    ci = ParCorrMult(correlation_type='PCCA_WilksLambda')
    val, pval = ci.run_test_raw(x, y)
    assert np.isclose(val, wilks_reference(x, y), rtol=1e-6)
    assert pval < 0.001
    ci = ParCorrMult(correlation_type='PCCA_WilksLambda',
                     significance='shuffle_test', sig_samples=100)
    assert ci.run_test_raw(x, y)[1] < 0.02
    assert ci.run_test_raw(x, rng.standard_normal((T, 2)))[1] > 0.02


def test_pairwise_mult_ci_fixed_thres_pre_step():
    """With fixed_thres, the pre-step marks pairs with a small statistic as
    independent, and a call does not change the object's settings."""
    import numpy as np
    from tigramite.independence_tests.pairwise_CI import PairwiseMultCI
    from tigramite.independence_tests.parcorr import ParCorr
    rng = np.random.default_rng(1)
    T = 400
    x = rng.standard_normal((T, 2))
    y = np.c_[x[:, 0] + 0.5 * rng.standard_normal(T), rng.standard_normal(T)]
    ci = PairwiseMultCI(learn_augmented_cond_sets=True,
                        cond_ind_test=ParCorr(significance='fixed_thres'),
                        fixed_thres_pre=0.1)
    val, pval, dependent = ci.run_test_raw(x, y, alpha_or_thres=0.2)
    assert dependent
    assert ci.pre_step_sample_fraction == 0.2
    ci.run_test_raw(x[:30], y[:30], alpha_or_thres=0.2)
    assert ci.pre_step_sample_fraction == 0.2


def test_cmiknn_mixed_msinf_integer_knn():
    """MSinf with knn_type='global' and an integer knn ran out of bounds."""
    import numpy as np
    from tigramite.independence_tests.cmiknn_mixed import CMIknnMixed
    rng = np.random.default_rng(0)
    T = 200
    z = rng.integers(0, 8, (T, 1)).astype(float)
    x = z + rng.standard_normal((T, 1))
    y = rng.standard_normal((T, 1))
    ci = CMIknnMixed(knn=30, sig_samples=20)
    val, pval = ci.run_test_raw(x, y, z, x_type=np.zeros((T, 1)),
                                y_type=np.zeros((T, 1)),
                                z_type=np.ones((T, 1)))
    assert np.isfinite(val) and 0. < pval <= 1.
    with pytest.raises(ValueError):
        CMIknnMixed(knn_type='unknown')
