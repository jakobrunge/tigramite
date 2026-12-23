"""Regression tests for models, causal effects and mediation."""
import numpy as np
import pytest

pytest.importorskip("sklearn")
from sklearn.linear_model import LinearRegression   # noqa: E402

import tigramite.data_processing as pp   # noqa: E402
from tigramite.models import Models, LinearMediation   # noqa: E402
from tigramite.causal_effects import CausalEffects   # noqa: E402
from tigramite.toymodels import structural_causal_processes as toys   # noqa: E402


def lin(x):
    return x


def _mediation(links, T=20000, tau_max=3, seed=1):
    data, _ = toys.structural_causal_process(links, T=T, seed=seed)
    med = LinearMediation(dataframe=pp.DataFrame(data), data_transform=None)
    med.fit_model(all_parents=toys.dag_to_links(
        toys.links_to_graph(links, tau_max=tau_max)), tau_max=tau_max)
    return med


def test_joint_ce_matrix_lag_order():
    """Entry (taui, tauj) is the effect of i at t-taui on j at t-tauj, i.e.
    the joint causal effect at lag taui - tauj. The matrix was filled in
    reversed lag order."""
    links = {0: [((0, -1), 0.5, lin)],
             1: [((1, -1), 0.4, lin), ((0, -2), 0.6, lin)]}
    med = _mediation(links)
    joint_ce = med.get_joint_ce(0, 1)
    np.testing.assert_allclose(joint_ce, [0., 0., 0.6, 0.24], atol=0.03)
    matrix = med.get_joint_ce_matrix(0, 1)
    for taui in range(4):
        for tauj in range(4):
            expected = joint_ce[taui - tauj] if taui >= tauj else 0.
            assert matrix[taui, tauj] == pytest.approx(expected)


def test_mediated_effects_accept_lists_and_numpy_integers():
    links = {0: [((0, -1), 0.5, lin)],
             1: [((1, -1), 0.4, lin), ((0, -1), 0.6, lin)],
             2: [((2, -1), 0.3, lin), ((1, -1), 0.5, lin)]}
    med = _mediation(links)
    reference = med.get_joint_mce(0, 2, k=1)
    np.testing.assert_allclose(med.get_joint_mce(0, 2, k=[1]), reference)
    np.testing.assert_allclose(med.get_joint_mce(0, 2, k=np.int64(1)), reference)
    assert med.get_mce(0, 2, 2, k=np.int64(1)) == pytest.approx(
        med.get_mce(0, 2, 2, k=1))
    assert med.get_mce(0, 2, 2, k=1) == pytest.approx(0.3, abs=0.03)


def test_residuals_independent_of_parents_key_order():
    """The predictions come in the order of selected_variables; they were
    assigned in the order of the keys of all_parents."""
    links = {0: [((0, -1), 0.5, lin)],
             1: [((1, -1), 0.4, lin), ((0, -1), 0.6, lin)],
             2: [((2, -1), 0.3, lin), ((1, -1), 0.5, lin)]}
    data, _ = toys.structural_causal_process(links, T=5000, seed=2)
    parents = {j: [link[0] for link in links[j]] for j in links}
    covs = []
    for keys in ([0, 1, 2], [2, 1, 0]):
        model = Models(dataframe=pp.DataFrame(data), model=LinearRegression())
        model.fit_full_model(all_parents={j: parents[j] for j in keys},
                             tau_max=1, return_data=True)
        cov, mean = model.get_residuals_cov_mean()
        covs.append(np.diag(cov))
    np.testing.assert_allclose(covs[0], covs[1])
    np.testing.assert_allclose(covs[0], 1., atol=0.1)


def test_general_fitted_model_without_adjustment_set():
    data = np.random.default_rng(0).standard_normal((300, 3))
    model = Models(dataframe=pp.DataFrame(data), model=LinearRegression())
    fitted = model.get_general_fitted_model(Y=[(2, 0)], X=[(1, -1)])
    assert fitted is not None


@pytest.mark.parametrize("estimator", ["mlp", "logistic"])
def test_single_target_fit_without_column_vector_warning(estimator):
    """A single target was passed to scikit-learn as a column vector, which
    gave a DataConversionWarning for, e.g., MLPRegressor and
    LogisticRegression. Predictions keep the shape (T, 1)."""
    import warnings
    from sklearn.exceptions import DataConversionWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPRegressor
    rng = np.random.default_rng(0)
    data = rng.standard_normal((300, 3))
    data_type = np.zeros(data.shape, dtype='int')
    if estimator == 'logistic':
        data[:, 2] = (data[:, 2] > 0).astype(float)
        data_type[:, 2] = 1
        model = LogisticRegression()
    else:
        model = MLPRegressor(max_iter=50, random_state=0)
    model = Models(dataframe=pp.DataFrame(data, data_type=data_type),
                   model=model, conditional_model=LinearRegression())
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataConversionWarning)
        warnings.simplefilter("ignore", UserWarning)
        model.get_general_fitted_model(Y=[(2, 0)], X=[(1, 0)], Z=[(0, 0)],
                                       conditions=[(0, -1)], tau_max=1)
        pred = model.get_general_prediction(
            intervention_data=np.array([[0.], [1.]]),
            conditions_data=np.array([[0.], [0.]]),
            return_further_pred_results=True)
    assert pred[0].shape == (2,)
    assert pred[1][0].shape[1] == 1


def test_predict_full_model_before_fit():
    data = np.random.default_rng(0).standard_normal((100, 2))
    model = Models(dataframe=pp.DataFrame(data), model=LinearRegression())
    with pytest.raises(ValueError, match="not yet fitted"):
        model.predict_full_model()


def test_check_optimality_without_valid_set():
    """Without a valid adjustment set, check_optimality raised a TypeError
    instead of returning False."""
    graph = np.array([['', '+->'], ['<-+', '']], dtype='<U3')
    effects = CausalEffects(graph, graph_type='admg', X=[(0, 0)], Y=[(1, 0)])
    assert effects.get_optimal_set() is False
    assert effects.check_optimality() is False


def test_nie_categorical_column_order():
    """For categorical X, M and Y the two columns of the NIE were returned
    as (before, after) instead of (after, before)."""
    import tigramite.toymodels.non_additive as toy_setup
    import tigramite.causal_mediation as mediation
    A = toy_setup.CategoricalVariable(name="Treatment", categories=2)
    M = toy_setup.CategoricalVariable(name="Mediator", categories=3)
    Y = toy_setup.CategoricalVariable(name="Target", categories=2)
    env = toy_setup.Environment(exogenous_noise={
        A: lambda rng, N: rng.binomial(1, 0.5, N),
        M: lambda rng, N: rng.random(N),
        Y: lambda rng, N: rng.standard_normal(N)}, N=20000, seed=23)
    model = toy_setup.Model(sem={
        A: lambda value: value[A.Noise()],
        M: lambda value: (1 * (value[M.Noise()] > 0.5 - 0.3 * value[A])
                          + 1 * (value[M.Noise()] > 0.85 - 0.3 * value[A])),
        Y: lambda value: (0.3 * value[A] + 1.0 * value[M]
                          + value[Y.Noise()]) > 1.0})
    world = toy_setup.World(env, model)
    estimator = mediation.NaturalEffects_StandardMediationSetup(
        mediation.FitSetup(), A, Y, M, world.Observables())
    truth = toy_setup.GroundTruth_NIE(0, 1, A, Y, M, env, model)
    # the two columns differ clearly, so the order is identified
    assert abs(truth[0, 0] - truth[0, 1]) > 0.1
    np.testing.assert_allclose(estimator.NIE(0, 1), truth, atol=0.04)


def test_mediation_without_adjustment_set_explains(capsys):
    """Without any valid adjustment set, a TypeError was raised before the
    explanatory exception."""
    from tigramite.causal_mediation import CausalMediation
    graph = np.array([['', '-->', '+->'], ['<--', '', '-->'], ['<-+', '<--', '']],
                     dtype='<U3')
    data = np.random.default_rng(0).standard_normal((300, 3))
    mediation = CausalMediation(graph, 'admg', X=[(0, 0)], Y=[(2, 0)])
    with pytest.raises(Exception, match="not identifiable"):
        mediation.fit_natural_direct_effect(pp.DataFrame(data))


def test_choose_ci_test_single_target():
    """With one target the binomial p-value of one rejection equals the
    level, and the strict comparison never rejected: the suggestion was
    always ParCorr."""
    from tigramite.autoconfig import choose_ci_test, _binom_reject
    assert _binom_reject([0.001], 0.05, 0.05)[0]
    assert not _binom_reject([0.2], 0.05, 0.05)[0]
    # at the level alpha_stage / 2 of Stage 2, one target is screened at it
    assert _binom_reject([0.01], 0.05, 0.025)[0]
    assert not _binom_reject([0.04], 0.05, 0.025)[0]
    # several targets: as before
    assert _binom_reject([0.001, 0.001], 0.05, 0.05) == (True, pytest.approx(0.0025), 2)
    assert not _binom_reject([0.001, 0.5], 0.05, 0.05)[0]

    rng = np.random.default_rng(0)
    T = 400
    x = rng.standard_normal(T)
    quadratic = np.zeros(T)
    quadratic[1:] = x[:-1] ** 2 + 0.3 * rng.standard_normal(T - 1)
    linear = np.zeros(T)
    linear[1:] = 0.8 * x[:-1] + rng.standard_normal(T - 1)
    parents = {0: [], 1: [(0, -1)]}
    _, diag = choose_ci_test(pp.DataFrame(np.column_stack([x, quadratic])),
                             parents, tau_max=1, sig_samples=100)
    assert diag['stage1_reject'] and diag['ci_test'] != 'ParCorr'
    _, diag = choose_ci_test(pp.DataFrame(np.column_stack([x, linear])),
                             parents, tau_max=1, sig_samples=100)
    assert diag['ci_test'] == 'ParCorr'


def test_tsboss_rejects_vector_variables():
    from tigramite.further_methods import TSBOSS
    data = np.random.default_rng(0).standard_normal((100, 4))
    dataframe = pp.DataFrame(data, vector_vars={0: [(0, 0), (1, 0)],
                                                1: [(2, 0)], 2: [(3, 0)]})
    with pytest.raises(ValueError, match="scalar data"):
        TSBOSS(dataframe)


def _prediction(T=500):
    from tigramite.models import Prediction
    from tigramite.independence_tests.parcorr import ParCorr
    links = {0: [((0, -1), 0.6, lin)],
             1: [((1, -1), 0.5, lin), ((0, -1), 0.5, lin)],
             2: [((2, -1), 0.4, lin), ((1, -2), 0.5, lin), ((0, -3), 0.4, lin)]}
    data, _ = toys.structural_causal_process(links, T=T, seed=3)
    return Prediction(dataframe=pp.DataFrame(data), cond_ind_test=ParCorr(),
                      prediction_model=LinearRegression(),
                      train_indices=range(int(0.8*T)),
                      test_indices=range(int(0.8*T), T), verbosity=0)


def test_get_predictors_selected_targets_and_links():
    """get_predictors estimated the predictors of all variables, whatever
    selected_targets was, and raised a KeyError with selected_links."""
    all_preds = _prediction().get_predictors(tau_max=4, pc_alpha=0.05)
    preds = _prediction().get_predictors(selected_targets=[2], tau_max=4,
                                         pc_alpha=0.05)
    assert preds[0] == [] and preds[1] == []
    assert preds[2] == all_preds[2]
    assert set(preds[2]) == {(2, -1), (1, -2), (0, -3)}

    preds = _prediction().get_predictors(
        selected_links={2: [(1, -2), (0, -3), (1, -1)]}, tau_max=4,
        pc_alpha=0.05)
    assert preds[0] == [] and preds[1] == []
    assert set(preds[2]) <= {(1, -2), (0, -3), (1, -1)}
    assert {(1, -2), (0, -3)} <= set(preds[2])

    # Links below steps_ahead are not tested
    preds = _prediction().get_predictors(selected_targets=[2], steps_ahead=2,
                                         tau_max=4, pc_alpha=0.05)
    assert all(lag <= -2 for _, lag in preds[2])


def test_residuals_cov_mean_rejects_new_data():
    """With new_data, the predictions on the new data were subtracted from
    the fitted data."""
    data = np.random.default_rng(0).standard_normal((300, 2))
    model = Models(dataframe=pp.DataFrame(data), model=LinearRegression())
    model.fit_full_model(all_parents={0: [(0, -1)], 1: [(0, -1)]},
                         tau_max=1, return_data=True)
    model.get_residuals_cov_mean()
    with pytest.raises(ValueError, match="new_data"):
        model.get_residuals_cov_mean(new_data=pp.DataFrame(data[::-1].copy()))
