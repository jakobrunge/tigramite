"""Tests for Gaussian CMI and adjustment information in OracleCI.

Validation tiers:
(1) Gaussian CMI: closed-form -1/2 ln(1-rho^2) (univariate) and the
    canonical-correlation sum (multivariate), additivity of CMI;
(2) adjustment information identity J = I(Z;Y|XS) - I(X;Z|S) (Runge,
    NeurIPS 2021), also given conditions S;
(3) integration with CausalEffects: J_Opt >= J_Adjust (paper's central
    relation) and the optimal set dropping X-only parents;
(4) simulation ground truth: J_Opt - J_Z' = 1/2 ln(Var_Z'/Var_Opt) for the
    least-squares coefficient (Lemma: variance vs adjustment information);
(5) edge cases / errors.
"""
import numpy as np
import pytest

from tigramite.independence_tests.oracle_conditional_independence import \
    OracleCI
from tigramite.causal_effects import CausalEffects
from tigramite.toymodels import structural_causal_processes as toys


def lin_f(x):
    return x


# ---------------------------------------------------------------------------
# Tier 1: Gaussian CMI
# ---------------------------------------------------------------------------

def test_cmi_univariate_closed_form():
    links = {0: [((0, -1), 0.6, lin_f)], 1: [((0, 0), 0.8, lin_f)]}
    o_pc = OracleCI(links=links, noise_variances=[1., 0.5],
                    measure_type='parcorr')
    o_mi = OracleCI(links=links, noise_variances=[1., 0.5],
                    measure_type='cmi')
    rho = o_pc.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[])[0]
    mi = o_mi.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[])[0]
    assert np.isclose(mi, -0.5 * np.log(1. - rho ** 2), atol=1e-12)
    # get_population_cmi agrees and is independent of measure_type
    assert np.isclose(o_pc.get_population_cmi([(0, 0)], [(1, 0)], []), mi,
                      atol=1e-12)


def test_cmi_pval_unchanged():
    """measure_type only changes val; pval stays the d-separation result."""
    links = {0: [], 1: [((0, 0), 0.8, lin_f)]}
    # tau_max=0 -> default window 0; set the window of the lag-1 query below.
    o_mi = OracleCI(links=links, noise_variances=[1., 1.], measure_type='cmi',
                    max_condition_lag=1)
    val, pval = o_mi.run_test(X=[(0, 0)], Y=[(1, 0)], Z=[])
    assert pval == 0. and val > 0.
    val, pval = o_mi.run_test(X=[(0, -1)], Y=[(1, 0)], Z=[])
    assert pval == 1. and np.isclose(val, 0., atol=1e-12)


def test_cmi_nonnegative_and_zero_on_dsep():
    # Common-cause fork: 0=C, 1=X<-C, 2=Y<-C
    links = {0: [],
             1: [((0, 0), 0.5, lin_f)],
             2: [((0, 0), 0.7, lin_f)]}
    o = OracleCI(links=links, noise_variances=[1., 1., 1.],
                 measure_type='cmi')
    # X _||_ Y given common cause C -> CMI = 0
    val = o.get_population_cmi([(1, 0)], [(2, 0)], [(0, 0)])
    assert np.isclose(val, 0., atol=1e-12)
    # marginally dependent -> CMI > 0
    val = o.get_population_cmi([(1, 0)], [(2, 0)], [])
    assert val > 0.


def test_cmi_multivariate_canonical_sum():
    """CMI = -1/2 sum_k ln(1-rho_k^2) over canonical partial correlations."""
    links = {0: [], 1: [], 2: [((0, 0), 0.8, lin_f), ((1, 0), -0.6, lin_f)],
             3: [((0, 0), 0.5, lin_f), ((1, 0), 0.9, lin_f)]}
    sig = np.array([1., 2., 0.7, 1.3])
    o = OracleCI(links=links, noise_variances=sig, measure_type='cmi')
    X, Y, Z = [(0, 0), (1, 0)], [(2, 0), (3, 0)], []
    corrs = np.abs(o._population_canonical_corrs(
        [(0, 0), (1, 0)], [(2, 0), (3, 0)], []))
    expected = -0.5 * np.sum(np.log1p(-np.clip(corrs ** 2, 0, 1 - 1e-15)))
    got = o.get_population_cmi(X, Y, Z)
    assert np.isclose(got, expected, atol=1e-12)


def test_cmi_chain_rule_additivity():
    """I(X;YW|Z) = I(X;Y|Z) + I(X;W|YZ)."""
    links = {0: [((0, -1), 0.5, lin_f)],
             1: [((0, 0), 0.7, lin_f)],
             2: [((1, 0), 0.6, lin_f), ((0, 0), 0.3, lin_f)]}
    o = OracleCI(links=links, noise_variances=[1., 1., 1.],
                 measure_type='cmi')
    X, Y, W, Z = [(0, 0)], [(1, 0)], [(2, 0)], [(0, -1)]
    joint = o.get_population_cmi(X, Y + W, Z)
    chain = (o.get_population_cmi(X, Y, Z)
             + o.get_population_cmi(X, W, Y + Z))
    assert np.isclose(joint, chain, atol=1e-10)


# ---------------------------------------------------------------------------
# Tier 2: adjustment information identities
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def confounded_model():
    # 0=Z (confounder), 1=X, 2=Y; X<-Z, Y<-Z,X
    links = {0: [],
             1: [((0, 0), 0.7, lin_f)],
             2: [((0, 0), 0.5, lin_f), ((1, 0), 0.9, lin_f)]}
    return links


def test_adjustment_info_identity(confounded_model):
    o = OracleCI(links=confounded_model, noise_variances=[1., 1., 1.],
                 measure_type='cmi')
    J = o.get_adjustment_information(X=[(1, 0)], Y=[(2, 0)], Z=[(0, 0)], S=[])
    izy = o.get_population_cmi([(0, 0)], [(2, 0)], [(1, 0)])   # I(Z;Y|X)
    ixz = o.get_population_cmi([(1, 0)], [(0, 0)], [])          # I(X;Z)
    assert np.isclose(J, izy - ixz, atol=1e-12)


def test_adjustment_info_empty_Z_is_negative_mutual_info(confounded_model):
    """With Z empty, J = I(emptyset;Y|XS) - I(X;emptyset|S) = 0."""
    o = OracleCI(links=confounded_model, noise_variances=[1., 1., 1.],
                 measure_type='cmi')
    J = o.get_adjustment_information(X=[(1, 0)], Y=[(2, 0)], Z=[], S=[])
    assert np.isclose(J, 0., atol=1e-12)


def test_adjustment_info_multivariate_X():
    """Two causes: J = I(Z;Y|X1 X2) - I(X1 X2;Z)."""
    links = {0: [],                                   # Z confounder
             1: [((0, 0), 0.6, lin_f)],               # X1
             2: [((0, 0), 0.4, lin_f)],               # X2
             3: [((0, 0), 0.5, lin_f), ((1, 0), 0.8, lin_f),
                 ((2, 0), 0.7, lin_f)]}               # Y
    o = OracleCI(links=links, noise_variances=np.ones(4), measure_type='cmi')
    X, Y, Z = [(1, 0), (2, 0)], [(3, 0)], [(0, 0)]
    J = o.get_adjustment_information(X=X, Y=Y, Z=Z, S=[])
    izy = o.get_population_cmi(Z, Y, X)
    ixz = o.get_population_cmi(X, Z, [])
    assert np.isclose(J, izy - ixz, atol=1e-12)


def test_only_published_options():
    """Only the adjustment information of Runge (NeurIPS 2021) is offered."""
    import inspect
    params = inspect.signature(OracleCI.get_adjustment_information).parameters
    assert list(params) == ['self', 'X', 'Y', 'Z', 'S']


def test_selection_set_S_conditioning():
    """S enters both CMIs; check J matches the explicit two-CMI computation."""
    links = {0: [],                                  # S-like driver
             1: [((0, 0), 0.5, lin_f)],              # Z adjustment
             2: [((0, 0), 0.4, lin_f), ((1, 0), 0.6, lin_f)],   # X
             3: [((1, 0), 0.7, lin_f), ((2, 0), 0.9, lin_f),
                 ((0, 0), 0.3, lin_f)]}              # Y
    o = OracleCI(links=links, noise_variances=np.ones(4), measure_type='cmi')
    X, Y, Z, S = [(2, 0)], [(3, 0)], [(1, 0)], [(0, 0)]
    J = o.get_adjustment_information(X=X, Y=Y, Z=Z, S=S)
    izy = o.get_population_cmi(Z, Y, list(X) + list(S))
    ixz = o.get_population_cmi(X, Z, S)
    assert np.isclose(J, izy - ixz, atol=1e-12)


# ---------------------------------------------------------------------------
# Tier 3: integration with CausalEffects (J_Opt >= J_Adjust)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def opt_vs_adjust_model():
    # 0=Z1 (parent of X only), 1=Z2 (parent of Y only), 2=Z3 (confounder),
    # 3=X, 4=Y
    links = {0: [], 1: [], 2: [],
             3: [((0, 0), 0.6, lin_f), ((2, 0), 0.7, lin_f)],
             4: [((1, 0), 0.8, lin_f), ((2, 0), 0.5, lin_f),
                 ((3, 0), 0.9, lin_f)]}
    return links


def test_optimal_set_beats_adjust_set(opt_vs_adjust_model):
    links = opt_vs_adjust_model
    o = OracleCI(links=links, noise_variances=np.ones(5), measure_type='cmi')
    graph = OracleCI(links=links).graph[:, :, 0]
    ce = CausalEffects(graph=graph, graph_type='dag',
                       X=[(3, 0)], Y=[(4, 0)], S=None)
    Oset = ce.get_optimal_set()
    Adj = ce._get_adjust_set()

    # Opt = parents of Y = {Z2, Z3}; Adjust additionally has X-only parent Z1
    assert (0, 0) not in set(Oset)        # Z1 excluded from optimal set
    assert (0, 0) in set(Adj)             # Z1 in Adjust set

    J_opt = o.get_adjustment_information(X=[(3, 0)], Y=[(4, 0)],
                                         Z=list(Oset), S=[])
    J_adj = o.get_adjustment_information(X=[(3, 0)], Y=[(4, 0)],
                                         Z=list(Adj), S=[])
    assert J_opt >= J_adj - 1e-9
    assert J_opt > J_adj            # strict here: Z1 only constrains X


def test_adding_x_only_parent_lowers_info(opt_vs_adjust_model):
    """Including a node that constrains only X reduces adjustment info."""
    links = opt_vs_adjust_model
    o = OracleCI(links=links, noise_variances=np.ones(5), measure_type='cmi')
    base = o.get_adjustment_information(X=[(3, 0)], Y=[(4, 0)],
                                        Z=[(1, 0), (2, 0)], S=[])
    plus_z1 = o.get_adjustment_information(X=[(3, 0)], Y=[(4, 0)],
                                           Z=[(0, 0), (1, 0), (2, 0)], S=[])
    assert plus_z1 < base


# ---------------------------------------------------------------------------
# Tier 4: simulation ground truth (variance vs adjustment information)
# ---------------------------------------------------------------------------

def test_variance_matches_adjustment_information(opt_vs_adjust_model):
    """Lemma: J_Z - J_Z' = 1/2 ln(Var(beta_Z')/Var(beta_Z)) for the
    least-squares X->Y coefficient."""
    links = opt_vs_adjust_model
    sig = np.ones(5)
    rs = np.random.RandomState(0)
    noises = [(lambda s: (lambda T: np.sqrt(s)
              * rs.standard_normal(T)))(s) for s in sig]
    data, nonstat = toys.structural_causal_process(
        links, T=400000, noises=noises, seed=0)
    assert not nonstat
    o = OracleCI(links=links, noise_variances=sig, measure_type='cmi')

    def coeff_var_proxy(Z):
        cols = [3] + [z[0] for z in Z]
        M = np.column_stack([data[:, c] for c in cols]
                            + [np.ones(len(data))])
        bY, *_ = np.linalg.lstsq(M, data[:, 4], rcond=None)
        resY = data[:, 4] - M @ bY
        if Z:
            Mz = np.column_stack([data[:, z[0]] for z in Z]
                                + [np.ones(len(data))])
            bX, *_ = np.linalg.lstsq(Mz, data[:, 3], rcond=None)
            resX = data[:, 3] - Mz @ bX
        else:
            resX = data[:, 3] - data[:, 3].mean()
        return resY.var() / resX.var()

    Oset = [(1, 0), (2, 0)]
    Adj = [(0, 0), (1, 0), (2, 0)]
    J_opt = o.get_adjustment_information(X=[(3, 0)], Y=[(4, 0)],
                                         Z=Oset, S=[])
    J_adj = o.get_adjustment_information(X=[(3, 0)], Y=[(4, 0)],
                                         Z=Adj, S=[])
    v_opt = coeff_var_proxy(Oset)
    v_adj = coeff_var_proxy(Adj)
    assert np.isclose(J_opt - J_adj, 0.5 * np.log(v_adj / v_opt), atol=0.01)


# ---------------------------------------------------------------------------
# Tier 5: edge cases and errors
# ---------------------------------------------------------------------------

def test_measure_type_validation():
    with pytest.raises(ValueError, match="measure_type"):
        OracleCI(links={0: []}, measure_type='spearman')


def test_population_cmi_requires_population_version():
    o = OracleCI(links={0: [(0, -1)], 1: [(0, -1)]})  # plain links
    assert not o.population_version
    with pytest.raises(ValueError, match="population version"):
        o.get_population_cmi([(0, -1)], [(1, 0)], [])
    with pytest.raises(ValueError, match="population version"):
        o.get_adjustment_information(X=[(0, -1)], Y=[(1, 0)], Z=[])


def test_adjustment_info_overlap_raises():
    o = OracleCI(links={0: [], 1: [((0, 0), 0.5, lin_f)]},
                 noise_variances=[1., 1.], measure_type='cmi')
    with pytest.raises(ValueError, match="overlap"):
        o.get_adjustment_information(X=[(0, 0)], Y=[(0, 0)], Z=[])


def test_observed_vars_translation_in_adjustment_info():
    """Hidden confounder excluded from observed_vars; indices are in
    observed space."""
    links = {0: [],                                  # hidden L (var 0)
             1: [((0, 0), 1.0, lin_f)],              # Z observed
             2: [((1, 0), 0.6, lin_f)],              # X observed
             3: [((1, 0), 0.5, lin_f), ((2, 0), 0.9, lin_f)]}  # Y
    o = OracleCI(links=links, observed_vars=[1, 2, 3],
                 noise_variances=np.ones(4), measure_type='cmi')
    # observed indices: 0->Z(var1), 1->X(var2), 2->Y(var3)
    J = o.get_adjustment_information(X=[(1, 0)], Y=[(2, 0)], Z=[(0, 0)], S=[])
    izy = o.get_population_cmi([(0, 0)], [(2, 0)], [(1, 0)])
    ixz = o.get_population_cmi([(1, 0)], [(0, 0)], [])
    assert np.isclose(J, izy - ixz, atol=1e-12)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
