"""Tests of ``run_non_timeseries_version_of`` (data without time order).

The samples are i.i.d.; the methods run with tau_min = tau_max = 0:
PC (PCalg, PCMCIplus), FCI-type (LPCMCI, SVARFCI, SVARRFCI), BOSS (TSBOSS)
and JCI with PC (JPCMCIplus).
"""

import warnings

import numpy as np
import pytest

from tigramite import data_processing as pp
from tigramite.further_methods.svarfci import SVARFCI
from tigramite.further_methods.svarrfci import SVARRFCI
from tigramite.further_methods.tsboss import TSBOSS
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.jpcmciplus import JPCMCIplus
from tigramite.lpcmci import LPCMCI
from tigramite.pcalg import PCalg
from tigramite.pcmci import PCMCI
from tigramite.pcmciplus import PCMCIplus


@pytest.fixture(scope='module')
def iid_data():
    """X0 -> X1 -> X2 <- L -> X3 with L hidden."""
    rng = np.random.default_rng(0)
    T = 2000
    L = rng.standard_normal(T)
    X0 = rng.standard_normal(T)
    X1 = 0.8 * X0 + rng.standard_normal(T)
    X2 = 0.7 * X1 + L + rng.standard_normal(T)
    X3 = L + rng.standard_normal(T)
    return np.c_[X0, X1, X2, X3]


def _links(graph):
    g = graph[:, :, 0]
    return {(i, g[i, j], j) for i in range(g.shape[0])
            for j in range(g.shape[0]) if g[i, j] and i < j}


# Without the hidden L, PC and BOSS take X3 for a cause of X2. The
# FCI-type methods leave the marks at X1 and X3 open (no ancestor claim).
PC_GRAPH = {(0, 'o-o', 1), (1, '-->', 2), (2, '<--', 3)}
FCI_GRAPH = {(0, 'o-o', 1), (1, 'o->', 2), (2, '<-o', 3)}


@pytest.mark.parametrize('cls, method, expected', [
    (PCalg, 'run_pcalg', PC_GRAPH),
    (PCMCIplus, 'run_pcmciplus', PC_GRAPH),
    (LPCMCI, 'run_lpcmci', FCI_GRAPH),
    (SVARFCI, 'run_svarfci', FCI_GRAPH),
    (SVARRFCI, 'run_svarrfci', FCI_GRAPH),
    (TSBOSS, 'run_tsboss', PC_GRAPH),
])
def test_methods_on_iid_data(iid_data, cls, method, expected):
    if cls is TSBOSS:
        model = cls(dataframe=pp.DataFrame(iid_data))
        args = {}
    else:
        model = cls(dataframe=pp.DataFrame(iid_data), cond_ind_test=ParCorr())
        args = {'pc_alpha': 0.01}
    results = model.run_non_timeseries_version_of(method, args)
    assert results['graph'].shape == (4, 4, 1)
    assert _links(results['graph']) == expected


def test_jpcmciplus_on_iid_datasets():
    # Three datasets; the context C shifts X1 only.
    rng = np.random.default_rng(1)
    T = 1000
    datasets = {}
    for m in range(3):
        X0 = rng.standard_normal(T)
        X1 = 0.8 * X0 + m + rng.standard_normal(T)
        X2 = 0.7 * X1 + rng.standard_normal(T)
        datasets[m] = np.c_[X0, X1, X2, np.full(T, float(m))]
    dataframe = pp.DataFrame(datasets, analysis_mode='multiple',
                             var_names=['X0', 'X1', 'X2', 'C'])
    model = JPCMCIplus(dataframe=dataframe, cond_ind_test=ParCorr(),
                       node_classification={0: 'system', 1: 'system',
                                            2: 'system', 3: 'space_context'})
    results = model.run_non_timeseries_version_of('run_jpcmciplus',
                                                  {'pc_alpha': 0.01})
    links = _links(results['graph'])
    assert (1, '<--', 3) in links             # C --> X1
    assert (0, '-->', 1) in links and (1, '-->', 2) in links
    assert not any(3 in (i, j) and (i, j) != (1, 3) for i, _, j in links)


def test_matches_the_old_pc_function(iid_data):
    """Same results as run_pcalg_non_timeseries_data before 6.0."""
    model = PCalg(dataframe=pp.DataFrame(iid_data), cond_ind_test=ParCorr())
    new = model.run_non_timeseries_version_of(
        'run_pcalg', dict(pc_alpha=0.05, contemp_collider_rule='majority'))
    # The old implementation: run_pcalg at lag 0, lags removed.
    old = PCalg(dataframe=pp.DataFrame(iid_data),
                cond_ind_test=ParCorr()).run_pcalg(
        pc_alpha=0.05, tau_min=0, tau_max=0, mode='standard',
        contemp_collider_rule='majority')
    for key in ('graph', 'p_matrix', 'val_matrix'):
        np.testing.assert_array_equal(new[key], old[key])
    assert new['sepsets'] == {
        (pair[0][0], pair[1]): [c[0] for c in conds]
        for pair, conds in old['sepsets'].items()}
    assert new['ambiguous_triples'] == [
        (t[0][0], t[1], t[2]) for t in old['ambiguous_triples']]
    # Lag-free separating sets, e.g. X0 and X2 are separated by X1.
    assert any(sorted(pair) == [0, 2] and conds == [1]
               for pair, conds in new['sepsets'].items())


def test_deprecated_functions(iid_data):
    args = dict(pc_alpha=0.05)
    new = PCalg(dataframe=pp.DataFrame(iid_data), cond_ind_test=ParCorr(),
                ).run_non_timeseries_version_of('run_pcalg', args)
    with pytest.warns(DeprecationWarning,
                      match="run_non_timeseries_version_of"):
        old = PCalg(dataframe=pp.DataFrame(iid_data), cond_ind_test=ParCorr(),
                    ).run_pcalg_non_timeseries_data(**args)
    with pytest.warns(DeprecationWarning,
                      match="run_non_timeseries_version_of") as record:
        older = PCMCI(dataframe=pp.DataFrame(iid_data),
                      cond_ind_test=ParCorr()).run_pcalg_non_timeseries_data(
            0.05)
    assert len(record) == 1
    for res in (old, older):
        np.testing.assert_array_equal(res['graph'], new['graph'])
        assert res['sepsets'] == new['sepsets']


def test_errors(iid_data):
    model = PCMCI(dataframe=pp.DataFrame(iid_data), cond_ind_test=ParCorr())
    with pytest.raises(ValueError, match='method must be one of'):
        model.run_non_timeseries_version_of('run_pcmci', {})
    pc = PCalg(dataframe=pp.DataFrame(iid_data), cond_ind_test=ParCorr())
    with pytest.raises(ValueError, match='tau_max must be 0'):
        pc.run_non_timeseries_version_of('run_pcalg', {'tau_max': 1})
    with pytest.raises(ValueError, match='has no method'):
        pc.run_non_timeseries_version_of('run_lpcmci', {})


def test_bootstrap(iid_data):
    model = PCalg(dataframe=pp.DataFrame(iid_data[:400]),
                  cond_ind_test=ParCorr())
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        results = model.run_bootstrap_of(
            'run_non_timeseries_version_of',
            dict(method='run_pcalg', method_args=dict(pc_alpha=0.01)),
            boot_samples=5, seed=3)
    summary = results['summary_results']
    assert summary['most_frequent_links'].shape == (4, 4, 1)
    assert summary['link_frequency'][1, 2, 0] == 1.0


@pytest.mark.parametrize('method', ['run_pac_pcmciplus', 'run_sac_pcmciplus'])
def test_endogenous_context_on_iid_data(method):
    """Adaptive PC of Guenther et al. (NeurIPS 2024) for an endogenous
    context: R is a common effect of X1 and X3 and switches X4 -> X2."""
    from tigramite.endogenous_contexts import EndogenousContextPCMCIplus
    from tigramite.independence_tests.regressionCI import RegressionCI
    rng = np.random.default_rng(0)
    T = 4000
    X1, X3, X4 = (rng.standard_normal(T) for _ in range(3))
    R = (X1 + X3 + 0.5 * rng.standard_normal(T) > 0).astype(float)
    X2 = 0.8 * R * X4 + 0.5 * R + rng.standard_normal(T)
    data = np.c_[X1, X2, X3, X4, R]
    data_type = np.zeros(data.shape, dtype=int)
    data_type[:, 4] = 1
    model = EndogenousContextPCMCIplus(
        dataframe=pp.DataFrame(data, data_type=data_type),
        cond_ind_test=ParCorr(), context_vars=[4],
        context_cond_ind_test=RegressionCI())
    results = model.run_non_timeseries_version_of(method, {'pc_alpha': 0.01})
    common = {(0, '-->', 4), (2, '-->', 4), (1, '<--', 4)}
    assert _links(results['graphs'][0.0]) == common
    assert _links(results['graphs'][1.0]) == common | {(1, '<--', 3)}
    # No spurious X1 - X3 link, which PC on the samples of one context
    # value (a mask) would give: R is a common effect of X1 and X3.
    naive = PCalg(dataframe=pp.DataFrame(data[R == 1][:, :4]),
                  cond_ind_test=ParCorr()).run_non_timeseries_version_of(
        'run_pcalg', {'pc_alpha': 0.01})
    assert (0, 'o-o', 2) in _links(naive['graph'])
    for res in results['context_results'].values():
        assert all(isinstance(pair[0], (int, np.integer))
                   for pair in res['sepsets'])
