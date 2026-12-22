"""One class per discovery method (6.0).

PCMCI, PCMCIplus, PCalg, FullCI and BivCI are separate classes that share the
PC machinery through the mixin ``PCalgEngine``. These tests pin down

* the class layout (a class exposes the methods of its own algorithm only),
* that the deprecated entry points on ``PCMCI`` (``run_pcmciplus``,
  ``run_pcalg``, ``run_pcalg_non_timeseries_data``, ``run_fullci``,
  ``run_bivci``) warn and return exactly what the new classes return, and
  leave the same state on the object,
* that the method wrappers of ``PCMCIbase`` refuse methods that belong to
  another class with a message naming the right class,
* that the private helpers that used to live in ``tigramite.pcmci`` are still
  importable from there.
"""
import warnings

import numpy as np
import pytest

from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.jpcmciplus import JPCMCIplus
from tigramite.lpcmci import LPCMCI
from tigramite.pcalg import PCalg
from tigramite.pcalg_engine import PCalgEngine
from tigramite.pcmci import PCMCI, FullCI, BivCI
from tigramite.pcmci_base import PCMCIbase
from tigramite.pcmciplus import PCMCIplus
from tigramite.toymodels import structural_causal_processes as toys


def _lin(x):
    return x


# lagged chain 0 -> 1 -> 2 plus a contemporaneous link 0 --> 3
_LINKS = {
    0: [((0, -1), 0.5, _lin)],
    1: [((1, -1), 0.4, _lin), ((0, -1), 0.6, _lin)],
    2: [((2, -1), 0.4, _lin), ((1, -1), 0.6, _lin)],
    3: [((3, -1), 0.3, _lin), ((0, 0), 0.7, _lin)],
}


@pytest.fixture(scope="module")
def data():
    d, _ = toys.structural_causal_process(_LINKS, T=400, seed=3)
    return d


def _df(data):
    return pp.DataFrame(data)


def _make(cls, data, **kw):
    return cls(dataframe=_df(data), cond_ind_test=ParCorr(), verbosity=0, **kw)


def _assert_results_equal(a, b):
    assert set(a) == set(b)
    for key in a:
        va, vb = a[key], b[key]
        if isinstance(va, np.ndarray):
            assert va.shape == vb.shape, key
            if va.dtype.kind == 'f':
                np.testing.assert_array_equal(va, vb, err_msg=key)
            else:
                assert np.array_equal(va, vb), key


# --------------------------------------------------------------------------
# Class layout
# --------------------------------------------------------------------------
def test_engine_and_base_share_no_names():
    """Mixing in the engine must not shadow or be shadowed by the base."""
    engine = {n for n in vars(PCalgEngine) if not n.startswith('__')}
    base = {n for n in vars(PCMCIbase) if not n.startswith('__')}
    assert not (engine & base), sorted(engine & base)


def test_engine_has_no_discovery_entry_points():
    assert not {n for n in vars(PCalgEngine)
                if n in ('run_pcmci', 'run_pcmciplus', 'run_pcalg',
                         'run_mci', 'run_fullci', 'run_bivci')}


def test_pcmciplus_exposes_only_its_own_methods(data):
    p = _make(PCMCIplus, data)
    for name in ('run_pcmci', 'run_mci', 'run_fullci', 'run_bivci',
                 'run_pcalg', 'run_pcalg_non_timeseries_data',
                 'get_lagged_dependencies'):
        assert not hasattr(p, name), name
    assert hasattr(p, 'run_pcmciplus') and hasattr(p, 'run_pc1_phase')


def test_pcalg_exposes_only_its_own_methods(data):
    p = _make(PCalg, data)
    for name in ('run_pcmci', 'run_mci', 'run_fullci', 'run_bivci',
                 'run_pcmciplus', 'get_lagged_dependencies'):
        assert not hasattr(p, name), name
    assert hasattr(p, 'run_pcalg')
    assert hasattr(p, 'run_pcalg_non_timeseries_data')


def test_pcmci_family_methods():
    for name in ('run_pcmci', 'run_mci', 'run_pc1_phase',
                 'get_lagged_dependencies'):
        assert hasattr(PCMCI, name), name
    # FullCI and BivCI own exactly their method and reuse the MCI machinery
    assert 'run_fullci' in vars(FullCI) and 'run_fullci' not in vars(BivCI)
    assert 'run_bivci' in vars(BivCI) and 'run_bivci' not in vars(FullCI)
    assert issubclass(FullCI, PCMCI) and issubclass(BivCI, PCMCI)
    # the methods that moved out of PCMCI are not defined in its body anymore
    # except as deprecated entry points, which are thin wrappers
    for name in ('run_pcmciplus', 'run_pcalg',
                 'run_pcalg_non_timeseries_data', 'run_fullci', 'run_bivci'):
        assert 'Deprecated' in PCMCI.__dict__[name].__doc__, name


def test_jpcmciplus_is_a_pcmciplus_not_a_pcmci():
    assert issubclass(JPCMCIplus, PCMCIplus)
    assert not issubclass(JPCMCIplus, PCMCI)
    assert hasattr(JPCMCIplus, 'run_jpcmciplus')
    assert not hasattr(JPCMCIplus, 'run_pcmci')


def test_lpcmci_is_unaffected():
    assert issubclass(LPCMCI, PCMCIbase)
    assert not issubclass(LPCMCI, PCalgEngine)
    assert not hasattr(LPCMCI, 'run_pc1_phase')


def test_private_helpers_still_importable_from_pcmci():
    from tigramite import pcmci, pcalg_engine
    for name in ('_create_nested_dictionary', '_nested_to_normal',
                 '_separation_confidence'):
        assert getattr(pcmci, name) is getattr(pcalg_engine, name)


# --------------------------------------------------------------------------
# Deprecated entry points on PCMCI
# --------------------------------------------------------------------------
_SHIMS = [
    ('run_pcmciplus', PCMCIplus,
     dict(tau_min=0, tau_max=2, pc_alpha=0.05)),
    ('run_pcalg', PCalg,
     dict(tau_min=0, tau_max=2, pc_alpha=0.05)),
    ('run_fullci', FullCI, dict(tau_max=2)),
    ('run_bivci', BivCI, dict(tau_max=2)),
]


@pytest.mark.parametrize("method,cls,kwargs", _SHIMS,
                         ids=[s[0] for s in _SHIMS])
def test_deprecated_entry_point_matches_new_class(data, method, cls, kwargs):
    old = _make(PCMCI, data)
    with pytest.warns(DeprecationWarning, match=method) as record:
        res_old = getattr(old, method)(**kwargs)
    # the warning points at the caller, not into tigramite
    assert record[0].filename == __file__

    new = _make(cls, data)
    res_new = getattr(new, method)(**kwargs)

    _assert_results_equal(res_old, res_new)
    # state set by the method is left on the object the user called it on
    state_new = {k for k in new.__dict__ if k not in ('dataframe',)}
    assert state_new <= set(old.__dict__)


def test_deprecated_pcalg_non_timeseries_matches_new_class():
    rng = np.random.RandomState(0)
    x = rng.randn(500, 4)
    x[:, 1] += 0.8 * x[:, 0]
    x[:, 2] += 0.8 * x[:, 1]

    old = PCMCI(dataframe=pp.DataFrame(x), cond_ind_test=ParCorr(),
                verbosity=0)
    with pytest.warns(DeprecationWarning,
                      match='run_pcalg_non_timeseries_data'):
        res_old = old.run_pcalg_non_timeseries_data(pc_alpha=0.05)
    new = PCalg(dataframe=pp.DataFrame(x), cond_ind_test=ParCorr(),
                verbosity=0)
    res_new = new.run_non_timeseries_version_of('run_pcalg',
                                                dict(pc_alpha=0.05))
    _assert_results_equal(res_old, res_new)


def test_new_classes_do_not_warn(data):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        _make(PCMCIplus, data).run_pcmciplus(tau_max=1, pc_alpha=0.05)
        _make(PCalg, data).run_pcalg(tau_max=1, pc_alpha=0.05)
        _make(FullCI, data).run_fullci(tau_max=1)
        _make(BivCI, data).run_bivci(tau_max=1)
        _make(PCMCI, data).run_pcmci(tau_max=1, pc_alpha=0.2)


def test_deprecated_entry_point_through_pc_alpha_optimization(data):
    """The wrappers of the base class also work through the shim."""
    old = _make(PCMCI, data)
    with pytest.warns(DeprecationWarning):
        res_old = old.run_optimize_alpha_of(
            'run_pcmciplus', pc_alpha=[0.01, 0.05], tau_max=2)
    new = _make(PCMCIplus, data)
    res_new = new.run_optimize_alpha_of(
        'run_pcmciplus', pc_alpha=[0.01, 0.05], tau_max=2)
    assert res_old['optimal_alpha'] == res_new['optimal_alpha']
    assert np.array_equal(res_old['graph'], res_new['graph'])


# --------------------------------------------------------------------------
# Wrappers refuse methods of other classes
# --------------------------------------------------------------------------
def test_optimize_alpha_rejects_method_of_other_class(data):
    p = _make(PCalg, data)
    with pytest.raises(ValueError, match="PCalg has no method 'run_pcmciplus'"
                       ) as exc:
        p.run_optimize_alpha_of('run_pcmciplus', pc_alpha=[0.01], tau_max=1)
    assert 'PCMCIplus' in str(exc.value)


def test_bootstrap_rejects_method_of_other_class(data):
    p = _make(PCMCIplus, data)
    with pytest.raises(ValueError, match="PCMCIplus has no method 'run_pcmci'"):
        p.run_bootstrap_of('run_pcmci', {'tau_max': 1}, boot_samples=2)


def test_sliding_window_rejects_method_of_other_class(data):
    p = _make(PCMCIplus, data)
    with pytest.raises(ValueError, match="PCMCIplus has no method 'run_mci'"):
        p.run_sliding_window_of('run_mci', {'tau_max': 1},
                                window_step=50, window_length=100)


def test_wrappers_still_reject_unknown_methods(data):
    p = _make(PCMCIplus, data)
    with pytest.raises(ValueError, match="must be one of"):
        p.run_bootstrap_of('run_nonexistent', {'tau_max': 1})


def test_run_pc_stable_is_deprecated_alias_of_run_pc1_phase():
    """run_pc_stable was renamed to run_pc1_phase; the old name gives the same
    result with a DeprecationWarning, on every class with the PC1 phase."""
    import warnings
    from tigramite.pcmci import PCMCI
    from tigramite.pcmciplus import PCMCIplus
    from tigramite.pcalg import PCalg
    from tigramite.independence_tests.parcorr import ParCorr
    import tigramite.data_processing as pp
    rng = np.random.default_rng(3)
    data = rng.standard_normal((200, 3))
    data[1:, 1] += 0.6 * data[:-1, 0]
    for cls in (PCMCI, PCMCIplus, PCalg):
        new = cls(pp.DataFrame(data), ParCorr()).run_pc1_phase(tau_max=2, pc_alpha=0.2)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            old = cls(pp.DataFrame(data), ParCorr()).run_pc_stable(tau_max=2, pc_alpha=0.2)
        assert old == new
        assert any(issubclass(x.category, DeprecationWarning)
                   and 'run_pc1_phase' in str(x.message) for x in w)
