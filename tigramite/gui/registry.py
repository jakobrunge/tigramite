"""Registry of the causal discovery methods and conditional independence
tests of the GUI.

Each method and test is described by a spec. The parameter forms are built
from the signatures and the numpydoc docstrings, so a new parameter of a
method appears in the GUI without changes here.
"""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

import importlib
import inspect
import math
import re
from dataclasses import dataclass


@dataclass
class Param:
    """A parameter of a method or test, as shown in a form."""
    name: str
    default: object
    kind: str              # 'bool', 'int', 'float', 'str', 'choice', 'literal'
    choices: tuple = ()
    help: str = ''
    optional: bool = False  # default is None
    required: bool = False  # no default in the signature


def _parse_docstring(doc):
    """Parameter name -> (type line, description) of a numpydoc docstring."""
    params = {}
    if not doc:
        return params
    lines = inspect.cleandoc(doc).splitlines()
    in_params = False
    name = None
    for k, line in enumerate(lines):
        stripped = line.strip()
        if stripped in ('Parameters', 'Attributes', 'Returns', 'Raises',
                        'Notes', 'References', 'Examples', 'See Also',
                        'Yields'):
            in_params = (stripped == 'Parameters'
                         and k + 1 < len(lines)
                         and set(lines[k + 1].strip()) == {'-'})
            name = None
            continue
        if not in_params or set(stripped) == {'-'}:
            continue
        match = re.match(r'^(\w+)\s*:\s*(.*)$', line)
        if match and not line.startswith(' '):
            name = match.group(1)
            params[name] = [match.group(2).strip(), '']
        elif name is not None and stripped:
            params[name][1] = (params[name][1] + ' ' + stripped).strip()
    return {k: (v[0], v[1]) for k, v in params.items()}


def _choices(type_line):
    """Choices from a type line like "{'a', 'b'}" or "{'a', True}"."""
    match = re.search(r'\{([^}]*)\}', type_line)
    if not match:
        return ()
    out = []
    for item in match.group(1).split(','):
        item = item.strip()
        if not item:
            continue
        if item in ('True', 'False', 'None'):
            out.append({'True': True, 'False': False, 'None': None}[item])
        elif item[0] in '"\'' and item[-1] in '"\'':
            out.append(item[1:-1])
        else:
            try:
                out.append(int(item))
            except ValueError:
                return ()
    return tuple(out)


def params_of(func, doc_sources=(), exclude=()):
    """Parameters of a callable as a list of Param.

    Parameters
    ----------
    func : callable
        Function or method whose signature is used.
    doc_sources : list of callables or classes
        Further docstrings to look up descriptions in (e.g. the class
        docstring for __init__ parameters, or base classes).
    exclude : list of str
        Parameter names to leave out.
    """
    docs = {}
    for source in list(doc_sources)[::-1] + [func]:
        docs.update(_parse_docstring(inspect.getdoc(source)))
    out = []
    for name, p in inspect.signature(func).parameters.items():
        if (name in ('self', 'cls') or name in exclude
                or p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL)):
            continue
        default = p.default if p.default is not p.empty else None
        type_line, description = docs.get(name, ('', ''))
        choices = _choices(type_line)
        if choices and (default in choices or default is None):
            kind = 'choice'
        elif isinstance(default, bool):
            kind = 'bool'
        elif isinstance(default, int):
            kind = 'int'
        elif isinstance(default, float):
            kind = 'float'
        elif isinstance(default, str):
            kind = 'str'
        else:
            kind = 'literal'
        out.append(Param(name=name, default=default, kind=kind,
                         choices=choices, help=description,
                         optional=default is None,
                         required=p.default is p.empty))
    return out


# Choices and defaults the docstrings do not give in {...} form. Keys are
# parameter names, or 'Spec name.parameter' for one method or test only.
OVERRIDES = {
    'significance': {'choices': ('analytic', 'shuffle_test', 'fixed_thres')},
    'conflict_resolution': {'choices': ('automatic', True, False)},
    'fdr_method': {'choices': ('none', 'fdr_bh')},
    'mask_type': {'choices': (None, 'y', 'x', 'z', 'xy', 'xz', 'yz', 'xyz')},
    'confidence': {'choices': (None, 'analytic', 'bootstrap')},
    'transform': {'choices': ('ranks', 'standardize', 'uniform', 'none')},
    'CMIknnMixed.transform': {'choices': ('ranks', 'standardize', 'scale',
                                          'none')},
    'CMIknn.significance': {'choices': ('shuffle_test', 'fixed_thres')},
    'CMIknnMixed.significance': {'choices': ('shuffle_test',
                                             'fixed_thres')},
    'CMIsymb.significance': {'choices': ('shuffle_test', 'fixed_thres')},
    'ParCorrWLS.expert_knowledge': {
        'choices': ('time-dependent heteroskedasticity',
                    'homoskedasticity')},
    'GLDF.method': {'choices': ('pcmciplus', 'pcmci', 'lpcmci')},
    'GLDF.pattern': {'choices': ('time',)},
    'Regime-PCMCI.num_regimes': {'kind': 'int', 'default': 2},
    'Regime-PCMCI.max_transitions': {'kind': 'int', 'default': 5},
}


def _apply_overrides(spec_name, params):
    for p in params:
        for key in (p.name, '%s.%s' % (spec_name, p.name)):
            override = OVERRIDES.get(key)
            if not override:
                continue
            if 'choices' in override:
                p.choices = tuple(override['choices'])
                p.kind = 'choice'
            if 'kind' in override:
                p.kind = override['kind']
            if 'default' in override:
                p.default = override['default']
                p.optional = False
    return params


def _import(module, name):
    return getattr(importlib.import_module(module), name)


def available(module):
    """Whether a module can be imported (e.g. torch or ortools)."""
    try:
        importlib.import_module(module)
        return True
    except Exception:  # noqa: BLE001 (any import failure)
        return False


# --------------------------------------------------------------------------
# Conditional independence tests
# --------------------------------------------------------------------------

@dataclass
class TestSpec:
    name: str
    module: str
    cls: str
    description: str
    data: str                       # 'continuous', 'discrete' or 'mixed'
    requires: tuple = ()            # extra modules
    basic: tuple = ('significance',)

    @property
    def import_line(self):
        return 'from %s import %s' % (self.module, self.cls)

    def get_class(self):
        return _import(self.module, self.cls)

    def params(self):
        from tigramite.independence_tests.independence_tests_base import CondIndTest
        cls = self.get_class()
        own = params_of(cls.__init__, doc_sources=[cls, CondIndTest],
                        exclude=('verbosity', 'gt_std_matrix',
                                 'null_dist_filename', 'null_fit',
                                 'cond_ind_test', 'gp_params'))
        names = {p.name for p in own}
        base = [p for p in params_of(CondIndTest.__init__,
                                     doc_sources=[CondIndTest],
                                     exclude=('verbosity', 'n_jobs'))
                if p.name not in names]
        return _apply_overrides(self.name, own + base)

    def is_available(self):
        return all(available(m) for m in self.requires)


TESTS = {spec.name: spec for spec in [
    TestSpec('ParCorr', 'tigramite.independence_tests.parcorr', 'ParCorr',
             'Partial correlation: linear dependencies, Gaussian noise.',
             'continuous'),
    TestSpec('RobustParCorr', 'tigramite.independence_tests.robust_parcorr',
             'RobustParCorr',
             'Partial correlation after a normal score transform: linear '
             'dependencies, any marginal distributions.', 'continuous'),
    TestSpec('ParCorrWLS', 'tigramite.independence_tests.parcorr_wls',
             'ParCorrWLS',
             'Partial correlation with weighted least squares: linear '
             'dependencies, heteroskedastic noise.', 'continuous',
             basic=('significance', 'expert_knowledge', 'window_size')),
    TestSpec('ParCorrMult', 'tigramite.independence_tests.parcorr_mult',
             'ParCorrMult',
             'Partial correlation for vector-valued variables.',
             'continuous', basic=('significance', 'correlation_type')),
    TestSpec('GPDC', 'tigramite.independence_tests.gpdc', 'GPDC',
             'Gaussian process regression and distance correlation: '
             'additive nonlinear dependencies.', 'continuous',
             requires=('sklearn',)),
    TestSpec('GPDCtorch', 'tigramite.independence_tests.gpdc_torch',
             'GPDCtorch', 'GPDC with PyTorch and GPyTorch. It uses NVIDIA '
             'GPUs (CUDA) if available; otherwise, e.g. on a Mac, it runs on '
             'the CPU and is slow.', 'continuous',
             requires=('torch', 'gpytorch')),
    TestSpec('CMIknn', 'tigramite.independence_tests.cmiknn', 'CMIknn',
             'Conditional mutual information with nearest neighbours: '
             'general dependencies (permutation test, slow).',
             'continuous',
             basic=('significance', 'knn', 'shuffle_neighbors',
                    'sig_samples')),
    TestSpec('Gsquared', 'tigramite.independence_tests.gsquared',
             'Gsquared', 'G-squared test for discrete variables.',
             'discrete'),
    TestSpec('CMIsymb', 'tigramite.independence_tests.cmisymb', 'CMIsymb',
             'Conditional mutual information for discrete variables '
             '(permutation test).', 'discrete',
             basic=('significance', 'sig_samples')),
    TestSpec('RegressionCI', 'tigramite.independence_tests.regressionCI',
             'RegressionCI',
             'Regression test for mixed discrete and continuous '
             'variables (linear).', 'mixed'),
    TestSpec('CMIknnMixed', 'tigramite.independence_tests.cmiknn_mixed',
             'CMIknnMixed',
             'Conditional mutual information for mixed discrete and '
             'continuous variables (permutation test, slow).', 'mixed',
             basic=('significance', 'knn', 'sig_samples')),
]}


# --------------------------------------------------------------------------
# Causal discovery methods
# --------------------------------------------------------------------------

@dataclass
class MethodSpec:
    name: str
    module: str
    cls: str                    # class, or function for function methods
    run: str                    # run method ('' for function methods)
    description: str
    assumptions: str
    output: str
    basic: tuple
    needs_test: bool = True
    link_assumptions: bool = True
    ensembles: bool = True      # bootstrap and sliding windows
    extra: tuple = ()           # special inputs, see SPECIAL_INPUTS
    exclude: tuple = ()
    requires: tuple = ()
    multiple_datasets: str = 'allowed'   # 'allowed', 'required', 'no'
    effects: bool = True        # output usable for causal effects
    reference: str = ''

    @property
    def non_timeseries(self):
        """The method also runs on data without time order."""
        from tigramite.pcmci_base import PCMCIbase
        return self.run in PCMCIbase.NON_TIMESERIES_METHODS

    @property
    def import_line(self):
        return 'from %s import %s' % (self.module, self.cls)

    def run_callable(self):
        obj = _import(self.module, self.cls)
        return getattr(obj, self.run) if self.run else obj

    def params(self):
        func = self.run_callable()
        doc_sources = []
        if self.run:
            cls = _import(self.module, self.cls)
            doc_sources = [base.__dict__[self.run]
                           for base in inspect.getmro(cls)[::-1]
                           if self.run in base.__dict__]
            # run_pac_pcmciplus forwards to PCMCIplus.run_pcmciplus
            if self.name in ('PAC-PCMCI+', 'SAC-PCMCI+'):
                from tigramite.pcmciplus import PCMCIplus
                func = PCMCIplus.run_pcmciplus
                doc_sources = [PCMCIplus.run_pcmciplus]
        return _apply_overrides(self.name, params_of(
            func, doc_sources=doc_sources,
            exclude=('selected_links', 'link_assumptions', 'data', 'mask',
                     'var_names', 'method_kwargs', 'context_values',
                     'n_jobs') + tuple(self.exclude)))

    def is_available(self):
        return all(available(m) for m in self.requires)


_PCMCI_BASIC = ('tau_min', 'tau_max', 'pc_alpha')

METHODS = {spec.name: spec for spec in [
    MethodSpec(
        'PCMCI+', 'tigramite.pcmciplus', 'PCMCIplus', 'run_pcmciplus',
        'Lagged and contemporaneous links.',
        'Causal stationarity, no hidden variables.',
        'Time series CPDAG: directed lagged links, directed and undirected '
        'contemporaneous links.',
        _PCMCI_BASIC + ('conflict_resolution',),
        reference='J. Runge, UAI 2020'),
    MethodSpec(
        'PCMCI', 'tigramite.pcmci', 'PCMCI', 'run_pcmci',
        'Lagged links (and undirected contemporaneous links for '
        'tau_min = 0).',
        'Causal stationarity, no contemporaneous causal links, no hidden '
        'variables.',
        'Directed lagged links, undirected contemporaneous links.',
        _PCMCI_BASIC + ('alpha_level', 'fdr_method'),
        reference='J. Runge et al., Science Advances 2019'),
    MethodSpec(
        'LPCMCI', 'tigramite.lpcmci', 'LPCMCI', 'run_lpcmci',
        'Lagged and contemporaneous links with hidden confounders.',
        'Causal stationarity.',
        'Time series PAG.', _PCMCI_BASIC + ('n_preliminary_iterations',),
        effects=False,
        reference='A. Gerhardus, J. Runge, NeurIPS 2020'),
    MethodSpec(
        'PC algorithm', 'tigramite.pcalg', 'PCalg', 'run_pcalg',
        'The PC algorithm on the time series graph.',
        'Causal stationarity, no hidden variables.',
        'Time series CPDAG.', _PCMCI_BASIC + ('conflict_resolution',)),
    MethodSpec(
        'J-PCMCI+', 'tigramite.jpcmciplus', 'JPCMCIplus', 'run_jpcmciplus',
        'Several datasets with observed context variables (system, time '
        'context and space context nodes).',
        'Multiple datasets, causal stationarity, no hidden system '
        'confounding except through contexts.',
        'Joint time series CPDAG.', _PCMCI_BASIC,
        extra=('node_classification',), multiple_datasets='required',
        ensembles=False,
        reference='W. Günther, U. Ninad, J. Runge, UAI 2023'),
    MethodSpec(
        'Regime-PCMCI', 'tigramite.rpcmci', 'RPCMCI', 'run_rpcmci',
        'Regimes in time that are not observed: the regimes and one graph '
        'per regime.',
        'No contemporaneous causal links, no hidden variables, a few '
        'regime transitions.',
        'Regime variable and one graph per regime.',
        ('num_regimes', 'max_transitions', 'tau_min', 'tau_max',
         'pc_alpha', 'num_iterations', 'max_anneal'),
        link_assumptions=False, ensembles=False, requires=('ortools',),
        multiple_datasets='no', effects=False,
        reference='E. Saggioro et al., Chaos 2020'),
    MethodSpec(
        'PCMCI-Omega', 'tigramite.further_methods.pcmci_omega', 'PCMCIOmega',
        'run_pcmciomega',
        'Mechanisms that change periodically (e.g. with the seasons).',
        'Semi-stationarity, no contemporaneous causal links, no hidden '
        'variables.',
        'Periodicity of every variable and the lagged links of each phase.',
        ('tau_max', 'omega_max', 'pc_alpha', 'alpha_level'),
        ensembles=False,
        reference='S. Gao et al., NeurIPS 2023'),
    MethodSpec(
        'PAC-PCMCI+', 'tigramite.endogenous_contexts',
        'EndogenousContextPCMCIplus', 'run_pac_pcmciplus',
        'One graph per value of an observed context variable that can '
        'depend on the system; persistent context.',
        'Persistent context, no cycles through the context, no hidden '
        'variables.',
        'One time series CPDAG per context value.',
        _PCMCI_BASIC, extra=('context_vars',), ensembles=False,
        reference='O.-I. Popescu et al., ICML 2026'),
    MethodSpec(
        'SAC-PCMCI+', 'tigramite.endogenous_contexts',
        'EndogenousContextPCMCIplus', 'run_sac_pcmciplus',
        'One graph per value of an observed context variable that can '
        'depend on the system; sparse context links.',
        'At most one context parent per variable, no cycles through the '
        'context, no hidden variables.',
        'One time series CPDAG per context value.',
        _PCMCI_BASIC, extra=('context_vars',), ensembles=False,
        reference='O.-I. Popescu et al., ICML 2026'),
    MethodSpec(
        'TS-BOSS', 'tigramite.further_methods.tsboss', 'TSBOSS',
        'run_tsboss',
        'Score-based search (BIC), no conditional independence test.',
        'Causal stationarity, no hidden variables, linear Gaussian.',
        'Time series CPDAG.', ('tau_min', 'tau_max', 'penalty_discount'),
        needs_test=False, extra=('mask_type',),
        reference='I. G. Castillo Mansilla, U. Ninad, PGM 2026'),
    MethodSpec(
        'SVAR-FCI', 'tigramite.further_methods.svarfci', 'SVARFCI',
        'run_svarfci',
        'Lagged and contemporaneous links with hidden confounders.',
        'Causal stationarity.', 'Time series PAG.', _PCMCI_BASIC,
        effects=False, reference='D. Malinsky, P. Spirtes, 2018'),
    MethodSpec(
        'SVAR-RFCI', 'tigramite.further_methods.svarrfci', 'SVARRFCI',
        'run_svarrfci',
        'Faster variant of SVAR-FCI.', 'Causal stationarity.',
        'Time series PAG.', _PCMCI_BASIC, effects=False),
    MethodSpec(
        'GLDF', 'tigramite.gldf', 'run_gldf', '',
        'Links that change between unobserved contexts that persist in '
        'time (regimes, non-stationarity).',
        'Contexts that change rarely compared with blocks of samples; '
        'linear dependencies (partial correlation); assumptions of the '
        'chosen base method.',
        'Labeled union graph and the graphs of the states.',
        ('method', 'pattern', 'tau_max', 'pc_alpha', 'alpha_level'),
        needs_test=False, link_assumptions=False, ensembles=False,
        multiple_datasets='no', exclude=('block_shape',
                                         'homogeneity_test_kwargs',
                                         'weak_regime_test_kwargs'),
        reference='M. Rabel, J. Runge, arXiv:2511.21537'),
]}


# Values of special inputs: shown as dedicated widgets, not generic forms
SPECIAL_INPUTS = {
    'node_classification': ('system', 'time_context', 'space_context',
                            'time_dummy', 'space_dummy'),
    'context_vars': None,
    'mask_type': ('y', 'x', 'xy'),   # TS-BOSS (no test that takes it)
}


def method_names(include_unavailable=True):
    return [name for name, spec in METHODS.items()
            if include_unavailable or spec.is_available()]


def test_names(include_unavailable=True):
    return [name for name, spec in TESTS.items()
            if include_unavailable or spec.is_available()]


def format_value(value):
    """Python source of a parameter value."""
    if isinstance(value, float) and math.isinf(value):
        return 'np.inf' if value > 0 else '-np.inf'
    return repr(value)

