"""Method chooser of the tigramite GUI: a decision tree.

One question at a time leads to the tigramite methods that fit all answers,
or to the statement that no method in tigramite fits (yet). The tree
follows the method selection flow chart of Runge et al. (2023, Fig. 2) and,
for changing mechanisms and several datasets, its extension by W. Günther
(PhD thesis, Fig. 4.1), cut down to the methods in tigramite.

The tree is data: ``NODES`` (questions) and ``LEAVES`` (results). The GUI
walks it (tab "Help me choose"), ``flowchart`` writes it as a Mermaid
diagram, and ``paths`` lists every path for the tests, which check that
each suggested method allows the answers on its path (``ASSUMES``).
"""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

CREDIT = ('Based on the method selection flow chart of Runge et al. (2023, '
          'Nat. Rev. Earth Environ., Fig. 2) and its extension by W. '
          'Günther (PhD thesis, Fig. 4.1).')

QUESTION, ASSUMPTION, DATA = 'question', 'assumption', 'data'


def _yes_no(yes, no, fact=None):
    """Answers Yes/No; ``fact`` is recorded with True/False."""
    return [{'label': 'Yes', 'next': yes, 'facts': {fact: True} if fact
             else {}},
            {'label': 'No', 'next': no, 'facts': {fact: False} if fact
             else {}}]


def _answer(label, next_key, facts=None, settings=None):
    return {'label': label, 'next': next_key, 'facts': facts or {},
            'settings': settings or {}}


_HIDDEN = ('Can there be hidden common causes (confounders)?',
           ('A variable that is not in the data and drives two variables '
            'in the data.'))
_CONTEMP = ('Can variables affect each other within one time step?',
            ('At the time resolution of your data, e.g. within the same '
             'month for monthly means.'))


def _node(kind, text, help_text, answers):
    return {'kind': kind, 'text': text, 'help': help_text,
            'answers': answers}


NODES = {
    # Common start (Fig. 2 of Runge et al., 2023)
    'start': _node(QUESTION, 'Do you have a causal question?',
                   'A causal question asks what happens under an '
                   'intervention, or which variables drive which. '
                   'Prediction alone is not a causal question.',
                   _yes_no('nodes', 'L_ml')),
    'nodes': _node(DATA, 'Are the causal variables defined?',
                   'Each variable is a meaningful process, e.g. an index or '
                   'a regional mean, not thousands of raw grid points.',
                   _yes_no('goal', 'L_dimred')),
    'goal': _node(QUESTION, 'What do you want to know?', '',
                  [_answer('The causal graph (causal discovery)', 'd_ts'),
                   _answer('The size of an effect, from a known graph',
                           'e_graph')]),
    # Causal discovery
    'd_ts': _node(DATA, 'Are your data time series?',
                  'Samples ordered in time, e.g. daily or monthly values.',
                  [_answer('Yes', 'd_stat', {'timeseries': True}),
                   _answer('No', 'i_multi', {'timeseries': False},
                           {'non_timeseries': True})]),
    'd_stat': _node(ASSUMPTION, 'Do the causal mechanisms stay the same '
                    'over the whole record?',
                    'Stationarity: the same links with the same strengths '
                    'at all times.',
                    _yes_no('d_noise_time', 'n_ctx', 'stationary')),
    'd_noise_time': _node(ASSUMPTION, 'Does the noise variance change, '
                          'over time or with other variables?',
                          'Heteroskedasticity, e.g. larger fluctuations in '
                          'summer. The test ParCorrWLS models it.',
                          [_answer('Yes', 'd_multi',
                                   settings={'test': 'ParCorrWLS'}),
                           _answer('No', 'd_multi')]),
    'd_multi': _node(DATA, 'Do you have several datasets (sites, runs, '
                     'experiments)?', '',
                     _yes_no('d_vary', 'd_det', 'multiple')),
    'd_vary': _node(ASSUMPTION, 'Do the causal mechanisms differ between '
                    'the datasets?',
                    'Different links or link strengths, e.g. between sites '
                    'or model runs. Then the datasets are contexts.',
                    [_answer('Yes', 'g_hidden', {'stationary': False}),
                     _answer('No', 'd_noise')]),
    'd_noise': _node(ASSUMPTION, 'Does the noise differ between the '
                     'datasets (e.g. its variance)?',
                     'If neither the mechanisms nor the noise differ, the '
                     'methods pool the datasets.',
                     [_answer('Yes', 'd_det',
                              settings={'test': 'ParCorrWLS'}),
                      _answer('No', 'd_det')]),
    'd_det': _node(ASSUMPTION, 'Is the system deterministic (little or no '
                   'noise, e.g. chaotic dynamics)?', '',
                   _yes_no('L_ccm', 'd_hidden')),
    'd_hidden': _node(ASSUMPTION, *_HIDDEN,
                      _yes_no('L_lpcmci', 'd_contemp', 'hidden')),
    'd_contemp': _node(ASSUMPTION, *_CONTEMP,
                       _yes_no('L_pcmciplus', 'L_pcmci', 'contemporaneous')),
    # Changing mechanisms (after Fig. 4.1 of Günther's thesis)
    'n_ctx': _node(DATA, 'Do you observe a variable that describes the '
                   'context?',
                   'E.g. a season label, the ENSO phase, a land-use class '
                   'or the dataset index. With it, the system can be '
                   'stationary.',
                   _yes_no('g_hidden', 'n_struct')),
    'g_hidden': _node(ASSUMPTION, *_HIDDEN,
                      _yes_no('g_exo_hidden', 'g_goal', 'hidden')),
    'g_exo_hidden': _node(ASSUMPTION, 'Is the context exogenous (not '
                          'affected by the system variables)?',
                          'Exogenous: e.g. the site, the model run, an '
                          'external forcing. Endogenous: e.g. the ENSO '
                          'phase depends on the temperatures in the data.',
                          _yes_no('L_ctx_lpcmci', 'L_none_ctx',
                                  'exogenous')),
    'g_goal': _node(QUESTION, 'What do you want to learn?', '',
                    [_answer('One graph per context', 'g_exo'),
                     _answer('One graph for all contexts together (links '
                             'present in at least one context)', 'L_union'),
                     _answer('Which links differ between contexts',
                             'L_diff'),
                     _answer('Which variables the context changes',
                             'L_targets')]),
    'g_exo': _node(ASSUMPTION, 'Is the context exogenous (not affected by '
                   'the system variables)?',
                   'Exogenous: e.g. the site, the model run, an external '
                   'forcing. Endogenous: e.g. the ENSO phase depends on the '
                   'temperatures in the data.',
                   _yes_no('L_ctx_exo', 'n_persist', 'exogenous')),
    'n_persist': _node(ASSUMPTION, 'Does the context stay the same for many '
                       'time steps at a time?',
                       'E.g. a phase that lasts months, compared with daily '
                       'data.',
                       _yes_no('L_pac', 'L_sac')),
    'n_struct': _node(ASSUMPTION, 'Are the changes structured?',
                      'Without an observed context, methods can detect '
                      'contexts with a structure in time.',
                      [_answer('Periodic (e.g. seasons)', 'n_period_hidden'),
                       _answer('Regimes that last for a while',
                               'n_regime_hidden'),
                       _answer('Slow drifts or trends', 'L_drift'),
                       _answer('None of these', 'L_frameworks')]),
    'n_period_hidden': _node(ASSUMPTION, *_HIDDEN,
                             _yes_no('L_none_period', 'n_period_contemp',
                                     'hidden')),
    'n_period_contemp': _node(ASSUMPTION, *_CONTEMP,
                              _yes_no('L_phase', 'L_omega',
                                      'contemporaneous')),
    'n_regime_hidden': _node(ASSUMPTION, *_HIDDEN,
                             _yes_no('L_gldf_lpcmci', 'n_regime_contemp',
                                     'hidden')),
    'n_regime_contemp': _node(ASSUMPTION, *_CONTEMP,
                              _yes_no('L_gldf', 'L_regime',
                                      'contemporaneous')),
    # Data without time order
    'i_multi': _node(DATA, 'Do you have several datasets whose mechanisms '
                     'differ?',
                     'E.g. experiments under different conditions. The '
                     'datasets are then contexts.',
                     _yes_no('i_multi_hidden', 'i_ctx', 'multiple')),
    'i_ctx': _node(DATA, 'Do you observe a variable that switches the '
                   'mechanisms (a context)?',
                   'E.g. a land-use class, a soil moisture regime or a '
                   'treatment group.',
                   _yes_no('i_ctx_hidden', 'i_hidden')),
    'i_ctx_hidden': _node(ASSUMPTION, *_HIDDEN,
                          _yes_no('i_ctx_exo', 'L_iid_ctx', 'hidden')),
    'i_ctx_exo': _node(ASSUMPTION, 'Is the context exogenous (not affected '
                       'by the other variables)?',
                       'Exogenous: e.g. a treatment group assigned from '
                       'outside. Endogenous: e.g. a soil moisture regime '
                       'that depends on rain in the data.',
                       _yes_no('L_iid_ctx_fci', 'L_none_iid_ctx',
                               'exogenous')),
    'i_multi_hidden': _node(ASSUMPTION, *_HIDDEN,
                            _yes_no('L_none_iid_jci', 'L_iid_jci', 'hidden')),
    'i_hidden': _node(ASSUMPTION, *_HIDDEN,
                      _yes_no('L_iid_fci', 'L_iid_pc', 'hidden')),
    # Causal effect estimation (Fig. 2)
    'e_graph': _node(DATA, 'Do you know the causal graph?',
                     'From expert knowledge, or found with a discovery '
                     'method. You can draw it in the tab Causal effects.',
                     _yes_no('e_kind', 'd_ts')),
    'e_kind': _node(QUESTION, 'Which effect?', '',
                    [_answer('Total effect', 'e_hidden'),
                     _answer('Direct effect or mediation', 'e_med_hidden')]),
    'e_hidden': _node(ASSUMPTION, 'Can there be hidden confounders (links '
                      '<-> in the graph)?', '',
                      _yes_no('L_adj_hidden', 'e_linear', 'hidden')),
    'e_linear': _node(ASSUMPTION, 'Are the dependencies linear?', '',
                      _yes_no('L_wright', 'L_adj_nonlin', 'linear')),
    'e_med_hidden': _node(ASSUMPTION, 'Can there be hidden confounders?', '',
                          _yes_no('L_none_med', 'e_med_linear', 'hidden')),
    'e_med_linear': _node(ASSUMPTION, 'Are the dependencies linear?', '',
                          _yes_no('L_wright_med', 'L_nde', 'linear')),
}


def _m(name, note='', **settings):
    """A suggested discovery method (name in registry.METHODS)."""
    return {'method': name, 'note': note, 'settings': settings}


def _e(estimator, note='', **settings):
    """A suggested estimator of the tab Causal effects."""
    return {'estimator': estimator, 'note': note, 'settings': settings}


def _none(text):
    return {'kind': 'none', 'text': text, 'items': []}


def _leaf(items, text=''):
    return {'kind': 'methods', 'text': text, 'items': items}


LEAVES = {
    'L_ml': _none('Without a causal question, use a statistical or machine '
                  'learning model. Causal inference is not needed.'),
    'L_dimred': _none('Define the variables first, e.g. reduce a gridded '
                      'field to a few modes (PCA, Varimax) or regional '
                      'means. If no reduction works: causal representation '
                      'learning, outside tigramite.'),
    'L_ccm': _none('Deterministic dynamics break the faithfulness assumption '
                   'of conditional-independence methods. State-space '
                   'methods such as convergent cross mapping fit better; '
                   'they are not in tigramite.'),
    'L_lpcmci': _leaf([_m('LPCMCI', 'recommended: high recall of links.'),
                       _m('SVAR-RFCI', 'faster.'),
                       _m('SVAR-FCI')]),
    'L_pcmci': _leaf([_m('PCMCI', 'lagged links only.')]),
    'L_pcmciplus': _leaf(
        [_m('PCMCI+', 'lagged and contemporaneous links.'),
         _m('TS-BOSS', 'score-based; linear Gaussian data.')],
        'If the results do not convince: restricted model classes '
        '(VARLiNGAM, DYNOTEARS), outside tigramite.'),
    'L_none_ctx': _none('The methods for an endogenous context (PAC-/SAC-'
                        'PCMCI+) assume no hidden confounders. No method in '
                        'tigramite handles both (yet).'),
    'L_ctx_lpcmci': _leaf(
        [_m('LPCMCI', 'once per context value, with a mask that keeps one '
            'value (tab Data) or one dataset at a time.', per_context=True)],
        'Keeping only the samples of one value of an exogenous context '
        'creates no spurious dependencies (no selection bias); for an '
        'endogenous context it can.'),
    'L_union': _leaf(
        [_m('J-PCMCI+', 'one joint graph over all contexts (the union '
            'graph); context and dummy nodes model what differs between the '
            'contexts. Needs several datasets, e.g. one per context value.')],
        'With known intervention targets or local invariance: ICP, seqICP, '
        'I-FCI, S-FCI, outside tigramite.'),
    'L_diff': _leaf(
        [_m('PCMCI+', 'once per context value (a mask each), then compare '
            'the graphs.', per_context=True)],
        'Methods for difference graphs (DCI, iSCAN): outside tigramite.'),
    'L_targets': _leaf(
        [_m('J-PCMCI+', 'the links from the context nodes show which '
            'variables the context changes; needs several datasets, e.g. one '
            'per context value.')],
        'Methods for intervention targets (LIT, PreDITEr): outside '
        'tigramite.'),
    'L_ctx_exo': _leaf(
        [_m('PCMCI+', 'once per context value: with a mask that keeps one '
            'value (tab Data), or one dataset at a time.', per_context=True),
         _m('PAC-PCMCI+', 'one dataset, persistent context; an exogenous '
            'context is a special case of an endogenous one.')]),
    'L_pac': _leaf([_m('PAC-PCMCI+', 'one graph per context value.')]),
    'L_sac': _leaf([_m('SAC-PCMCI+', 'one graph per context value.')]),
    'L_frameworks': _none('Unstructured changes without an observed context: '
                          'frameworks for nonstationarity, outside '
                          'tigramite.'),
    'L_none_period': _none('PCMCI-Omega assumes no hidden confounders. No '
                           'method in tigramite handles periodic changes and '
                           'hidden confounders (yet).'),
    'L_omega': _leaf(
        [_m('PCMCI-Omega', 'estimates the period; lagged links only.'),
         _m('PCMCI', 'with a mask that keeps one phase (tab Data), if the '
            'phases are known.', per_context=True)]),
    'L_phase': _leaf(
        [_m('PCMCI+', 'with a mask that keeps one phase (tab Data), if the '
            'phases are known.', per_context=True)],
        'In the Python interface (not in this GUI), GLDF can also use the '
        'phase as ordering key: its blocks then hold samples of similar '
        'phase.'),
    'L_gldf_lpcmci': _leaf([_m('GLDF', "with method 'lpcmci' "
                               '(experimental).', gldf_method='lpcmci')]),
    'L_regime': _leaf(
        [_m('GLDF', 'finds which links change between unobserved contexts and '
            'where in the data each changing link is active.'),
         _m('Regime-PCMCI', 'a few regimes, number known; lagged links '
            'only.')],
        'Both need a single dataset.'),
    'L_gldf': _leaf([_m('GLDF', 'finds which links change between '
                        'unobserved contexts and where in the data each '
                        'changing link is active.')],
                    'Needs a single dataset.'),
    'L_drift': {'kind': 'step', 'next': 'd_noise_time', 'items': [],
                'facts': {'stationary': True},
                'text': 'Remove slow drifts or trends first (anomalies, '
                        'detrending) or use sliding windows (tab '
                        'Discovery method). '
                        'Then treat the data as stationary. If this does not '
                        'work: frameworks for nonstationarity, outside '
                        'tigramite.'},
    # Data without time order
    'L_iid_pc': _leaf(
        [_m('PC algorithm', 'constraint-based: conditional independence '
            'tests.'),
         _m('TS-BOSS', 'BOSS, score-based (BIC): linear Gaussian data.')]),
    'L_iid_fci': _leaf(
        [_m('SVAR-FCI', 'FCI.'),
         _m('SVAR-RFCI', 'RFCI, faster.'),
         _m('LPCMCI', 'an FCI-type algorithm.')]),
    'L_iid_jci': _leaf([_m('J-PCMCI+', 'Joint Causal Inference with the PC '
                           'algorithm; one dataset per context.')]),
    'L_iid_ctx': _leaf(
        [_m('SAC-PCMCI+', '(Popescu et al., ICML 2026) on data without time '
            'order: the adaptive PC algorithm of Günther et al. (NeurIPS '
            '2024). One graph per context value; the context may be '
            'endogenous.')]),
    'L_iid_ctx_fci': _leaf(
        [_m('SVAR-FCI', 'FCI once per context value, with a mask that keeps '
            'one value (tab Data).', per_context=True),
         _m('LPCMCI', 'the same with an FCI-type algorithm.',
            per_context=True)],
        'Keeping only the samples of one value of an exogenous context '
        'creates no spurious dependencies (no selection bias); for an '
        'endogenous context it can.'),
    'L_none_iid_ctx': _none('The method for an endogenous context assumes no '
                            'hidden confounders. No method in tigramite '
                            'handles both (yet).'),
    'L_none_iid_jci': _none('J-PCMCI+ assumes no hidden confounders. No '
                            'method in tigramite handles differing datasets '
                            'and hidden confounders (yet). Outside tigramite: '
                            'e.g. Psi-FCI.'),
    # Causal effect estimation
    'L_wright': _leaf([_e("Wright's path method (linear)"),
                       _e('adjustment (linear regression)',
                          'optimal adjustment set.')]),
    'L_adj_nonlin': _leaf([_e('adjustment (nearest neighbours)',
                              'optimal adjustment set; other regressions with '
                              "'adjustment (other scikit-learn model)'.")]),
    'L_adj_hidden': _leaf(
        [_e('adjustment (linear regression)', 'estimates the effect if it '
            'is identifiable by adjustment; if not, the tab says so.')],
        'If not identifiable: front-door, do-calculus or instrumental '
        'variables, outside tigramite. For a graph from LPCMCI, SVAR-FCI or '
        'SVAR-RFCI (a PAG, a MAG after orienting the circle marks), the tab '
        'checks whether it is amenable.'),
    'L_none_med': _none('The mediation methods assume no hidden confounders. '
                        'No method in tigramite (yet).'),
    'L_wright_med': _leaf([_e("Wright's path method (linear)",
                              "effect: 'direct only'.", direct=True)]),
    'L_nde': _leaf([_e('natural direct effect (nonparametric mediation)')]),
}

#: What the discovery methods assume, for the path checks. A fact on a
#: path ('hidden', 'contemporaneous', 'stationary', 'multiple',
#: 'timeseries') must not contradict these.
ASSUMES = {
    'PCMCI+': {'hidden': False, 'stationary': True},
    'PCMCI': {'hidden': False, 'contemporaneous': False, 'stationary': True},
    'PC algorithm': {'hidden': False, 'stationary': True},
    'TS-BOSS': {'hidden': False, 'stationary': True},
    'LPCMCI': {'stationary': True},
    'SVAR-FCI': {'stationary': True},
    'SVAR-RFCI': {'stationary': True},
    'J-PCMCI+': {'hidden': False},
    'PAC-PCMCI+': {'hidden': False},
    'SAC-PCMCI+': {'hidden': False},
    'PCMCI-Omega': {'hidden': False, 'contemporaneous': False,
                    'timeseries': True},
    'Regime-PCMCI': {'hidden': False, 'contemporaneous': False,
                     'timeseries': True, 'multiple': False},
    'GLDF': {'hidden': False, 'timeseries': True, 'multiple': False},
}


def item_assumptions(item):
    """What a suggested method assumes, with its settings applied."""
    assumes = dict(ASSUMES.get(item.get('method'), {}))
    settings = item.get('settings') or {}
    if settings.get('per_context'):
        # Run once per context value: stationary within each.
        assumes.pop('stationary', None)
    if settings.get('gldf_method') == 'lpcmci':
        assumes.pop('hidden', None)
    return assumes


def paths(start='start'):
    """All paths through the tree.

    Returns
    -------
    paths : list of (list of (node key, answer label), leaf key, facts,
        settings)
        Facts and settings collected along the path.
    """
    found = []

    def walk(key, trail, facts, settings, seen):
        if key in LEAVES:
            leaf = LEAVES[key]
            if leaf['kind'] == 'step':
                if key in seen:
                    return
                walk(leaf['next'], [*trail, (key, 'continue')],
                     {**facts, **leaf.get('facts', {})}, settings,
                     seen | {key})
                return
            found.append((trail, key, facts, settings))
            return
        if key in seen:
            return
        for answer in NODES[key]['answers']:
            walk(answer['next'], [*trail, (key, answer['label'])],
                 {**facts, **answer.get('facts', {})},
                 {**settings, **answer.get('settings', {})}, seen | {key})

    walk(start, [], {}, {}, frozenset())
    return found


_FILL = {QUESTION: '#f6c27a', ASSUMPTION: '#d9c2ea', DATA: '#b9daf2',
         'methods': '#ffffff', 'none': '#f4b9b2', 'step': '#e8e8e8'}


def _leaf_label(key):
    leaf = LEAVES[key]
    if leaf['kind'] == 'step':
        return 'Remove drifts or use sliding windows'
    if leaf['kind'] == 'none':
        return 'No method in tigramite (yet)' if 'tigramite (yet)' in \
            leaf['text'] else 'Outside tigramite'
    names = []
    for item in leaf['items']:
        name = item.get('method') or item.get('estimator')
        if item['settings'].get('per_context'):
            name += ' per context'
        if item['settings'].get('gldf_method'):
            name += ' with LPCMCI'
        names.append(name)
    return '<br/>'.join(names)


def flowchart(start='d_ts', short=None):
    """The tree below ``start`` as a Mermaid flowchart (text).

    Parameters
    ----------
    start : str
        Key of the first node, e.g. 'd_ts' (causal discovery) or 'e_graph'
        (effect estimation).
    short : dict, optional
        Shorter labels of the questions.

    Returns
    -------
    text : str
    """
    short = short or {}
    lines, edges, seen, todo = ['flowchart TD'], [], set(), [start]
    while todo:
        key = todo.pop(0)
        if key in seen:
            continue
        seen.add(key)
        if key in NODES:
            node = NODES[key]
            lines.append('  %s["%s"]' % (key, short.get(key, node['text'])))
            for answer in node['answers']:
                edges.append('  %s -->|"%s"| %s'
                             % (key, answer['label'], answer['next']))
                todo.append(answer['next'])
        else:
            lines.append('  %s["%s"]' % (key, _leaf_label(key)))
            if LEAVES[key]['kind'] == 'step':
                edges.append('  %s -.->|"then"| %s'
                             % (key, LEAVES[key]['next']))
                todo.append(LEAVES[key]['next'])
    lines += edges
    for key in sorted(seen):
        kind = NODES[key]['kind'] if key in NODES else LEAVES[key]['kind']
        lines.append('  style %s fill:%s,stroke:#333,color:#111'
                     % (key, _FILL[kind]))
    return '\n'.join(lines)


__all__ = ['ASSUMES', 'CREDIT', 'LEAVES', 'NODES', 'flowchart',
           'item_assumptions', 'paths']
