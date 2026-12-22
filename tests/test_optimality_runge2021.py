"""Tests for CausalEffects.check_optimality and get_optimal_set.

Ground truth comes from J. Runge, "Necessary and sufficient graphical
conditions for optimal adjustment sets in causal graphical models with
hidden variables", NeurIPS 2021:

* the seven example graphs of Fig. 2 (A-G), with the O-set and the
  optimality verdict stated in Examples A-G and below Thm. 3, and the
  one-edge variants of Examples D, E and F discussed in the text;
* an independent numerical check: in a linear-Gaussian model the
  asymptotic variance of the OLS effect estimator with adjustment set Z is
  Var(Y | X, Z, S) / Var(X | Z, S) (Eq. 10). Bidirected edges are realised
  as latent common causes, so validity and variances are computed from the
  population covariance without using tigramite. An optimal set exists iff
  one valid set has minimal variance in every model consistent with the
  graph, and then it is the O-set (Thm. 3).
"""
import itertools

import numpy as np
import pytest

from tigramite.causal_effects import CausalEffects

# Edge types: '-->' directed a -> b, '<->' bidirected, '+->' both a -> b and
# a <-> b. (name, None, None) adds an isolated node.
# Each entry: (edges, conditioned S, optimal, O-set without S).
FIG2 = {
    'A': ([('S', 'X', '+->'), ('X', 'Y', '-->'), ('Y', 'Z1', '<->')],
          ['S'], True, {'Z1'}),
    'B': ([('X', 'M', '-->'), ('M', 'Y', '-->'), ('X', 'Y', '-->'),
           ('S', 'X', '-->'), ('S', 'Z11', '-->'), ('Z11', 'X', '-->'),
           ('Z11', 'Z2', '-->'), ('Z2', 'Y', '-->'), ('Z4', 'Y', '-->'),
           ('Z3', 'M', '-->'), ('Z1', 'X', '<->'), ('Z1', 'M', '-->'),
           ('Z1', 'Y', '-->'), ('Z1', 'Z5', '-->'), ('Z1', 'Z6', '-->'),
           ('M', 'Z10', '-->'), ('Z6', 'Z10', '-->'), ('Z7', 'Z6', '-->'),
           ('Z6', 'Z5', '<->'), ('Z8', 'Z5', '+->'), ('Z8', 'Z9', '<->'),
           ('Y', 'Z9', '-->'), ('Z5', 'Y', '<->'), ('Z12', None, None)],
          ['S'], True, {'Z1', 'Z2', 'Z3', 'Z4', 'Z5', 'Z6', 'Z7', 'Z8'}),
    'C': ([('Z4', 'Z3', '-->'), ('Z4', 'X', '-->'), ('Z3', 'Z2', '<->'),
           ('Z1', 'Z2', '<->'), ('Z1', 'X', '<->'), ('Z1', 'Y', '-->'),
           ('Z2', 'Y', '<->'), ('Z5', 'X', '-->'), ('Z5', 'Y', '<->'),
           ('X', 'Y', '-->')],
          [], True, {'Z1', 'Z5'}),
    'D': ([('Z1', 'Z2', '<->'), ('Z1', 'X', '<->'), ('Z2', 'Y', '<->'),
           ('X', 'Y', '-->')],
          [], True, {'Z2'}),
    'E': ([('Z1', 'Z2', '-->'), ('Z1', 'X', '-->'), ('Z2', 'Y', '<->'),
           ('X', 'Y', '-->')],
          [], False, {'Z1', 'Z2'}),
    'F': ([('X', 'Z1', '-->'), ('Z1', 'Z2', '-->'), ('Z2', 'Y', '<->'),
           ('X', 'Y', '-->')],
          [], False, set()),
    'G': ([('Z1', 'Z2', '-->'), ('Z1', 'X', '-->'), ('Z2', 'Y', '<->'),
           ('Z2', 'S', '-->'), ('X', 'Y', '-->')],
          ['S'], True, {'Z1', 'Z2'}),
}

# One-edge variants discussed in the text of Examples D, E and F.
VARIANTS = {
    # Ex. D: "If a link Y -> Z1 exists, then the only other valid set is
    # Z = {} and both terms are strictly zero" (still optimal).
    'D + Y->Z1': (FIG2['D'][0] + [('Y', 'Z1', '-->')], [], True, {'Z2'}),
    # Ex. E: "The graph stays non-optimal also with a link Z1 <-> Z2."
    'E + Z1<->Z2': ([('Z1', 'Z2', '+->'), ('Z1', 'X', '-->'),
                     ('Z2', 'Y', '<->'), ('X', 'Y', '-->')],
                    [], False, {'Z1', 'Z2'}),
    # Ex. F: "Also the same graph with the link Z1 <-> X is non-optimal."
    'F + Z1<->X': ([('X', 'Z1', '+->'), ('Z1', 'Z2', '-->'),
                    ('Z2', 'Y', '<->'), ('X', 'Y', '-->')],
                   [], False, set()),
    # Ex. F: "If, however, there is another link Z1 -> Y, then O = {} is
    # optimal (then Z1 is a mediator)."
    'F + Z1->Y': (FIG2['F'][0] + [('Z1', 'Y', '-->')], [], True, set()),
}

_REVERSE = {'-->': '<--', '<->': '<->', '+->': '<-+'}


def _build(edges):
    """ADMG graph array of shape (N, N) and node index from an edge list."""
    names = []
    for a, b, _ in edges:
        for v in (a, b):
            if v is not None and v not in names:
                names.append(v)
    idx = {v: k for k, v in enumerate(names)}
    graph = np.full((len(names), len(names)), '', dtype='<U3')
    for a, b, e in edges:
        if b is None:
            continue
        graph[idx[a], idx[b]] = e
        graph[idx[b], idx[a]] = _REVERSE[e]
    return graph, idx, names


def _causal_effects(edges, S):
    graph, idx, names = _build(edges)
    ce = CausalEffects(graph, graph_type='admg',
                       X=[(idx['X'], 0)], Y=[(idx['Y'], 0)],
                       S=[(idx[s], 0) for s in S] or None, verbosity=0)
    return ce, idx, names


def _oset_names(ce, names, S):
    oset = ce.get_optimal_set()
    assert oset is not False, "a valid adjustment set exists in all examples"
    return {names[v] for v, _ in oset} - set(S)


@pytest.mark.parametrize('panel', sorted(FIG2))
def test_fig2_check_optimality(panel):
    edges, S, optimal, _ = FIG2[panel]
    ce, _, _ = _causal_effects(edges, S)
    assert ce.check_optimality() is optimal


@pytest.mark.parametrize('panel', sorted(FIG2))
def test_fig2_optimal_set(panel):
    edges, S, _, oset = FIG2[panel]
    ce, _, names = _causal_effects(edges, S)
    assert _oset_names(ce, names, S) == oset


@pytest.mark.parametrize('variant', sorted(VARIANTS))
def test_text_variants(variant):
    edges, S, optimal, oset = VARIANTS[variant]
    ce, _, names = _causal_effects(edges, S)
    assert ce.check_optimality() is optimal
    assert _oset_names(ce, names, S) == oset


# Independent numerical check (linear-Gaussian models with latents) ##########

def _random_model(rng, n, directed, bidirected):
    """Population covariance of the observed nodes and their total-effect
    matrix for a random linear-Gaussian SCM; every bidirected edge is a latent
    root with edges into both endpoints. Coefficients are log-uniform over
    [0.01, 3] with random sign so that near-degenerate regimes are sampled."""
    m = n + len(bidirected)
    B = np.zeros((m, m))  # B[child, parent]

    def coeff():
        return rng.choice([-1., 1.]) * np.exp(rng.uniform(np.log(.01), np.log(3.)))

    for a, b in directed:
        B[b, a] = coeff()
    for k, (a, b) in enumerate(bidirected):
        B[a, n + k] = coeff()
        B[b, n + k] = coeff()
    inv = np.linalg.inv(np.eye(m) - B)
    noise = np.exp(rng.uniform(np.log(.05), np.log(5.), m))
    cov = inv @ np.diag(noise) @ inv.T
    return cov[:n, :n], inv[:n, :n]


def _cond_var(cov, a, cond):
    if not cond:
        return cov[a, a]
    c = list(cond)
    return cov[a, a] - cov[a, c] @ np.linalg.solve(cov[np.ix_(c, c)], cov[c, a])


def _numerical_truth(edges, S, n_models=60, seed=0):
    """Valid adjustment sets and their asymptotic variances, from the
    population covariance only. Returns (names, valid sets, variances[k][Z])."""
    _, idx, names = _build(edges)
    n = len(names)
    directed, bidirected = [], []
    for a, b, e in edges:
        if b is None:
            continue
        if e in ('-->', '+->'):
            directed.append((idx[a], idx[b]))
        if e in ('<->', '+->'):
            bidirected.append((idx[a], idx[b]))
    x, y = idx['X'], idx['Y']
    s = [idx[v] for v in S]
    candidates = [v for v in range(n) if v not in [x, y] + s]
    subsets = [frozenset(c) for r in range(len(candidates) + 1)
               for c in itertools.combinations(candidates, r)]
    rng = np.random.default_rng(seed)
    models = [_random_model(rng, n, directed, bidirected)
              for _ in range(n_models)]

    def ols_coef(cov, Z):
        reg = [x] + list(Z) + s
        return np.linalg.solve(cov[np.ix_(reg, reg)], cov[reg, y])[0]

    # S is never a descendant of X in these examples, so in a linear model the
    # conditional effect given S equals the total effect, and Z is valid iff
    # the OLS coefficient of X in Y ~ X + Z + S equals it.
    valid = [Z for Z in subsets
             if all(abs(ols_coef(cov, Z) - te[y, x]) <= 1e-7 * max(1., abs(te[y, x]))
                    for cov, te in models)]
    avar = [{Z: _cond_var(cov, y, [x] + list(Z) + s) / _cond_var(cov, x, list(Z) + s)
             for Z in valid} for cov, _ in models]
    return names, valid, avar


@pytest.mark.parametrize('case', sorted(FIG2) + sorted(VARIANTS))
def test_verdicts_against_asymptotic_variance(case):
    """The paper's verdicts (and hence check_optimality) agree with the
    asymptotic OLS variances: for optimal graphs the O-set has minimal
    variance in every sampled model; for non-optimal graphs no valid set
    is minimal in all sampled models."""
    edges, S, optimal, oset = FIG2[case] if case in FIG2 else VARIANTS[case]
    names, valid, avar = _numerical_truth(edges, S)
    oset_idx = frozenset(names.index(v) for v in oset)
    assert oset_idx in valid, "the O-set must be a valid adjustment set"

    def minimal_everywhere(Z):
        return all(av[Z] <= av[W] * (1 + 1e-9) + 1e-12
                   for av in avar for W in valid)

    if optimal:
        assert minimal_everywhere(oset_idx)
    else:
        assert not any(minimal_everywhere(Z) for Z in valid)


# Random ADMGs ################################################################

def _descendants(n, directed, sources):
    children = {v: [b for a, b in directed if a == v] for v in range(n)}
    seen, stack = set(sources), list(sources)
    while stack:
        for c in children[stack.pop()]:
            if c not in seen:
                seen.add(c)
                stack.append(c)
    return seen


def _random_case(index):
    """Deterministic random ADMG for test case ``index``: 4-6 observed nodes,
    acyclic directed part, random bidirected edges, a causal path X ~> Y, at
    least one valid adjustment set and, in about a third of the cases, one
    conditioned variable S that is not a descendant of X."""
    rng = np.random.default_rng(1000 + index)
    while True:
        n = int(rng.integers(4, 7))
        order = rng.permutation(n)
        p_dir, p_bi = rng.uniform(.3, .6), rng.uniform(.1, .4)
        directed = [(int(order[a]), int(order[b]))
                    for a, b in itertools.combinations(range(n), 2)
                    if rng.random() < p_dir]
        bidirected = [(a, b) for a, b in itertools.combinations(range(n), 2)
                      if rng.random() < p_bi]
        x, y = (int(v) for v in rng.choice(n, 2, replace=False))
        desc_x = _descendants(n, directed, [x])
        if y not in desc_x:
            continue
        s = []
        if rng.random() < 1. / 3.:
            options = [v for v in range(n) if v not in desc_x and v != y]
            if options:
                s = [int(rng.choice(options))]

        names = ['Z%d' % v for v in range(n)]
        names[x], names[y] = 'X', 'Y'
        if s:
            names[s[0]] = 'S'
        # directed edges that also carry a bidirected edge become '+->'
        both = {(a, b) for a, b in directed
                if (a, b) in bidirected or (b, a) in bidirected}
        edges = [(names[a], names[b], '+->' if (a, b) in both else '-->')
                 for a, b in directed]
        edges += [(names[a], names[b], '<->') for a, b in bidirected
                  if (a, b) not in both and (b, a) not in both]
        edges += [(v, None, None) for v in names]
        S = ['S'] if s else []
        if _numerical_truth(edges, S)[1]:
            return edges, S


# Most random ADMGs admit an optimal set (cf. the paper's numerical
# experiments), so the first cases are almost all optimal. These case
# indices were selected because the numerical ground truth (not
# check_optimality) finds no optimal set; 367 and 710 include a conditioned S.
_NON_OPTIMAL_CASES = [59, 168, 208, 367, 384, 405, 435, 450, 586, 710]
_RANDOM_CASES = list(range(30)) + _NON_OPTIMAL_CASES


def _minimal_sets(valid, avar):
    return [Z for Z in valid
            if all(av[Z] <= av[W] * (1 + 1e-9) + 1e-12
                   for av in avar for W in valid)]


@pytest.mark.parametrize('index', _NON_OPTIMAL_CASES)
def test_random_cases_cover_non_optimal_graphs(index):
    """Guard that the selected cases still exercise the non-optimal branch."""
    edges, S = _random_case(index)
    _, valid, avar = _numerical_truth(edges, S)
    assert not _minimal_sets(valid, avar)


@pytest.mark.parametrize('index', _RANDOM_CASES)
def test_random_admgs_against_asymptotic_variance(index):
    """check_optimality returns True iff some valid adjustment set has
    minimal asymptotic variance in every sampled linear-Gaussian model, and
    then the O-set is such a set."""
    edges, S = _random_case(index)
    names, valid, avar = _numerical_truth(edges, S)
    minimal = _minimal_sets(valid, avar)
    ce, _, _ = _causal_effects(edges, S)
    assert ce.check_optimality() is bool(minimal), edges
    if minimal:
        oset = frozenset(names.index(v) for v in _oset_names(ce, names, S))
        assert oset in minimal, edges
