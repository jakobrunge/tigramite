"""Differential validation for vector_vars support in OracleCI.

Strategy
--------
Define a *micro* SCM (the links given to OracleCI). Define a vector_vars
mapping that groups micro variables into *macro* variables. Then for many
random macro-level (X, Y, Z) queries:

  * "macro" path: build OracleCI on the micro links, set a dataframe carrying
    vector_vars, and call run_test with MACRO indices. OracleCI must expand
    these to micro nodes internally and run micro d-separation.

  * "independent oracle" path: expand the same macro query to micro nodes BY
    HAND using the vector_vars convention (lag offsets add), then query a
    SEPARATE OracleCI built directly on the micro links (no dataframe, no
    vectorization) using those micro nodes.

These two verdicts must agree on every query. The independent oracle never
touches the new code path, so agreement validates the plumbing.
"""
import numpy as np
import itertools
from tigramite.independence_tests.oracle_conditional_independence import OracleCI
from tigramite.data_processing import DataFrame


def lin(x):
    return x


def expand_by_hand(nodes, vector_vars):
    """Reproduce data_processing.vectorize: (var,lag) -> (vv, vl+lag)."""
    out = []
    for (var, lag) in nodes:
        for (vv, vl) in vector_vars[var]:
            out.append((vv, vl + lag))
    # dedup preserving order
    seen = []
    for n in out:
        if n not in seen:
            seen.append(n)
    return seen


def run_case(links, vector_vars, n_micro, seed, n_queries=2000):
    rng = np.random.RandomState(seed)

    # Macro OracleCI: micro links + dataframe carrying vector_vars.
    macro_oracle = OracleCI(links=links, expand_vector_vars=True, verbosity=0)
    T = 200
    data = rng.randn(T, n_micro)
    df = DataFrame(data, vector_vars=vector_vars)
    macro_oracle.set_dataframe(df)

    # Independent micro oracle: built directly on the micro links, no df.
    micro_oracle = OracleCI(links=links, verbosity=0)

    macro_vars = sorted(vector_vars.keys())
    n_macro = len(macro_vars)

    mism = 0
    tested = 0
    for _ in range(n_queries):
        # Random macro query. Y must have a node at lag 0.
        ymv = rng.choice(macro_vars)
        Y = [(int(ymv), 0)]
        x_lag = int(rng.randint(0, 4))
        xmv = rng.choice(macro_vars)
        X = [(int(xmv), -x_lag)]
        nz = int(rng.randint(0, 3))
        Z = []
        for _z in range(nz):
            zmv = rng.choice(macro_vars)
            z_lag = int(rng.randint(0, 4))
            Z.append((int(zmv), -z_lag))

        # Independent oracle: expand by hand to micro, then micro d-sep.
        Xm = expand_by_hand(X, vector_vars)
        Ym = expand_by_hand(Y, vector_vars)
        Zm = expand_by_hand(Z, vector_vars)
        # Mirror construct_array cleaning: dedup + remove overlaps Z vs X,Y.
        Zm = [n for n in Zm if n not in Xm and n not in Ym]
        # Skip degenerate cases construct_array would reject (no lag-0 Y, or
        # X/Y overlap making the query trivial) to keep the comparison clean.
        if not any(n[1] == 0 for n in Ym):
            continue
        if set(Xm) & set(Ym):
            continue

        try:
            val_macro, _ = macro_oracle.run_test(X=X, Y=Y, Z=Z, tau_max=10)
        except ValueError:
            # construct_array rejected it (e.g. no valid samples); skip.
            continue

        val_micro, _ = micro_oracle.run_test(X=Xm, Y=Ym, Z=Zm, tau_max=10)

        tested += 1
        if val_macro != val_micro:
            mism += 1
            if mism <= 5:
                print("  MISMATCH X=%s Y=%s Z=%s | macro=%s micro=%s"
                      % (X, Y, Z, val_macro, val_micro))
                print("    micro Xm=%s Ym=%s Zm=%s" % (Xm, Ym, Zm))
    return tested, mism


def main():
    coeff = 0.3
    cases = []

    # Case A: pure lag-vectorization. Macro var groups a micro var over a
    # window of lags. 3 micro vars, each macro = [(v,0),(v,-1),(v,-2)].
    linksA = {
        0: [((0, -1), coeff, lin), ((1, -1), coeff, lin)],
        1: [((1, -1), coeff, lin), ((2, -1), coeff, lin)],
        2: [((2, -1), coeff, lin)],
    }
    vvA = {0: [(0, 0), (0, -1), (0, -2)],
           1: [(1, 0), (1, -1), (1, -2)],
           2: [(2, 0), (2, -1), (2, -2)]}
    cases.append(("A: lag-window vectorization", linksA, vvA, 3))

    # Case B: variable-dimension vectorization. 4 micro vars; macro 0 groups
    # micro {0,1} contemporaneously, macro 1 groups micro {2,3}.
    linksB = {
        0: [((0, -1), coeff, lin), ((2, -1), coeff, lin)],
        1: [((0, -1), coeff, lin), ((1, -1), coeff, lin)],
        2: [((2, -1), coeff, lin), ((3, -1), coeff, lin)],
        3: [((1, -1), coeff, lin), ((3, -1), coeff, lin)],
    }
    vvB = {0: [(0, 0), (1, 0)],
           1: [(2, 0), (3, 0)]}
    cases.append(("B: variable-dim vectorization", linksB, vvB, 4))

    # Case C: mixed var+lag vectorization. 4 micro vars; macro groups span
    # both variables and lags.
    linksC = {
        0: [((0, -1), coeff, lin), ((1, -2), coeff, lin)],
        1: [((1, -1), coeff, lin), ((2, -1), coeff, lin)],
        2: [((2, -1), coeff, lin), ((0, -1), coeff, lin)],
        3: [((3, -1), coeff, lin), ((2, -2), coeff, lin)],
    }
    vvC = {0: [(0, 0), (1, -1)],
           1: [(2, 0), (3, 0)],
           2: [(1, 0), (2, -1)]}
    cases.append(("C: mixed var+lag vectorization", linksC, vvC, 4))

    total_tested = 0
    total_mism = 0
    for name, links, vv, n_micro in cases:
        tested, mism = run_case(links, vv, n_micro, seed=hash(name) % 10000)
        print("%-34s tested=%5d  mismatches=%d" % (name, tested, mism))
        total_tested += tested
        total_mism += mism

    print("\nTOTAL tested=%d  mismatches=%d" % (total_tested, total_mism))
    assert total_mism == 0, "VECTOR_VARS ORACLE MISMATCH"
    print("PASS: macro OracleCI(vector_vars) == independent micro OracleCI")


if __name__ == "__main__":
    main()


def test_oracle_vector_vars_matches_micro():
    """Pytest entry point: macro OracleCI(expand_vector_vars) d-separation must
    match the independent hand-expanded micro OracleCI on all queries."""
    main()
