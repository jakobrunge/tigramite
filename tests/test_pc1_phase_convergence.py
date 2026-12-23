"""Regression test for the PC1 (run_pc1_phase) convergence fix.

Before the fix, run_pc1_phase declared convergence as soon as
``len(parents) - 1 < conds_dim`` held at the start of a sweep, even if the
*previous* sweep had removed parents. A candidate parent that had only been
tested conditional on a since-removed candidate then survived untested
against the remaining (true) parents, i.e. a spurious parent could be
retained.

The construction here (with an exact OracleCI, so no sampling noise) is the
contemporaneous chain at lag 1

    X0(t-1) -> X1(t-1) -> X2(t-1) -> Y(t)          (Y = variable 3)

with ``max_combinations=1`` and tau_min = tau_max = 1. For Y the candidate
parents in initial (tie-stable) order are X0, X1, X2, Y(t-1). Sweep 0 removes
Y(t-1). Sweep 1 (conds_dim=1) conditions each candidate on the strongest
other candidate: X0 is tested given X1 and removed, X1 is tested given X0
(still dependent), X2 is tested given X0 (dependent). Two candidates remain,
so ``len(parents) - 1 = 1 < 2 = conds_dim`` and the old code stopped, keeping
the spurious parent X1. The fixed loop re-sweeps at conds_dim = 1 after a
removal sweep, tests X1 given X2 and removes it.
"""
import numpy as np
import pytest

from tigramite.pcmci import PCMCI
from tigramite.independence_tests.oracle_conditional_independence import OracleCI
import tigramite.data_processing as pp


def _lin(x):
    return x


_LINKS = {
    0: [],
    1: [((0, 0), 1.0, _lin)],
    2: [((1, 0), 1.0, _lin)],
    3: [((2, -1), 1.0, _lin)],
}


@pytest.fixture()
def pcmci_oracle():
    T = 50
    dataframe = pp.DataFrame(np.zeros((T, 4)))
    return PCMCI(dataframe=dataframe,
                 cond_ind_test=OracleCI(links=_LINKS, tau_max=1),
                 verbosity=0)


def test_pc1_phase_removes_spurious_parent_after_removal_sweep(pcmci_oracle):
    results = pcmci_oracle.run_pc1_phase(tau_min=1, tau_max=1, pc_alpha=0.05,
                                         max_combinations=1)
    parents_y = results[3]
    assert parents_y == [(2, -1)], parents_y


def test_pc1_phase_true_parents_all_variables(pcmci_oracle):
    """With the oracle, the lagged parent sets (run_pc1_phase returns the
    parents dict directly) of every variable must be
    exactly the true lagged parents (contemporaneous links are not part of
    the PC1 output for tau_min=1)."""
    results = pcmci_oracle.run_pc1_phase(tau_min=1, tau_max=1, pc_alpha=0.05,
                                         max_combinations=1)
    assert results[0] == []
    assert results[1] == []
    assert results[2] == []
    assert results[3] == [(2, -1)]
