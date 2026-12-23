"""RobustParCorr: normal scores from ranks / (n + 1)."""
import numpy as np

import tigramite.data_processing as pp
from tigramite.independence_tests.robust_parcorr import RobustParCorr


def test_normal_scores_are_symmetric_without_outlier():
    """With ranks / n the largest sample of every variable was mapped to
    norm.ppf(1 - 1e-5) = 4.27, far outside the other scores."""
    x = np.random.default_rng(0).standard_normal((3, 60))
    scores = RobustParCorr().trafo2normal(x)
    assert scores.shape == x.shape
    np.testing.assert_allclose(scores.max(axis=1), -scores.min(axis=1))
    assert scores.max() < 2.5
    # the order of the samples is kept
    np.testing.assert_array_equal(np.argsort(scores[0]), np.argsort(x[0]))
    # one-dimensional input and ties
    np.testing.assert_allclose(RobustParCorr().trafo2normal(x[0]), scores[0])
    tied = RobustParCorr().trafo2normal(np.array([1., 1., 2., 3.]))
    assert tied[0] == tied[1] < tied[2] < tied[3]


def test_level_with_common_conditions():
    """X and Y are independent given five variables that drive both. The
    outlier scores of the largest samples coincided in time and the test
    rejected true independences far too often."""
    rng = np.random.default_rng(3)
    T, k, repetitions = 60, 5, 300
    rejections = 0
    for _ in range(repetitions):
        z = rng.standard_normal((T, k))
        x = z.sum(axis=1) + rng.standard_normal(T)
        y = z.sum(axis=1) + rng.standard_normal(T)
        test = RobustParCorr()
        test.set_dataframe(pp.DataFrame(np.column_stack([x, y, z])))
        pval = test.run_test(X=[(0, 0)], Y=[(1, 0)],
                             Z=[(2 + i, 0) for i in range(k)])[1]
        rejections += pval <= 0.05
    assert rejections / repetitions < 0.2
