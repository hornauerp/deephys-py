from pathlib import Path

import numpy as np
from scipy.io import loadmat

from deephys.features.common import colon

REF = loadmat(Path(__file__).parent / "data" / "colon_reference.mat", squeeze_me=True)


def test_colon_matches_matlab():
    n_mid = 0
    for a, s, b, ref in zip(REF["a"], REF["s"], REF["b"], REF["E"]):
        ref = np.atleast_1d(np.asarray(ref, dtype=float))
        v = colon(float(a), float(s), float(b))
        assert v.size == ref.size, (a, s, b)
        diff = np.flatnonzero(v != ref)
        if diff.size:
            # MATLAB's middle element of an even count can differ by one ulp
            n = v.size - 1
            assert n % 2 == 0 and diff.tolist() == [n // 2], (a, s, b, diff)
            assert abs(v[n // 2] - ref[n // 2]) <= np.spacing(ref[n // 2])
            n_mid += 1
    assert n_mid <= 0.1 * len(REF["a"])


def test_colon_edge_cases():
    assert colon(0.0, 0.1, -1.0).size == 0
    assert colon(0.0, 0.002, 30.002)[-1] == 30.002   # the stop itself, not 0 + n*step
    np.testing.assert_array_equal(colon(2.0, 1.0, 9.5), np.arange(2.0, 10.0))
