"""C-05 fixture helper module: numeric assertions living OUTSIDE the test file (not collected)."""
import numpy as np


def check_equal(got, want):
    assert np.array_equal(got, want)


def check_close(got, want):
    np.testing.assert_allclose(got, want, rtol=0, atol=0)
