"""C-05 F11 fixtures (not collected by `pytest tests`; run by the witness harness).
Same k_vadd as wf_causal; the difference is WHERE and ON WHAT the numeric check is made.
NOT evidence of production-kernel execution."""
import numpy as np

from wf_causal import A, B, _run
from wf_f11_helpers import check_close, check_equal


def test_helper_equal():                 # numeric assert in another file -> M=PASS
    check_equal(_run("k_vadd", A, B), A + B)


def test_helper_testing_assert():        # np.testing in another file -> M=PASS
    check_close(_run("k_vadd", A, B), A + B)


def test_unrelated_numeric():            # failing numeric check is on an array not linked to the output
    c = _run("k_vadd", A, B)
    flag = np.array([int(c.tolist() == (A + B).tolist())])
    assert np.array_equal(flag, np.array([1]))


def test_copy_compare():                 # comparison on a COPY of the output: link not provable -> NOT_TESTED
    c = _run("k_vadd", A, B)
    assert np.array_equal(c.astype(np.int64), (A + B).astype(np.int64))
