import ctypes, numpy as np, os
D = os.path.dirname(os.path.abspath(__file__))
def test_python_c_python_native():
    outer = ctypes.CDLL(os.path.join(D, "libouter.so")); inner = ctypes.CDLL(os.path.join(D, "libinner.so"))
    a = np.zeros(8)
    CB = ctypes.CFUNCTYPE(None)
    def cb():
        inner.inner_add(a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 8)
    c = CB(cb)
    outer.outer_call(c)
    assert (a == 1).all()
