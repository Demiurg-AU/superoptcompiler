"""ctypes adapter binding. Adapter is a trusted installed library, kernel isn't."""
import ctypes as C
import os
import sys
lib=C.CDLL(os.environ['SUPEROPT_ADAPTER'])
lib.so_open.argtypes=[C.c_char_p,C.c_char_p,C.c_uint,C.POINTER(C.c_void_p)]
lib.so_open.restype=C.c_int
lib.so_call.argtypes=[C.c_void_p,C.POINTER(C.c_uint64),C.c_size_t,C.POINTER(C.c_uint64)]
lib.so_call.restype=C.c_int
lib.so_close.argtypes=[C.c_void_p]
lib.so_close.restype=None
h=C.c_void_p()
code=lib.so_open(os.fsencode(sys.argv[1]),sys.argv[2].encode(),int(sys.argv[3]),C.byref(h))
if code: sys.exit(code)
try:
    for line in sys.stdin:
        try: values=[int(v) for v in line.split()]
        except ValueError: sys.exit(2)
        if len(values)!=3 or any(v<0 or v>=1<<64 for v in values): sys.exit(2)
        out=C.c_uint64()
        code=lib.so_call(h,(C.c_uint64*3)(*values),3,C.byref(out))
        if code: sys.exit(code)
        print(out.value)
finally: lib.so_close(h)
