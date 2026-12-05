"""Conservative native buffer contract. No concurrent metadata mutation or resize."""
import numpy as np


def buffer_witness(array):
    if type(array) is not np.ndarray:
        raise ValueError('ARRAY_REQUIRED')
    if not array.flags.c_contiguous or not array.flags.aligned:
        raise ValueError('BUFFER_LAYOUT')
    root = array
    seen = set()
    while root.base is not None:
        if id(root) in seen or type(root.base) is not np.ndarray:
            raise ValueError('BUFFER_PROVENANCE_UNSUPPORTED')
        seen.add(id(root))
        root = root.base
    if not root.flags.owndata or not (root.flags.c_contiguous or root.flags.f_contiguous):
        raise ValueError('BUFFER_OWNER_UNVERIFIED')
    start, origin = int(array.ctypes.data), int(root.ctypes.data)
    if not origin <= start <= start + array.nbytes <= origin + root.nbytes:
        raise ValueError('BUFFER_OUT_OF_BOUNDS')
    return root, (id(root), origin, root.nbytes, start, array.nbytes,
                  array.shape, array.strides, array.dtype.str)


def validate_buffers(arrays, dtype):
    if not arrays or any(type(a) is not np.ndarray for a in arrays):
        raise ValueError('ARRAY_REQUIRED')
    for a in arrays:
        if a.dtype != np.dtype(dtype) or a.ndim != 1:
            raise ValueError('ARRAY_CONTRACT')
        if a.nbytes > (1 << 63)-1 or int(a.ctypes.data) + a.nbytes > (1 << 64):
            raise ValueError('BUFFER_ADDRESS_RANGE')
        if a.size != arrays[-1].size:
            raise ValueError('LENGTH_MISMATCH')
    if not arrays[-1].flags.writeable:
        raise ValueError('OUTPUT_READONLY')
    witnesses = tuple(buffer_witness(a) for a in arrays)
    if any(np.shares_memory(a, arrays[-1]) for a in arrays[:-1]):
        raise ValueError('OUTPUT_ALIAS')
    return witnesses


def revalidate_buffers(arrays, dtype, original):
    current = validate_buffers(arrays, dtype)
    if any(a[1] != b[1] for a, b in zip(original, current)):
        raise ValueError('BUFFER_CHANGED_AFTER_PREPARE')
