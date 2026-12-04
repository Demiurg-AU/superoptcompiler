import numpy as np
import pytest
from frontend.buffer_contract import validate_buffers, revalidate_buffers

@pytest.mark.parametrize('dtype', [np.uint32, np.uint64])
@pytest.mark.parametrize('size', [0, 1, 17])
def test_owned_view(dtype, size):
    a = np.zeros(size + 2, dtype=dtype)[1:1+size]
    out = np.empty(size, dtype=dtype)
    w = validate_buffers((a, out), dtype)
    revalidate_buffers((a, out), dtype, w)

@pytest.mark.parametrize('dtype', [np.uint32, np.uint64])
@pytest.mark.parametrize('bad_output', [False, True])
def test_forged_extent(dtype, bad_output):
    owner = np.zeros(1, dtype=dtype)
    forged = np.lib.stride_tricks.as_strided(owner, shape=(32,), strides=(owner.itemsize,))
    good = np.zeros(32, dtype=dtype)
    with pytest.raises(ValueError, match='BUFFER_PROVENANCE_UNSUPPORTED'):
        validate_buffers((good, forged) if bad_output else (forged, good), dtype)

@pytest.mark.parametrize('dtype', [np.uint32, np.uint64])
def test_foreign(dtype):
    a = np.frombuffer(bytearray(32), dtype=dtype)
    with pytest.raises(ValueError, match='BUFFER_PROVENANCE_UNSUPPORTED'):
        validate_buffers((a, np.empty_like(a)), dtype)

@pytest.mark.parametrize('dtype', [np.uint32, np.uint64])
def test_changed_output(dtype):
    a, out = np.zeros(8, dtype=dtype), np.zeros(8, dtype=dtype)
    w = validate_buffers((a, out), dtype)
    out.flags.writeable = False
    with pytest.raises(ValueError, match='OUTPUT_READONLY'):
        revalidate_buffers((a, out), dtype, w)

@pytest.mark.parametrize('dtype', [np.uint32, np.uint64])
def test_changed_metadata(dtype):
    a, out = np.zeros(8, dtype=dtype), np.zeros(8, dtype=dtype)
    w = validate_buffers((a, out), dtype)
    a.shape = (2, 4)
    with pytest.raises(ValueError):
        revalidate_buffers((a, out), dtype, w)

def test_non_array_output():
    with pytest.raises(ValueError, match='ARRAY_REQUIRED'):
        validate_buffers((np.zeros(1, dtype=np.uint64), object()), np.uint64)

@pytest.mark.parametrize('dtype', [np.uint32, np.uint64])
def test_owner_shrunk_after_view(dtype):
    owner = np.zeros(32, dtype=dtype)
    view = owner[:]
    # Deliberately invalidate the view, without ever reading its data.
    owner.resize(1, refcheck=False)
    with pytest.raises(ValueError, match='BUFFER_OUT_OF_BOUNDS'):
        validate_buffers((view, np.zeros(32, dtype=dtype)), dtype)
