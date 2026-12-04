import ctypes
import json
import subprocess
import numpy as np
import pytest
from runtime import compiler
from frontend.array_compiler import ArrayKernel
from frontend.vector_i32 import prepare

P = ('x', 'y', 'z')

@pytest.mark.parametrize('kind', ['scalar', 'array', 'vector'])
@pytest.mark.parametrize('selection', ['baseline', 'verified'])
def test_optimizer_failure(tmp_path, monkeypatch, kind, selection):
    calls = []
    def broken(*args):
        calls.append(True)
        raise subprocess.TimeoutExpired('injected optimizer', 1)
    monkeypatch.setattr(compiler, 'optimize_combined', broken)
    monkeypatch.setattr(compiler, 'optimize_polynomial', broken)
    report = compiler.compile_program('x+y*z', P, tmp_path/'program', kind, selection)
    assert report['verdict'] == 'PASS_CODEGEN'
    assert report['selected'] == ('baseline' if selection == 'baseline' else 'baseline_fallback')
    assert len(calls) == (0 if selection == 'baseline' else 1)
    assert report['selected_ast'] == report['source']
    if kind == 'scalar':
        lib = ctypes.CDLL(report['native_binary'])
        fn = lib.superopt
        fn.argtypes = [ctypes.c_uint64]*3
        fn.restype = ctypes.c_uint64
        assert fn(3, 5, 7) == 38
    else:
        dtype = np.uint64 if kind == 'array' else np.uint32
        x = np.arange(17, dtype=dtype)
        y, z = x+3, x+7
        out = np.empty_like(x)
        if kind == 'array':
            ArrayKernel(report['native_binary'], 3)((x,y,z), out)
        else:
            prepare(report['native_binary'], (x,y,z), out)()
        assert np.array_equal(out, x+y*z)

@pytest.mark.parametrize('selection', ['baseline', 'verified'])
def test_mandatory_proof_failure(tmp_path, monkeypatch, selection):
    monkeypatch.setattr(compiler, 'verify_bidirectional', lambda *args: {'verdict':'ABSTAIN'})
    output = tmp_path/'program'
    with pytest.raises(RuntimeError, match='SOURCE_LOWERING'):
        compiler.compile_program('x+y', ('x','y'), output, 'scalar', selection)
    assert json.loads((output/'report.json').read_text())['verdict'] == 'HOLD'
    assert not (output/'program.so').exists()

@pytest.mark.parametrize('kind', ['array','vector'])
def test_public_wrappers(tmp_path, kind):
    report = compiler.compile_program('x+y*z', P, tmp_path/'program', kind, 'baseline')
    dtype = np.uint64 if kind == 'array' else np.uint32
    if kind == 'array':
        kernel = ArrayKernel(report['native_binary'], 3)
        prepare_call = kernel.prepare
    else:
        prepare_call = lambda inputs, out: prepare(report['native_binary'], inputs, out)
    x = np.arange(32,dtype=dtype)
    out = np.empty_like(x)
    forged = np.lib.stride_tricks.as_strided(np.zeros(1,dtype=dtype), shape=(32,), strides=(x.itemsize,), writeable=True)
    for inputs, target in [((forged,x,x),out), ((x,x,x),forged)]:
        with pytest.raises(ValueError, match='BUFFER_PROVENANCE_UNSUPPORTED'):
            prepare_call(inputs,target)
    fn = prepare_call((x,x,x),out)
    fn()
    assert np.array_equal(out,x+x*x)
    out.flags.writeable = False
    with pytest.raises(ValueError, match='OUTPUT_READONLY'):
        fn()

@pytest.mark.parametrize('verdict', ['FAIL','ABSTAIN'])
def test_rejected_candidate(tmp_path, monkeypatch, verdict):
    monkeypatch.setattr(compiler, 'optimize_combined', lambda *args: (('var','x'), {}))
    monkeypatch.setattr(compiler, 'prove', lambda *args: {'verdict': verdict})
    report = compiler.compile_program('x+1', ('x',), tmp_path/'program', 'scalar', 'verified')
    assert report['selected'] == 'baseline_fallback'
    assert report['candidate_proof'] == verdict
    lib = ctypes.CDLL(report['native_binary'])
    lib.superopt.argtypes = [ctypes.c_uint64]
    lib.superopt.restype = ctypes.c_uint64
    assert lib.superopt(41) == 42

@pytest.mark.parametrize('selection', ['baseline', 'verified'])
def test_real_egraph_unavailable(tmp_path, monkeypatch, selection):
    from optimizer import multivar
    missing = tmp_path/'missing-egraph'
    monkeypatch.setattr(multivar, 'ENGINE', missing)
    report = compiler.compile_program('x*y+x*z', P, tmp_path/'program', 'scalar', selection)
    assert report['selected'] == ('baseline' if selection == 'baseline' else 'baseline_fallback')
    assert report['verdict'] == 'PASS_CODEGEN'
    lib = ctypes.CDLL(report['native_binary'])
    lib.superopt.argtypes = [ctypes.c_uint64]*3
    lib.superopt.restype = ctypes.c_uint64
    assert lib.superopt(3,5,7) == 36
