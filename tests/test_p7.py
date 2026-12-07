"""P7 public declarations and adapter must fail closed on contract violations."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import pytest
from runtime.abi import generate, open_scalar, call_scalar
from runtime.compiler import compile_program

@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    root=tmp_path_factory.mktemp('p7')
    report=compile_program('(x+y)*z',('x','y','z'),root/'kernel')
    return root,report

def test_contract_export_and_cpp(compiled):
    root,r=compiled
    c=r['abi_contract']
    assert c['symbol']=='superopt' and c['argument_types']==['uint64_t']*3
    assert c['native_sha256']==hashlib.sha256(Path(r['native_binary']).read_bytes()).hexdigest()
    src=root/'check.cpp'
    src.write_text('#include "kernel/kernel.h"\nstatic_assert(SUPEROPT_KERNEL_ARGUMENT_COUNT==3);\nint main(){return 0;}\n')
    subprocess.run(['clang++-22','-std=c++17','-Werror',str(src),'-o',str(root/'check')],check=True)
    subprocess.run([str(root/'check')],check=True)

def test_generator_refuses_unproven_or_changed_ir(compiled):
    root,r=compiled
    with pytest.raises(ValueError,match='ABI_UNVERIFIED_REPORT'): generate(dict(r,verdict='HOLD'),root)
    altered=dict(r,final_llvm_proof=dict(r['final_llvm_proof'],optimized_ir_sha256='0'*64))
    with pytest.raises(ValueError,match='ABI_IR_INTEGRITY_FAILURE'): generate(altered,root)
    with pytest.raises(ValueError,match='BACKEND_INTEGRITY_FAILURE'): generate(dict(r,native_sha256='0'*64),root)
    altered=dict(r,parameters=['x'])
    with pytest.raises(ValueError,match='ABI_IR_SIGNATURE_MISMATCH'): generate(altered,root)

def test_python_checked_scalar(compiled):
    root,r=compiled
    fn=open_scalar(r['native_binary'],r['native_sha256'],3,1)
    assert call_scalar(fn,[2**64-1,2,2**64-1])==2**64-1
    for values in ([],[1,2],[1,2,3,4],[-1,0,0],[2**64,0,0],[True,0,0]):
        with pytest.raises(ValueError,match='INVALID_INPUT'): call_scalar(fn,values)
    with pytest.raises(ValueError,match='ABI_INCOMPATIBLE'): open_scalar(r['native_binary'],r['native_sha256'],3,2)
    with patch('runtime.abi.require_cpu',side_effect=RuntimeError('CPU_COMPATIBILITY_HOLD:MISSING_ISA:avx512f')):
        with patch('runtime.abi.load_verified') as loader:
            with pytest.raises(RuntimeError,match='CPU_COMPATIBILITY_HOLD'): open_scalar(r['native_binary'],r['native_sha256'],3,1)
            loader.assert_not_called()

def test_adapter_failures_and_boundary(compiled):
    root,r=compiled
    # Build just the shared adapter; no Rust/Go dependency for regression.
    includes=subprocess.check_output(['python3-config','--includes'],text=True).split()
    libs=subprocess.check_output(['python3-config','--embed','--ldflags'],text=True).split()
    so=root/'adapter.so'
    subprocess.run(['clang-22','-shared','-fPIC','-O2',*includes,'-I'+str(root/'kernel'),'-Iruntime','runtime/interop.c',*libs,'-o',str(so)],check=True)
    lib=C.CDLL(str(so))
    lib.so_open.argtypes=[C.c_char_p,C.c_char_p,C.c_uint,C.POINTER(C.c_void_p)]
    lib.so_call.argtypes=[C.c_void_p,C.POINTER(C.c_uint64),C.c_size_t,C.POINTER(C.c_uint64)]
    lib.so_close.argtypes=[C.c_void_p]; lib.so_close.restype=None
    h=C.c_void_p(); path=r['native_binary'].encode(); sha=r['native_sha256'].encode()
    assert lib.so_open(path,sha,2,C.byref(h))==1 and not h
    assert lib.so_open(path,b'0'*64,1,C.byref(h))==3 and not h
    assert lib.so_open(None,sha,1,C.byref(h))==2
    corrupt=root/'bad.so'; raw=bytearray(Path(r['native_binary']).read_bytes()); raw[-1]^=1; corrupt.write_bytes(raw)
    assert lib.so_open(str(corrupt).encode(),sha,1,C.byref(h))==3 and not h
    with patch('runtime.abi.require_cpu',side_effect=RuntimeError('CPU_COMPATIBILITY_HOLD:MISSING_ISA:avx512f')):
        assert lib.so_open(path,sha,1,C.byref(h))==3 and not h
    assert lib.so_open(path,sha,1,C.byref(h))==0
    try:
        args=(C.c_uint64*3)(2**64-1,1,7); out=C.c_uint64(123)
        assert lib.so_call(h,args,2,C.byref(out))==2 and out.value==123
        assert lib.so_call(h,None,3,C.byref(out))==2
        assert lib.so_call(h,args,3,None)==2
        assert lib.so_call(h,args,3,C.byref(out))==0 and out.value==0
    finally: lib.so_close(h)
