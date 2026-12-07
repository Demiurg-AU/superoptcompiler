"""Describe the existing scalar / MLIR C interface; never invent a second kernel ABI.

Reports and expected digests are trusted local build inputs, not signatures.
"""
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from runtime.cpu_contract import CPU_PROFILE, REQUIRED_FLAGS, require_cpu
from runtime.verified_library import load_verified, F_ADD_SEALS, REQUIRED_SEALS

ABI_VERSION = 1

def exports(raw):
    fd = os.memfd_create('superopt-export-audit', os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        with os.fdopen(os.dup(fd), 'wb') as f: f.write(raw)
        fcntl.fcntl(fd, F_ADD_SEALS, REQUIRED_SEALS)
        p = subprocess.run(['nm','-D','--defined-only',f'/proc/self/fd/{fd}'],
                           pass_fds=(fd,),capture_output=True,text=True,check=True)
        return p.stdout, {line.split()[-1] for line in p.stdout.splitlines() if line.split()}
    finally: os.close(fd)

def generate(report, directory):
    """Generate kernel.h and kernel.abi.json only after checking proof and exports."""
    directory = Path(directory)
    if report.get('verdict') != 'PASS_CODEGEN': raise ValueError('ABI_UNVERIFIED_REPORT')
    params = report.get('parameters', ())
    if not 1 <= len(params) <= 8: raise ValueError('ABI_PARAMETER_COUNT')
    kind = report.get('kind')
    if kind not in ('scalar','array','vector'): raise ValueError('ABI_UNSUPPORTED_KIND')
    native = Path(report['native_binary'])
    raw = native.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != report['native_sha256']: raise ValueError('BACKEND_INTEGRITY_FAILURE')
    scalar = kind == 'scalar'
    proof = report.get('final_llvm_proof' if scalar else 'final_loop_ir', {})
    if scalar and proof.get('verdict') != 'PASS': raise ValueError('ABI_PROOF_REQUIRED')
    if not scalar and (report.get('loop_contract',{}).get('verdict') != 'PASS' or proof.get('llvm_verifier') != 'PASS'):
        raise ValueError('ABI_LOOP_CONTRACT_REQUIRED')
    ir = native.parent/('final-optimized.ll' if scalar else 'optimized.ll')
    ir_bytes = ir.read_bytes()
    if hashlib.sha256(ir_bytes).hexdigest() != proof.get('optimized_ir_sha256'):
        raise ValueError('ABI_IR_INTEGRITY_FAILURE')
    symbol = 'superopt' if scalar else '_mlir_ciface_kernel'
    match = re.search(r'^define\s+(?:noundef\s+)?(i64|void)\s+@'+symbol+r'\((.*)\)[^{]*\{' ,ir_bytes.decode(),re.M)
    expected = 'i64' if scalar else 'ptr'
    arguments = match[2].split(',') if match else []
    if not match or match[1] != ('i64' if scalar else 'void') or len(arguments) != len(params)+(not scalar) or any(not re.match(r'\s*'+expected+r'\b',a) for a in arguments):
        raise ValueError('ABI_IR_SIGNATURE_MISMATCH')
    export_log, symbols = exports(raw)
    if symbol not in symbols: raise ValueError('ABI_EXPORT_MISSING')
    width = 32 if kind == 'vector' else 64
    typ = 'uint64_t' if scalar else f'superopt_memref_u{width} *'
    ret = 'uint64_t' if scalar else 'void'
    args = ', '.join(f'{typ} arg{i}' for i in range(len(arguments)))
    memory = {'ownership':'caller retains all buffers; kernel allocates/frees nothing',
              'buffers':[] if scalar else {'element_bits':width,'alignment_bytes':width//8,
              'rank':1,'offset':0,'stride':1,'equal_length':True,'length_max':((1<<63)-1)//(width//8),
              'size_bytes':'length * element_bytes within caller-owned allocation',
              'output':'writable and disjoint from all inputs','inputs_may_alias':True,
              'concurrency':'no resize, mutation, metadata changes during execution'}}
    contract = {'abi_version':ABI_VERSION,'kind':kind,'symbol':symbol,'return_type':ret,
        'argument_types':[typ]*len(arguments),'parameters':list(params),'native_sha256':digest,
        'exported_symbols':sorted(symbols),'cpu_profile':CPU_PROFILE,'required_flags':sorted(REQUIRED_FLAGS),
        'integer_semantics':f'modulo 2^{width}', 'input_constraints':f'all uint{width} bit patterns; '+('no buffers' if scalar else 'see memory contract'),
        'memory':memory,'kernel_error_codes':'none; preconditions must be checked before invoking kernel',
        'formal_scope':report.get('formal_scope'),'machine_code_proof':'NOT_IMPLEMENTED',
        'trust':'trusted local report and expected digest; SHA256 is not authentication'}
    header='/* Generated from verified contract; do not edit. See kernel.abi.json. */\n#ifndef SUPEROPT_KERNEL_H\n#define SUPEROPT_KERNEL_H\n#include <stdint.h>\n'
    header+=f'#define SUPEROPT_KERNEL_ARGUMENT_COUNT {len(arguments)}\n#define SUPEROPT_KERNEL_ABI_VERSION {ABI_VERSION}\n#define SUPEROPT_KERNEL_SHA256 "{digest}"\n'
    header+=f'/* CPU: {CPU_PROFILE}. Requires all flags in kernel.abi.json.\n * Unsigned modular arithmetic; no kernel error return.\n * Caller owns memory; no allocation or deallocation.\n'
    if not scalar:
        header+=f' * Buffers: rank 1, uint{width}, {width//8}-byte alignment, offset 0, stride 1.\n * Equal lengths <= {memory["buffers"]["length_max"]}; allocation >= length*{width//8} bytes.\n * Writable output disjoint from inputs; no concurrent mutation or resize.\n'
    header+=' */\n#ifdef __cplusplus\nextern "C" {\n#endif\n'
    if not scalar:
        header+=f'typedef struct {{ uint{width}_t *allocated, *aligned; int64_t offset, sizes[1], strides[1]; }} superopt_memref_u{width};\n'
    header+=ret+' '+symbol+'('+args+');\ntypedef '+ret+' (*superopt_kernel_fn)('+args+');\n#ifdef __cplusplus\n}\n#endif\n#endif\n'
    (directory/'kernel.h').write_text(header)
    (directory/'kernel.abi.json').write_text(json.dumps(contract,indent=2)+'\n')
    (directory/'EXPORT_SYMBOLS.log').write_text(export_log)
    return contract

def open_scalar(path, digest, arity, abi_version):
    """Adapter entry: arity and digest must come from the trusted generated header."""
    if abi_version != ABI_VERSION: raise ValueError('ABI_INCOMPATIBLE')
    if type(arity) is not int or not 1 <= arity <= 8: raise ValueError('ABI_PARAMETER_COUNT')
    require_cpu()
    library = load_verified(path, digest)
    fn = library.superopt
    # A new callable per open avoids changing a cached library's shared argtypes.
    address = ctypes.cast(fn, ctypes.c_void_p).value
    return ctypes.CFUNCTYPE(ctypes.c_uint64, *([ctypes.c_uint64]*arity))(address)

def call_scalar(fn, values):
    if len(values) != len(fn.argtypes) or any(type(v) is not int or not 0 <= v < 1<<64 for v in values):
        raise ValueError('INVALID_INPUT')
    return fn(*values)
