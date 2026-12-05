"""Generate fresh current-revision kernels and run the existing sanitizer acceptance."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from runtime.compiler import compile_program

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ["EVIDENCE"]).resolve()
BASE = OUT/"current-kernels"
BASE.mkdir()
scalar = compile_program("x*y+x*z", ("x","y","z"), BASE/"scalar", "scalar", "verified")
if scalar["verdict"] != "PASS_CODEGEN" or scalar["final_llvm_proof"]["verdict"] != "PASS":
    raise RuntimeError("CURRENT_SCALAR_FINAL_PROOF_FAILED")
library = ctypes.CDLL(scalar["native_binary"])
function = library.superopt
function.argtypes = [ctypes.c_uint64]*3
function.restype = ctypes.c_uint64
for x in (0,1,2,2**63,2**64-1):
    for y in (0,3,2**64-1):
        for z in (0,7,2**64-1):
            if function(x,y,z) != (x*y+x*z) & ((1<<64)-1):
                raise RuntimeError("CURRENT_SCALAR_NATIVE_MISMATCH")
print("CURRENT_SCALAR_FINAL_PROOF_AND_NATIVE: PASS (45 inputs)")
bindings = {}
for kind, expression, relative in [
    ("array", "x+y*z", "native/optimized.ll"),
    ("vector", "x*y+x*z-(y+z)*(x-1)", "vector/optimized.ll"),
]:
    directory = BASE/kind
    report = compile_program(expression, ("x","y","z"), directory, kind, "verified")
    if report["verdict"] != "PASS_CODEGEN" or report["loop_contract"]["verdict"] != "PASS":
        raise RuntimeError("CURRENT_KERNEL_NOT_ACCEPTED:"+kind)
    if kind == "vector" and report["selected"] != "verified_candidate":
        raise RuntimeError("EXPLICIT_VECTOR_NOT_SELECTED")
    ir = directory/relative
    binary = Path(report["native_binary"])
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    if digest(ir) != report["final_loop_ir"]["optimized_ir_sha256"]:
        raise RuntimeError("FINAL_IR_HASH_MISMATCH")
    if digest(binary) != report["native_sha256"]:
        raise RuntimeError("CURRENT_BINARY_HASH_MISMATCH")
    bindings[kind] = {"verdict":"PASS", "source_ir":str(ir),
                      "source_ir_sha256":digest(ir), "original_binary_sha256":digest(binary)}
san = OUT/"sanitizers"
san.mkdir()
(san/"kernel-ir-binding.json").write_text(json.dumps(bindings,indent=2)+"\n")
subprocess.run([sys.executable, str(ROOT/"scripts/accept_v0165.py")],
               cwd=ROOT, env=dict(os.environ, EVIDENCE=str(san), BASELINE=str(BASE)), check=True)
print("CURRENT_KERNEL_SANITIZERS: PASS")
