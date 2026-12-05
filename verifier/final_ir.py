"""Validate the exact optimized scalar LLVM module before backend codegen."""
import hashlib
import json
import re
from pathlib import Path


def compile_verified_scalar(ir_path, output, run, verify):
    ir_path, output = Path(ir_path), Path(output)
    final = output.parent/"final-optimized.ll"
    obj = output.parent/"final-optimized.o"
    run(["clang-22", "-target", "x86_64-pc-linux-gnu", "-march=tigerlake",
         "-O3", "-S", "-emit-llvm", ir_path, "-o", final])
    run(["opt-22", "-passes=verify", "-disable-output", final])
    raw = final.read_bytes()
    reference = ir_path.read_text()
    # Clang materializes a data layout on the optimized module. For this
    # pointer-free scalar route pin the same declared layout in the reference.
    layout = re.findall(r'^target datalayout = "[^"]+"$', raw.decode(), re.M)
    if len(layout) == 1 and not re.search(r"^target datalayout =", reference, re.M):
        reference = layout[0] + "\n" + reference
    report = verify(reference, raw.decode(), output.parent/"final-llvm-proof")
    report["optimized_ir_sha256"] = hashlib.sha256(raw).hexdigest()
    report["scope"] = "scalar LLVM optimized module; backend machine code not formally verified"
    (output.parent/"final-llvm-proof.json").write_text(json.dumps(report,indent=2)+"\n")
    if report.get("verdict") != "PASS":
        raise RuntimeError("FINAL_LLVM_PROOF_NOT_ESTABLISHED")
    if final.read_bytes() != raw:
        raise RuntimeError("FINAL_LLVM_IR_CHANGED")
    # Feed the identical proven module to the backend, not a second Clang IR optimization pipeline.
    run(["llc-22", "-O3", "-mcpu=tigerlake", "-relocation-model=pic",
         "-filetype=obj", final, "-o", obj])
    run(["clang-22", "-shared", obj, "-o", output])
    return output


def compile_optimized_kernel(ir_path, output, run, flags):
    """Materialize final loop IR, structurally verify it and compile that artifact.

    LLVM verifier is not a semantic equivalence proof for arbitrary loops.
    """
    ir_path, output = Path(ir_path), Path(output)
    final = output.parent/"optimized.ll"
    obj = output.parent/"optimized.o"
    run(["clang-22", "-target", "x86_64-pc-linux-gnu", *flags,
         "-S", "-emit-llvm", ir_path, "-o", final])
    run(["opt-22", "-passes=verify", "-disable-output", final])
    report = {"llvm_verifier":"PASS", "semantic_translation":"NOT_PROVEN",
              "optimized_ir_sha256":hashlib.sha256(final.read_bytes()).hexdigest()}
    (output.parent/"final-loop-ir.json").write_text(json.dumps(report,indent=2)+"\n")
    run(["llc-22", "-O3", "-mcpu=tigerlake", "-relocation-model=pic",
         "-filetype=obj", final, "-o", obj])
    run(["clang-22", "-shared", obj, "-o", output])
    return output
