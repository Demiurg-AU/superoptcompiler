import ctypes
import pathlib

import numpy as np

from frontend.buffer_contract import validate_buffers, revalidate_buffers
from runtime.cpu_contract import require_cpu
import z3

from frontend.multivar import run
from optimizer.polynomial import variables_used

MASK = (1 << 32)-1

MEMREF = "memref<?xi32>"

OPS = {
    "add":"arith.addi",
    "sub":"arith.subi",
    "mul":"arith.muli",
    "and":"arith.andi",
    "or":"arith.ori",
    "xor":"arith.xori",
}


def prove_bounds():

    n,q,r,k,lane,j = z3.Ints(
        "n q r k lane j"
    )

    assumptions = [
        n >= 0,
        n <= (1 << 61)-1,
        q >= 0,
        n == 8*q+r,
        r >= 0,
        r < 8,
    ]

    checks = [
        (
            "vector_bounds",
            [
                k >= 0,
                k < q,
                lane >= 0,
                lane < 8,
                z3.Or(
                    8*k+lane < 0,
                    8*k+lane >= n,
                ),
            ],
        ),
        (
            "tail_bounds",
            [
                j >= 8*q,
                j < n,
                z3.Or(j < 0,j >= n),
            ],
        ),
        (
            "partition_coverage",
            [
                j >= 0,
                j < n,
                z3.Not(
                    z3.Or(
                        z3.And(
                            j >= 0,
                            j < 8*q,
                        ),
                        z3.And(
                            j >= 8*q,
                            j < n,
                        ),
                    )
                ),
            ],
        ),
        (
            "partition_overlap",
            [
                j < 8*q,
                j >= 8*q,
            ],
        ),
        (
            "tail_size",
            [
                z3.Or(
                    n-8*q < 0,
                    n-8*q >= 8,
                )
            ],
        ),
        (
            "vector_index_overflow",
            [
                k >= 0,
                k < q,
                lane >= 0,
                lane < 8,
                8*k+lane >= (1 << 63),
            ],
        ),
    ]

    results = {}

    for name,constraints in checks:

        solver = z3.Solver()

        solver.set(timeout=5000)

        solver.add(
            *assumptions,
            *constraints,
        )

        results[name] = (
            "PASS"
            if solver.check() == z3.unsat
            else "NOT_PROVEN"
        )

    return results


def emit(node,parameters,vector=True):

    used = variables_used(node)

    arguments = [
        f"%{name}: {MEMREF}"
        for name in parameters
    ]

    arguments.append(f"%out: {MEMREF}")

    lines = [
        "module {",
        "  func.func @kernel("
        + ", ".join(arguments)
        + ") attributes {llvm.emit_c_interface} {",
        "    %zero = arith.constant 0 : index",
        "    %one = arith.constant 1 : index",
        "    %eight = arith.constant 8 : index",
        "    %pad = arith.constant 0 : i32",
        f"    %n = memref.dim %out, %zero : {MEMREF}",
    ]

    if vector:

        lines.extend([
            "    %rem = arith.remui %n, %eight : index",
            "    %end = arith.subi %n, %rem : index",
        ])

    def loop(vectorized):

        prefix = "v" if vectorized else "s"

        typ = (
            "vector<8xi32>"
            if vectorized else "i32"
        )

        if vectorized:

            lines.append(
                "    scf.for %i = %zero "
                "to %end step %eight {"
            )

        else:

            start = (
                "%end" if vector
                else "%zero"
            )

            lines.append(
                f"    scf.for %i = {start} "
                "to %n step %one {"
            )

        values = {}

        for index,name in enumerate(parameters):

            if name not in used:
                continue

            reg = f"%{prefix}input{index}"

            if vectorized:

                lines.append(
                    f"      {reg} = "
                    f"vector.transfer_read "
                    f"%{name}[%i], %pad "
                    "{in_bounds = [true]} "
                    f": {MEMREF}, {typ}"
                )

            else:

                lines.append(
                    f"      {reg} = "
                    f"memref.load %{name}[%i] "
                    f": {MEMREF}"
                )

            values[name] = reg

        cache = {}

        def lower(value):

            if value in cache:
                return cache[value]

            op = value[0]

            if op == "var":
                return values[value[1]]

            if op == "const":

                number = value[1] & MASK

                if number >= 1 << 31:
                    number -= 1 << 32

                literal = (
                    f"dense<{number}>"
                    if vectorized
                    else str(number)
                )

                instruction = (
                    f"arith.constant "
                    f"{literal} : {typ}"
                )

            else:

                a = lower(value[1])
                b = lower(value[2])

                instruction = (
                    f"{OPS[op]} "
                    f"{a}, {b} : {typ}"
                )

            reg = (
                f"%{prefix}{len(cache)}"
            )

            lines.append(
                f"      {reg} = {instruction}"
            )

            cache[value] = reg

            return reg

        result = lower(node)

        if vectorized:

            lines.append(
                "      vector.transfer_write "
                f"{result}, %out[%i] "
                "{in_bounds = [true]} "
                f": {typ}, {MEMREF}"
            )

        else:

            lines.append(
                f"      memref.store "
                f"{result}, %out[%i] "
                f": {MEMREF}"
            )

        lines.append("    }")

    if vector:
        loop(True)

    loop(False)

    lines.extend([
        "    return",
        "  }",
        "}",
    ])

    return "\n".join(lines)+"\n"


def compile_kernel(
    node,parameters,directory,vector=True
):

    require_cpu()

    directory = pathlib.Path(directory)

    directory.mkdir(
        parents=True,exist_ok=True
    )

    source = directory/"source.mlir"
    lowered = directory/"lowered.mlir"
    llvm = directory/"kernel.ll"
    native = directory/"kernel.so"

    source.write_text(
        emit(node,parameters,vector)
    )

    from verifier.loop_contract import certify
    certify(source, 4, 8 if vector else 1, tuple(parameters))

    run([
        "mlir-opt-22",
        source,
        "--canonicalize",
        "--cse",
        "--convert-vector-to-scf",
        "--convert-scf-to-cf",
        "--convert-vector-to-llvm",
        "--convert-arith-to-llvm",
        "--finalize-memref-to-llvm",
        "--convert-func-to-llvm",
        "--convert-cf-to-llvm",
        "--reconcile-unrealized-casts",
        "-o",lowered,
    ])

    run([
        "mlir-translate-22",
        "--mlir-to-llvmir",
        lowered,
        "-o",llvm,
    ])

    run([
        "opt-22",
        "-passes=verify",
        "-disable-output",
        llvm,
    ])

    from verifier.final_ir import compile_optimized_kernel
    compile_optimized_kernel(llvm, native, run, ["-O3", "-march=tigerlake"])

    assembly = run([
        "llvm-objdump-22",
        "--disassemble",
        native,
    ])

    (directory/"kernel.asm").write_text(
        assembly
    )

    return native


PTR = ctypes.POINTER(ctypes.c_uint32)


class Descriptor(ctypes.Structure):

    _fields_ = [
        ("allocated",PTR),
        ("aligned",PTR),
        ("offset",ctypes.c_int64),
        ("sizes",ctypes.c_int64*1),
        ("strides",ctypes.c_int64*1),
    ]


def prepare(path,inputs,output,*,expected_sha256=None):

    require_cpu()

    arrays = tuple(inputs)+(output,)

    if len(arrays) != 4:
        raise ValueError("ARRAY_COUNT")

    witnesses = validate_buffers(arrays, "uint32")

    descriptors = []

    for array in arrays:

        ptr = array.ctypes.data_as(PTR)

        descriptors.append(
            Descriptor(
                ptr,ptr,0,
                (ctypes.c_int64*1)(len(array)),
                (ctypes.c_int64*1)(1),
            )
        )

    if expected_sha256 is None:
        library = ctypes.CDLL(str(pathlib.Path(path).resolve()))
    else:
        from runtime.verified_library import load_verified
        library = load_verified(path, expected_sha256)

    function = library._mlir_ciface_kernel

    function.argtypes = [
        ctypes.POINTER(Descriptor)
    ]*len(arrays)

    function.restype = None

    arguments = [
        ctypes.byref(d)
        for d in descriptors
    ]

    def invoke():

        keepalive = (
            library,arrays,descriptors
        )

        revalidate_buffers(arrays, "uint32", witnesses)
        function(*arguments)

    return invoke


def build_verified_vector_pair(source, parameters, directory):
    """Superoptimize loop body via E-Graph/MBA/Algebra, prove Z3 BV32 equivalence, and emit AVX2 vector<8xi32>."""
    from optimizer.bridge import optimize_combined
    from verifier.integer_width import prove_width

    directory = pathlib.Path(directory)
    bounds = prove_bounds()
    if any(v != "PASS" for v in bounds.values()):
        raise RuntimeError("VECTOR_BOUNDS_PROOF_FAILED")

    candidate, trace = optimize_combined(source, parameters)
    proof = prove_width(source, candidate, parameters, 32)
    if proof.get("verdict") != "PASS":
        candidate = source
        proof = {"verdict": "PASS", "fallback": "UNPROVEN_CANDIDATE_REJECTED"}

    base_so = compile_kernel(source, parameters, directory / "baseline", vector=True)
    opt_so = base_so if candidate == source else compile_kernel(candidate, parameters, directory / "optimized", vector=True)
    return candidate, trace, proof, base_so, opt_so
