import ctypes
import pathlib

import numpy as np

from frontend.multivar import (
    validate_parameters,
    MLIR_OPS,
    lower_mlir,
    emit_llvm,
    prove,
    verify_bidirectional,
    run,
)

from optimizer.multivar import optimize

MASK = (1 << 64)-1

MEMREF = "memref<?xi64>"

TRIPLE = 'target triple = "x86_64-pc-linux-gnu"'

U64PTR = ctypes.POINTER(ctypes.c_uint64)


class MemRef1D(ctypes.Structure):

    _fields_ = [
        ("allocated", U64PTR),
        ("aligned", U64PTR),
        ("offset", ctypes.c_int64),
        ("sizes", ctypes.c_int64 * 1),
        ("strides", ctypes.c_int64 * 1),
    ]


def emit_array_mlir(node, parameters):

    parameters = validate_parameters(parameters)

    arguments = [
        f"%a{i}: {MEMREF}"
        for i in range(len(parameters))
    ]

    arguments.append(f"%out: {MEMREF}")

    lines = [
        "module {",
        "  func.func @kernel("
        + ", ".join(arguments)
        + ") attributes {llvm.emit_c_interface} {",
        "    %zero = arith.constant 0 : index",
        "    %one = arith.constant 1 : index",
        f"    %n = memref.dim %out, %zero : {MEMREF}",
        "    scf.for %i = %zero to %n step %one {",
    ]

    variables = {}

    for index,name in enumerate(parameters):

        reg = f"%input{index}"

        lines.append(
            f"      {reg} = "
            f"memref.load %a{index}[%i] : {MEMREF}"
        )

        variables[name] = reg

    cache = {}

    def lower(value):

        if value in cache:
            return cache[value]

        op = value[0]

        if op == "var":
            return variables[value[1]]

        if op == "const":

            number = value[1] & MASK

            if number >= 1 << 63:
                number -= 1 << 64

            instruction = (
                f"arith.constant {number} : i64"
            )

        else:

            a = lower(value[1])
            b = lower(value[2])

            instruction = (
                f"{MLIR_OPS[op]} {a}, {b} : i64"
            )

        result = f"%v{len(cache)}"

        lines.append(
            f"      {result} = {instruction}"
        )

        cache[value] = result

        return result

    result = lower(node)

    lines.extend([
        f"      memref.store {result}, %out[%i] : {MEMREF}",
        "    }",
        "    return",
        "  }",
        "}",
    ])

    return "\n".join(lines)+"\n"


def lower_array(node, parameters, directory):

    directory = pathlib.Path(directory)

    directory.mkdir(
        parents=True, exist_ok=True
    )

    source = directory/"source.mlir"
    canonical = directory/"canonical.mlir"
    dialect = directory/"llvm-dialect.mlir"
    translated = directory/"translated.ll"
    final = directory/"lowered.ll"

    source.write_text(
        emit_array_mlir(node,parameters)
    )

    run([
        "mlir-opt-22",
        source,
        "--canonicalize",
        "--cse",
        "-o",canonical,
    ])

    run([
        "mlir-opt-22",
        canonical,
        "--convert-scf-to-cf",
        "--convert-arith-to-llvm",
        "--finalize-memref-to-llvm",
        "--convert-func-to-llvm",
        "--convert-cf-to-llvm",
        "--reconcile-unrealized-casts",
        "-o",dialect,
    ])

    run([
        "mlir-translate-22",
        "--mlir-to-llvmir",
        dialect,
        "-o",translated,
    ])

    ir = translated.read_text()

    if "@_mlir_ciface_kernel(" not in ir:

        raise RuntimeError(
            "C_INTERFACE_NOT_GENERATED"
        )

    triples = [
        line.strip()
        for line in ir.splitlines()
        if line.strip().startswith("target triple")
    ]

    if triples and triples != [TRIPLE]:
        raise RuntimeError("TARGET_MISMATCH")

    if not triples:
        ir = TRIPLE+"\n"+ir

    final.write_text(ir)

    run([
        "opt-22",
        "-passes=verify",
        "-disable-output",
        final,
    ])

    return final


def compile_array(ir, directory, mode):

    directory = pathlib.Path(directory)

    directory.mkdir(
        parents=True, exist_ok=True
    )

    if mode not in ("scalar","auto_vector"):
        raise ValueError("UNSUPPORTED_MODE")

    flags = [
        "-O3",
        "-march=tigerlake",
    ]

    if mode == "scalar":

        flags.extend([
            "-fno-vectorize",
            "-fno-slp-vectorize",
        ])

    output = directory/"kernel.so"

    run([
        "clang-22",
        *flags,
        "-shared",
        "-fPIC",
        ir,
        "-o",output,
    ])

    assembly = run([
        "llvm-objdump-22",
        "--disassemble",
        output,
    ])

    (directory/"kernel.asm").write_text(
        assembly
    )

    run([
        "clang-22",
        *flags,
        "-S",
        "-emit-llvm",
        ir,
        "-o",directory/"optimized.ll",
    ])

    return output


def descriptor(array):

    pointer = array.ctypes.data_as(U64PTR)

    return MemRef1D(
        pointer,
        pointer,
        0,
        (ctypes.c_int64*1)(array.size),
        (ctypes.c_int64*1)(1),
    )


class ArrayKernel:

    def __init__(self,path,parameter_count):

        self.parameter_count = parameter_count

        self.library = ctypes.CDLL(
            str(pathlib.Path(path).resolve())
        )

        self.function = (
            self.library._mlir_ciface_kernel
        )

        self.function.argtypes = [
            ctypes.POINTER(MemRef1D)
        ] * (parameter_count+1)

        self.function.restype = None

    def prepare(self,inputs,output):

        inputs = tuple(inputs)

        if len(inputs) != self.parameter_count:
            raise ValueError("PARAMETER_COUNT")

        arrays = inputs+(output,)

        for array in arrays:

            if not isinstance(array,np.ndarray):
                raise ValueError("ARRAY_REQUIRED")

            if array.dtype != np.dtype("uint64"):
                raise ValueError("UINT64_REQUIRED")

            if array.ndim != 1:
                raise ValueError("RANK_ONE_REQUIRED")

            if not array.flags.c_contiguous:
                raise ValueError("CONTIGUOUS_REQUIRED")

            if not array.flags.aligned:
                raise ValueError("ALIGNMENT_REQUIRED")

            if array.size != output.size:
                raise ValueError("LENGTH_MISMATCH")

        if not output.flags.writeable:
            raise ValueError("OUTPUT_READONLY")

        for source in inputs:

            if np.shares_memory(source,output):
                raise ValueError("OUTPUT_ALIAS")

        descriptors = [
            descriptor(array)
            for array in arrays
        ]

        pointers = [
            ctypes.byref(item)
            for item in descriptors
        ]

        def invoke():

            # Preserve ownership of arrays
            # and descriptors for the native call.
            keepalive = arrays,descriptors

            self.function(*pointers)

        return invoke

    def __call__(self,inputs,output):

        self.prepare(inputs,output)()


def verify_scalar_element(
    source,
    candidate,
    parameters,
    directory,
):

    directory = pathlib.Path(directory)

    mathematical = prove(
        source,candidate,parameters
    )

    if mathematical["verdict"] != "PASS":
        raise RuntimeError(
            "MATHEMATICAL_PROOF_FAILED"
        )

    a = lower_mlir(
        source,parameters,
        directory/"original",
    )

    b = lower_mlir(
        candidate,parameters,
        directory/"candidate",
    )

    proofs = {
        "original_lowering":
            verify_bidirectional(
                emit_llvm(source,parameters),
                a,
                directory/"proof-original",
            ),

        "candidate_lowering":
            verify_bidirectional(
                emit_llvm(candidate,parameters),
                b,
                directory/"proof-candidate",
            ),

        "element_equivalence":
            verify_bidirectional(
                a,b,
                directory/"proof-equivalence",
            ),
    }

    if any(
        item["verdict"] != "PASS"
        for item in proofs.values()
    ):
        raise RuntimeError(
            "ELEMENT_ALIVE2_PROOF_FAILED"
        )

    return proofs


def build_array_pair(
    source,
    parameters,
    directory,
):

    directory = pathlib.Path(directory)

    candidate,trace = optimize(
        source,parameters
    )

    proofs = verify_scalar_element(
        source,
        candidate,
        parameters,
        directory/"element-proof",
    )

    original = lower_array(
        source,
        parameters,
        directory/"original",
    )

    optimized = lower_array(
        candidate,
        parameters,
        directory/"candidate",
    )

    return candidate,trace,proofs,original,optimized
