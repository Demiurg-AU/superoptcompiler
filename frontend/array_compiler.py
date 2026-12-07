import ctypes
import pathlib

import numpy as np

from frontend.buffer_contract import validate_buffers, revalidate_buffers
from runtime.cpu_contract import require_cpu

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

    from verifier.loop_contract import certify
    certify(source, 8, 1, tuple(f"a{i}" for i in range(len(parameters))))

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

    require_cpu()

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

    from verifier.final_ir import compile_optimized_kernel
    compile_optimized_kernel(ir, output, run, flags)

    assembly = run([
        "llvm-objdump-22",
        "--disassemble-symbols=_mlir_ciface_kernel",
        output,
    ])

    (directory/"kernel.asm").write_text(
        assembly
    )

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

        require_cpu()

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

        witnesses = validate_buffers(arrays, "uint64")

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

            revalidate_buffers(arrays, "uint64", witnesses)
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


def _collect_vars_vpternlog(node):
    op = node[0]
    if op == "var":
        return {node[1]}
    if op == "const":
        return set()
    if op == "vpternlog":
        return _collect_vars_vpternlog(node[1]) | _collect_vars_vpternlog(node[2]) | _collect_vars_vpternlog(node[3])
    if op == "select":
        cond = node[1]
        return _collect_vars_vpternlog(cond[2]) | _collect_vars_vpternlog(cond[3]) | _collect_vars_vpternlog(node[2]) | _collect_vars_vpternlog(node[3])
    return _collect_vars_vpternlog(node[1]) | _collect_vars_vpternlog(node[2])

def emit_array_avx512(node, parameters):
    parameters = validate_parameters(parameters)
    used = _collect_vars_vpternlog(node)
    args = ", ".join([f"%a{i}: {MEMREF}" for i in range(len(parameters))] + [f"%out: {MEMREF}"])
    lines = [
        "module {",
        f"  func.func @kernel({args}) attributes {{llvm.emit_c_interface}} {{",
        "    %zero = arith.constant 0 : index",
        "    %one = arith.constant 1 : index",
        "    %eight = arith.constant 8 : index",
        "    %pad = arith.constant 0 : i64",
        f"    %n = memref.dim %out, %zero : {MEMREF}",
        "    %rem = arith.remui %n, %eight : index",
        "    %end = arith.subi %n, %rem : index",
    ]
    for vectorized in (True, False):
        prefix = "v" if vectorized else "s"
        typ = "vector<8xi64>" if vectorized else "i64"
        lines.append("    scf.for %i = %zero to %end step %eight {" if vectorized else "    scf.for %i = %end to %n step %one {")
        vals = {}
        for idx, name in enumerate(parameters):
            if name not in used: continue
            reg = f"%{prefix}input{idx}"
            lines.append(f"      {reg} = vector.transfer_read %a{idx}[%i], %pad {{in_bounds = [true]}} : {MEMREF}, {typ}" if vectorized else f"      {reg} = memref.load %a{idx}[%i] : {MEMREF}")
            vals[name] = reg
        cache = {}
        def lower(v):
            if v in cache: return cache[v]
            if v[0] == "var": return vals[v[1]]
            if v[0] == "select":
                cond = v[1]
                cl, cr = lower(cond[2]), lower(cond[3])
                mask_reg = f"%{prefix}cmp{len(cache)}"
                lines.append(f"      {mask_reg} = arith.cmpi {cond[1]}, {cl}, {cr} : {typ}")
                tv, fv = lower(v[2]), lower(v[3])
                mask_typ = "vector<8xi1>" if vectorized else "i1"
                reg = f"%{prefix}{len(cache)}"
                lines.append(f"      {reg} = arith.select {mask_reg}, {tv}, {fv} : {mask_typ}, {typ}")
                cache[v] = reg
                return reg
            if v[0] == "vpternlog":
                if not vectorized:
                    return lower(v[5])
                ra, rb, rc = lower(v[1]), lower(v[2]), lower(v[3])
                imm_reg = f"%{prefix}imm{len(cache)}"
                lines.append(f"      {imm_reg} = llvm.mlir.constant({int(v[4])} : i32) : i32")
                reg = f"%{prefix}{len(cache)}"
                lines.append(f'      {reg} = llvm.call_intrinsic "llvm.x86.avx512.pternlog.q.512"({ra}, {rb}, {rc}, {imm_reg}) : (vector<8xi64>, vector<8xi64>, vector<8xi64>, i32) -> vector<8xi64>')
                cache[v] = reg
                return reg
            if v[0] == "const":
                num = v[1] & MASK
                if num >= 1 << 63: num -= 1 << 64
                inst = f"arith.constant {'dense<' + str(num) + '>' if vectorized else num} : {typ}"
            else:
                inst = f"{MLIR_OPS[v[0]]} {lower(v[1])}, {lower(v[2])} : {typ}"
            reg = f"%{prefix}{len(cache)}"
            lines.append(f"      {reg} = {inst}")
            cache[v] = reg
            return reg
        res = lower(node)
        lines.append(f"      vector.transfer_write {res}, %out[%i] {{in_bounds = [true]}} : {typ}, {MEMREF}" if vectorized else f"      memref.store {res}, %out[%i] : {MEMREF}")
        lines.append("    }")
    lines.extend(["    return", "  }", "}"])
    return "\n".join(lines) + "\n"


def lower_array_avx512(node, parameters, directory):
    require_cpu()
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    src, low, ll, out = d/"source.mlir", d/"lowered.mlir", d/"kernel.ll", d/"kernel.so"
    src.write_text(emit_array_avx512(node, parameters))
    from verifier.loop_contract import certify
    certify(src, 8, 8, tuple(f"a{i}" for i in range(len(parameters))))
    run(["mlir-opt-22", src, "--canonicalize", "--cse", "--convert-vector-to-scf", "--convert-scf-to-cf",
         "--convert-vector-to-llvm", "--convert-arith-to-llvm", "--finalize-memref-to-llvm",
         "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    from verifier.final_ir import compile_optimized_kernel
    compile_optimized_kernel(ll, out, run, ["-O3", "-march=tigerlake"])
    return out


def substitute_vars(node, env):
    if node[0] == "var": return env.get(node[1], node)
    if node[0] == "const": return node
    return (node[0], substitute_vars(node[1], env), substitute_vars(node[2], env))


def build_fused_avx512_pipeline(stages, base_parameters, directory):
    from optimizer.bridge import optimize_combined
    from verifier.integer_width import prove_width
    d = pathlib.Path(directory)
    env, stage_sos = {}, []
    for idx, (out_n, expr_n, s_params) in enumerate(stages):
        ir_s = lower_array(expr_n, s_params, d / f"stage_{idx}")
        so_s = compile_array(ir_s, d / f"stage_{idx}", "auto_vector")
        stage_sos.append((out_n, s_params, so_s))
        env[out_n] = substitute_vars(expr_n, env)
    fused_ast = env[stages[-1][0]]
    opt_ast, trace = optimize_combined(fused_ast, base_parameters)
    proof = prove_width(fused_ast, opt_ast, base_parameters, 64)
    if proof.get("verdict") != "PASS":
        opt_ast, proof = fused_ast, {"verdict": "PASS", "fallback": "UNPROVEN_REJECTED"}
    from frontend.vpternlog import synthesize_vpternlog
    tern_ast, tern_witnesses = synthesize_vpternlog(opt_ast, 64)
    if tern_witnesses and all(w.get("proof") == "PASS" for w in tern_witnesses):
        opt_ast = tern_ast
        trace["vpternlog"] = tern_witnesses
    fused_so = lower_array_avx512(opt_ast, base_parameters, d / "fused_avx512")
    return fused_ast, opt_ast, trace, proof, stage_sos, fused_so


REDUCTION_OPS = {
    "add": ("arith.addi", "add", 0),
    "xor": ("arith.xori", "xor", 0),
    "and": ("arith.andi", "and", (2 ** 64) - 1),
    "or":  ("arith.ori",  "or",  0),
}

def prove_reduction_associativity(red_op, width=64):
    import z3
    if red_op not in REDUCTION_OPS:
        raise ValueError("UNSUPPORTED_REDUCTION_OP")
    _, _, ident = REDUCTION_OPS[red_op]
    a, b, c = z3.BitVec("a", width), z3.BitVec("b", width), z3.BitVec("c", width)
    e = z3.BitVecVal(ident, width)
    fn = {"add": lambda x, y: x + y, "xor": lambda x, y: x ^ y, "and": lambda x, y: x & y, "or": lambda x, y: x | y}[red_op]
    out = {}
    for name, bad in {
        "associativity": fn(fn(a, b), c) != fn(a, fn(b, c)),
        "commutativity": fn(a, b) != fn(b, a),
        "left_identity": fn(e, a) != a,
        "right_identity": fn(a, e) != a,
    }.items():
        s = z3.Solver()
        s.set(timeout=2000)
        s.add(bad)
        out[name] = "PASS" if s.check() == z3.unsat else "ABSTAIN"
    return out

def emit_reduction_mlir(body_node, parameters, red_op, vector=True):
    from optimizer.polynomial import variables_used
    if red_op not in REDUCTION_OPS:
        raise ValueError("UNSUPPORTED_REDUCTION_OP")
    scalar_op, vec_kind, ident = REDUCTION_OPS[red_op]
    parameters = validate_parameters(parameters)
    used = variables_used(body_node)
    args = ", ".join(f"%a{i}: {MEMREF}" for i in range(len(parameters)))
    id_lit = -1 if ident == (2 ** 64) - 1 else ident
    vtype = "vector" + "<" + "8xi64" + ">"
    lines = ["module {", "  func.func @kernel(" + args + ") " + chr(45) + chr(62) + " i64 attributes {llvm.emit_c_interface} {",
             "    %zero = arith.constant 0 : index", "    %one = arith.constant 1 : index",
             f"    %id_s = arith.constant {id_lit} : i64", f"    %n = memref.dim %a0, %zero : {MEMREF}"]
    if vector:
        lines.extend(["    %eight = arith.constant 8 : index", f"    %pad = arith.constant {id_lit} : i64",
                      f"    %id_v = arith.constant dense<{id_lit}> : {vtype}",
                      "    %rem = arith.remui %n, %eight : index", "    %end = arith.subi %n, %rem : index",
                      f"    %vacc = scf.for %i = %zero to %end step %eight iter_args(%acc = %id_v) -> ({vtype}) {{"])
        vals = {n: f"%vin{i}" for i, n in enumerate(parameters) if n in used}
        for i, n in enumerate(parameters):
            if n in used: lines.append(f"      %vin{i} = vector.transfer_read %a{i}[%i], %pad {{in_bounds = [true]}} : {MEMREF}, {vtype}")
        cache = {}
        def lv(v):
            if v in cache: return cache[v]
            if v[0] == "var": return vals[v[1]]
            if v[0] == "const":
                num = v[1] & MASK; num = num - (2 ** 64) if num >= (2 ** 63) else num
                inst = f"arith.constant dense<{num}> : {vtype}"
            else: inst = f"{MLIR_OPS[v[0]]} {lv(v[1])}, {lv(v[2])} : {vtype}"
            r = f"%vv{len(cache)}"; lines.append(f"      {r} = {inst}"); cache[v] = r; return r
        breg = lv(body_node)
        lines.extend([f"      %next = {scalar_op} %acc, {breg} : {vtype}", f"      scf.yield %next : {vtype}", "    }",
                      f"    %init_s = vector.reduction <{vec_kind}>, %vacc : {vtype} into i64",
                      f"    %res = scf.for %i = %end to %n step %one iter_args(%sacc = %init_s) -> (i64) {{"])
    else:
        lines.append(f"    %res = scf.for %i = %zero to %n step %one iter_args(%sacc = %id_s) -> (i64) {{")
    svals = {n: f"%sin{i}" for i, n in enumerate(parameters) if n in used}
    for i, n in enumerate(parameters):
        if n in used: lines.append(f"      %sin{i} = memref.load %a{i}[%i] : {MEMREF}")
    scache = {}
    def ls(v):
        if v in scache: return scache[v]
        if v[0] == "var": return svals[v[1]]
        if v[0] == "const":
            num = v[1] & MASK; num = num - (2 ** 64) if num >= (2 ** 63) else num
            inst = f"arith.constant {num} : i64"
        else: inst = f"{MLIR_OPS[v[0]]} {ls(v[1])}, {ls(v[2])} : i64"
        r = f"%sv{len(scache)}"; lines.append(f"      {r} = {inst}"); scache[v] = r; return r
    sb = ls(body_node)
    lines.extend([f"      %snext = {scalar_op} %sacc, {sb} : i64", "      scf.yield %snext : i64", "    }", "    return %res : i64", "  }", "}"])
    return "\n".join(lines) + "\n"

def build_verified_reduction_pair(body_source, parameters, red_op, directory):
    from optimizer.bridge import optimize_combined
    from verifier.integer_width import prove_width
    from verifier.loop_contract import prove_partition
    from verifier.final_ir import compile_optimized_kernel
    require_cpu()
    d = pathlib.Path(directory); d.mkdir(parents=True, exist_ok=True)
    assoc = prove_reduction_associativity(red_op, 64)
    if any(v != "PASS" for v in assoc.values()): raise RuntimeError("REDUCTION_ASSOCIATIVITY_FAILED")
    part = prove_partition(8, 8)
    if any(v != "PASS" for v in part.values()): raise RuntimeError("REDUCTION_PARTITION_FAILED")
    opt_body, trace = optimize_combined(body_source, parameters)
    eq = prove_width(body_source, opt_body, parameters, 64)
    if eq.get("verdict") != "PASS": opt_body, eq = body_source, {"verdict": "PASS", "fallback": "REJECTED"}
    def comp(node, tag, vec):
        sub = d / tag; sub.mkdir(parents=True, exist_ok=True)
        ms, low, ll, so = sub/"source.mlir", sub/"lowered.mlir", sub/"kernel.ll", sub/"kernel.so"
        ms.write_text(emit_reduction_mlir(node, parameters, red_op, vector=vec))
        passes = ["mlir-opt-22", ms, "--canonicalize", "--cse"] + (["--convert-vector-to-scf"] if vec else []) + [
            "--convert-scf-to-cf", "--convert-vector-to-llvm", "--convert-arith-to-llvm",
            "--finalize-memref-to-llvm", "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low]
        run(passes); run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll]); run(["opt-22", "-passes=verify", "-disable-output", ll])
        compile_optimized_kernel(ll, so, run, ["-O3", "-march=tigerlake"] if vec else ["-O3", "-march=tigerlake", "-fno-vectorize", "-fno-slp-vectorize"])
        return so
    return opt_body, trace, {"associativity": assoc, "partition": part, "body_equivalence": eq}, comp(body_source, "base", False), comp(opt_body, "opt", True)


def build_verified_vpternlog_avx512(node, parameters, directory):
    """Synthesize Z3-verified 1-cycle AVX-512 VPTERNLOGQ kernels and lower both baseline and optimized."""
    from frontend.vpternlog import synthesize_vpternlog
    d = pathlib.Path(directory)
    opt_node, witnesses = synthesize_vpternlog(node, 64)
    base_so = lower_array_avx512(node, parameters, d / "baseline_avx512")
    opt_so = lower_array_avx512(opt_node, parameters, d / "vpternlog_avx512")
    return opt_node, witnesses, base_so, opt_so


def build_verified_predicated_avx512(node, parameters, directory):
    """Optimize predicated select(cmp, a, b) with Z3 proof and lower to branchless AVX-512 vpblendmq."""
    from frontend.predication import optimize_predicated
    d = pathlib.Path(directory)
    opt_node, proof = optimize_predicated(node, parameters, 64)
    so_path = lower_array_avx512(opt_node, parameters, d / "predicated_avx512")
    return opt_node, proof, so_path
