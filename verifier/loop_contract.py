"""Proof of the supported rank-one MLIR loop template, not arbitrary LLVM memory.

Assumptions: valid contiguous equal-length buffers, offset zero, stride one,
disjoint output, stable metadata, and no concurrent data mutation.
"""
import hashlib
import json
import re


def prove_partition(width, lanes):
    import z3
    if (width, lanes) not in ((8, 1), (8, 8), (4, 1), (4, 8)):
        raise ValueError("UNSUPPORTED_LOOP_CONTRACT")
    n, q, r, j, k, l, k2, l2, base = z3.Ints("n q r j k l k2 l2 base")
    # Conservative signed byte-offset bound, matching the public wrapper.
    assumptions = [n >= 0, n <= ((1 << 63)-1)//width,
                   q >= 0, n == lanes*q+r, r >= 0, r < lanes,
                   base >= 0, base + width*n <= 1 << 64]
    valid = lambda a,b: z3.And(a >= 0, a < q, b >= 0, b < lanes)
    index = lanes*k+l
    end = lanes*q
    obligations = {
        "lane_bounds": [valid(k,l), z3.Or(index < 0, index >= n)],
        "tail_bounds": [j >= end, j < n, j < 0],
        "coverage": [j >= 0, j < n, j < end,
                     z3.Not(z3.And(valid(j/lanes,j%lanes), lanes*(j/lanes)+j%lanes == j))],
        "unique_lane": [valid(k,l), valid(k2,l2), index == lanes*k2+l2,
                        z3.Or(k != k2,l != l2)],
        "no_tail_overlap": [valid(k,l), index >= end],
        "tail_length": [z3.Or(n-end < 0,n-end >= lanes)],
        "byte_address": [j >= 0,j < n,z3.Or(base+width*j < base,
                         base+width*j+width > base+width*n,
                         width*j+width > (1 << 63)-1)],
        "iteration_increment": [k >= 0,k < q,lanes*(k+1) > n],
        "distinct_element_bytes": [j >= 0,j < n,k >= 0,k < n,j < k,
                                  base+width*j+width > base+width*k],
    }
    results = {}
    for name, bad in obligations.items():
        solver = z3.Solver()
        solver.set(timeout=5000)
        solver.add(*assumptions,*bad)
        result = solver.check()
        results[name] = "PASS" if result == z3.unsat else "FAIL" if result == z3.sat else "ABSTAIN"
    return results


def validate_template(text, width, lanes, inputs):
    """Recognize only the exact control/memory instruction grammar of the emitters."""
    bits = width*8
    mem = f"memref<?xi{bits}>"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    signature = ", ".join(f"%{name}: {mem}" for name in (*inputs,"out"))
    expected = ["module {", f"func.func @kernel({signature}) attributes {{llvm.emit_c_interface}} {{",
                "%zero = arith.constant 0 : index", "%one = arith.constant 1 : index"]
    if width == 4 or lanes == 8:
        expected += ["%eight = arith.constant 8 : index", f"%pad = arith.constant 0 : i{bits}"]
    expected += [f"%n = memref.dim %out, %zero : {mem}"]
    if lanes == 8:
        expected += ["%rem = arith.remui %n, %eight : index", "%end = arith.subi %n, %rem : index"]
    if lines[:len(expected)] != expected:
        raise ValueError("LOOP_HEADER_CONTRACT")
    pos = len(expected)
    for vector in ([True,False] if lanes == 8 else [False]):
        start = "%zero" if vector or lanes == 1 else "%end"
        stop = "%end" if vector else "%n"
        step = "%eight" if vector else "%one"
        if lines[pos:pos+1] != [f"scf.for %i = {start} to {stop} step {step} {{"]:
            raise ValueError("LOOP_SCHEDULE_CONTRACT")
        pos += 1
        typ = f"vector<8xi{bits}>" if vector else f"i{bits}"
        regs = set()
        stored = False
        while pos < len(lines) and lines[pos] != "}":
            line = lines[pos]
            pos += 1
            if stored:
                raise ValueError("AFTER_STORE")
            reg = r"%[A-Za-z][A-Za-z0-9]*"
            if vector:
                load = rf"({reg}) = vector.transfer_read %([A-Za-z][A-Za-z0-9]*)\[%i\], %pad \{{in_bounds = \[true\]\}} : {re.escape(mem)}, {re.escape(typ)}"
                store = rf"vector.transfer_write ({reg}), %out\[%i\] \{{in_bounds = \[true\]\}} : {re.escape(typ)}, {re.escape(mem)}"
            else:
                load = rf"({reg}) = memref.load %([A-Za-z][A-Za-z0-9]*)\[%i\] : {re.escape(mem)}"
                store = rf"memref.store ({reg}), %out\[%i\] : {re.escape(mem)}"
            m = re.fullmatch(load,line)
            if m and m[2] in inputs and m[1] not in regs:
                regs.add(m[1]); continue
            m = re.fullmatch(store,line)
            if m and m[1] in regs:
                stored = True; continue
            literal = r"dense<-?\d+>" if vector else r"-?\d+"
            m = re.fullmatch(rf"({reg}) = arith.constant {literal} : {re.escape(typ)}",line)
            if m and m[1] not in regs:
                regs.add(m[1]); continue
            m = re.fullmatch(rf"({reg}) = arith.(?:addi|subi|muli|andi|ori|xori) ({reg}), ({reg}) : {re.escape(typ)}",line)
            if m and m[1] not in regs and m[2] in regs and m[3] in regs:
                regs.add(m[1]); continue
            mask_typ = "vector<8xi1>" if vector else "i1"
            m = re.fullmatch(rf"({reg}) = arith\.cmpi (?:eq|ne|ult|ule|ugt|uge|slt|sle|sgt|sge), ({reg}), ({reg}) : {re.escape(typ)}", line)
            if m and m[1] not in regs and m[2] in regs and m[3] in regs:
                regs.add(m[1]); continue
            m = re.fullmatch(rf"({reg}) = arith\.select ({reg}), ({reg}), ({reg}) : {re.escape(mask_typ)}, {re.escape(typ)}", line)
            if m and m[1] not in regs and m[2] in regs and m[3] in regs and m[4] in regs:
                regs.add(m[1]); continue
            if vector and bits == 64:
                m = re.fullmatch(rf"({reg}) = llvm\.mlir\.constant\(\d+ : i32\) : i32", line)
                if m and m[1] not in regs:
                    regs.add(m[1]); continue
                m = re.fullmatch(rf'({reg}) = llvm\.call_intrinsic "llvm\.x86\.avx512\.pternlog\.q\.512"\(({reg}), ({reg}), ({reg}), ({reg})\) : \(vector<8xi64>, vector<8xi64>, vector<8xi64>, i32\) -> vector<8xi64>', line)
                if m and m[1] not in regs and m[2] in regs and m[3] in regs and m[4] in regs and m[5] in regs:
                    regs.add(m[1]); continue
            if vector and bits == 64:
                m = re.fullmatch(rf"({reg}) = llvm\.mlir\.constant\(\d+ : i32\) : i32", line)
                if m and m[1] not in regs:
                    regs.add(m[1]); continue
                m = re.fullmatch(rf'({reg}) = llvm\.call_intrinsic "llvm\.x86\.avx512\.pternlog\.q\.512"\(({reg}), ({reg}), ({reg}), ({reg})\) : \(vector<8xi64>, vector<8xi64>, vector<8xi64>, i32\) -> vector<8xi64>', line)
                if m and m[1] not in regs and m[2] in regs and m[3] in regs and m[4] in regs and m[5] in regs:
                    regs.add(m[1]); continue
            raise ValueError("UNSUPPORTED_LOOP_OPERATION:"+line)
        if not stored or pos >= len(lines):
            raise ValueError("MISSING_LOOP_STORE")
        pos += 1
    if lines[pos:] != ["return","}","}"]:
        raise ValueError("LOOP_TRAILER_CONTRACT")


def certify(source, width, lanes, inputs):
    raw = source.read_bytes()
    validate_template(raw.decode(), width, lanes, inputs)
    results = prove_partition(width, lanes)
    witness = {"verdict": "PASS" if all(v == "PASS" for v in results.values()) else "HOLD",
               "scope": "MLIR rank-one loop schedule and memory footprint under wrapper contract",
               "source_sha256": hashlib.sha256(raw).hexdigest(), "obligations": results,
               "full_memory_formal_proof": "NOT_IMPLEMENTED"}
    (source.parent/"loop-contract.json").write_text(json.dumps(witness,indent=2)+"\n")
    if witness["verdict"] != "PASS":
        raise RuntimeError("LOOP_CONTRACT_NOT_PROVEN")
    return witness
