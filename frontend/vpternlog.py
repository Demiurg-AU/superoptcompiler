"""Formal Z3-verified synthesizer for AVX-512 VPTERNLOGQ (arbitrary 3-input bitwise truth table)."""
import z3
from frontend.multivar import dag_cost

BOOL_OPS = {"and", "or", "xor"}
MASK64 = (1 << 64) - 1


def _is_minus_one(node):
    if node[0] == "const" and (node[1] & MASK64) == MASK64:
        return True
    if node[0] == "sub" and node[1] == ("const", 0) and node[2] == ("const", 1):
        return True
    return False

def _is_bitnot(node):
    """Detect bitwise NOT represented as (x ^ -1), (x ^ (0 - 1)), or (x ^ 0xffffffffffffffff)."""
    if node[0] != "xor":
        return None
    a, b = node[1], node[2]
    if _is_minus_one(b):
        return a
    if _is_minus_one(a):
        return b
    return None


def collect_boolean_leaves(node, leaves=None):
    """Collect maximal non-boolean subtrees feeding a pure boolean network."""
    if leaves is None:
        leaves = []
    not_arg = _is_bitnot(node)
    if not_arg is not None:
        return collect_boolean_leaves(not_arg, leaves)
    if node[0] in BOOL_OPS:
        collect_boolean_leaves(node[1], leaves)
        collect_boolean_leaves(node[2], leaves)
        return leaves
    if node not in leaves:
        leaves.append(node)
    return leaves


def _eval_bool_tree(node, env):
    not_arg = _is_bitnot(node)
    if not_arg is not None:
        return 1 - _eval_bool_tree(not_arg, env)
    op = node[0]
    if op == "and":
        return _eval_bool_tree(node[1], env) & _eval_bool_tree(node[2], env)
    if op == "or":
        return _eval_bool_tree(node[1], env) | _eval_bool_tree(node[2], env)
    if op == "xor":
        return _eval_bool_tree(node[1], env) ^ _eval_bool_tree(node[2], env)
    return env[node]


def compute_imm8(node, a, b, c):
    """Compute Intel VPTERNLOGQ 8-bit truth table: bit (4*a + 2*b + c) = f(a, b, c)."""
    imm8 = 0
    for idx in range(8):
        va = (idx >> 2) & 1
        vb = (idx >> 1) & 1
        vc = idx & 1
        bit = _eval_bool_tree(node, {a: va, b: vb, c: vc}) & 1
        imm8 |= (bit << idx)
    return imm8


def _z3_eval_tree(node, sym_map, width=64):
    not_arg = _is_bitnot(node)
    if not_arg is not None:
        return ~_z3_eval_tree(not_arg, sym_map, width)
    op = node[0]
    if node in sym_map:
        return sym_map[node]
    if op == "const":
        return z3.BitVecVal(node[1], width)
    a = _z3_eval_tree(node[1], sym_map, width)
    b = _z3_eval_tree(node[2], sym_map, width)
    if op == "and":
        return a & b
    if op == "or":
        return a | b
    if op == "xor":
        return a ^ b
    raise ValueError(f"UNSUPPORTED_BOOL_OP: {op}")


def _z3_vpternlog(a, b, c, imm8, width=64):
    """Exact bit-accurate Z3 semantics of Intel VPTERNLOGQ(a, b, c, imm8)."""
    res = z3.BitVecVal(0, width)
    na, nb, nc = ~a, ~b, ~c
    for idx in range(8):
        if (imm8 >> idx) & 1:
            ma = a if ((idx >> 2) & 1) else na
            mb = b if ((idx >> 1) & 1) else nb
            mc = c if (idx & 1) else nc
            res = res | (ma & mb & mc)
    return res


def prove_vpternlog(node, a, b, c, imm8, width=64):
    """Formally prove node == vpternlogq(a, b, c, imm8) across all 2^width bit patterns."""
    leaves = [a, b, c]
    sym_map = {leaf: z3.BitVec(f"_tern_{i}", width) for i, leaf in enumerate(leaves)}
    lhs = _z3_eval_tree(node, sym_map, width)
    rhs = _z3_vpternlog(sym_map[a], sym_map[b], sym_map[c], imm8, width)
    solver = z3.Solver()
    solver.set(timeout=2000)
    solver.add(lhs != rhs)
    verdict = solver.check()
    if verdict == z3.unsat:
        return {"verdict": "PASS", "imm8": imm8, "imm8_hex": hex(imm8)}
    return {"verdict": "FAIL" if verdict == z3.sat else "ABSTAIN", "imm8": imm8}


def synthesize_vpternlog(node, width=64):
    """Bottom-up synthesis: collapse any >=2-op boolean network over <=3 inputs into 1 vpternlogq."""
    op = node[0]
    if op in ("var", "const"):
        return node, []
    if op == "select":
        cond = node[1]
        cl, w1 = synthesize_vpternlog(cond[2], width)
        cr, w2 = synthesize_vpternlog(cond[3], width)
        tv, w3 = synthesize_vpternlog(node[2], width)
        fv, w4 = synthesize_vpternlog(node[3], width)
        return ("select", ("cmp", cond[1], cl, cr), tv, fv), w1 + w2 + w3 + w4

    # First try whole subtree if it is a pure boolean network with cost >= 2
    if op in BOOL_OPS and dag_cost(node) >= 2:
        leaves = collect_boolean_leaves(node)
        if 1 <= len(leaves) <= 3:
            # Recursively optimize leaves first
            opt_leaves = []
            witnesses = []
            for lf in leaves:
                olf, w = synthesize_vpternlog(lf, width)
                opt_leaves.append(olf)
                witnesses.extend(w)
            # Pad to 3 operands if 1 or 2 unique leaves
            padded = list(opt_leaves)
            while len(padded) < 3:
                padded.append(opt_leaves[0])
            a, b, c = padded[0], padded[1], padded[2]
            imm8 = compute_imm8(node, leaves[0], leaves[1] if len(leaves) > 1 else leaves[0], leaves[2] if len(leaves) > 2 else leaves[0])
            proof = prove_vpternlog(node, leaves[0], leaves[1] if len(leaves) > 1 else leaves[0], leaves[2] if len(leaves) > 2 else leaves[0], imm8, width)
            if proof["verdict"] == "PASS":
                witnesses.append({"imm8": imm8, "imm8_hex": hex(imm8), "saved_ops": dag_cost(node) - 1, "proof": proof["verdict"]})
                return ("vpternlog", a, b, c, imm8, node), witnesses

    a, wa = synthesize_vpternlog(node[1], width)
    b, wb = synthesize_vpternlog(node[2], width)
    return (op, a, b), wa + wb
