"""Souper-style KnownBits and DemandedBits abstract domain + Z3 conditional equivalence prover."""
from dataclasses import dataclass
import z3
from verifier.integer_width import WIDTHS, symbolic


@dataclass(frozen=True)
class KnownBits:
    width: int
    zeros: int  # bit i == 1 => bit i is guaranteed 0
    ones: int   # bit i == 1 => bit i is guaranteed 1

    def __post_init__(self):
        if self.width not in WIDTHS:
            raise ValueError("INVALID_WIDTH")
        mask = (1 << self.width) - 1
        if (self.zeros & ~mask) or (self.ones & ~mask):
            raise ValueError("KNOWN_BITS_OUT_OF_RANGE")
        if self.zeros & self.ones:
            raise ValueError("CONTRADICTORY_KNOWN_BITS")

    @classmethod
    def unknown(cls, width: int) -> "KnownBits":
        return cls(width, 0, 0)

    @classmethod
    def from_const(cls, value: int, width: int) -> "KnownBits":
        mask = (1 << width) - 1
        v = value & mask
        return cls(width, (~v) & mask, v)

    @property
    def is_constant(self) -> bool:
        mask = (1 << self.width) - 1
        return ((self.zeros | self.ones) & mask) == mask

    @property
    def constant_value(self) -> int:
        if not self.is_constant:
            raise ValueError("NOT_A_CONSTANT")
        return self.ones


def _ctz(val: int, width: int) -> int:
    count = 0
    while count < width and ((val >> count) & 1):
        count += 1
    return count


def compute_known_bits(node, env: dict[str, KnownBits], width: int) -> KnownBits:
    """Forward abstract interpretation computing guaranteed zero and one bitmasks."""
    mask = (1 << width) - 1
    op = node[0]
    if op == "var":
        return env.get(node[1], KnownBits.unknown(width))
    if op == "const":
        return KnownBits.from_const(node[1], width)

    a = compute_known_bits(node[1], env, width)
    b = compute_known_bits(node[2], env, width)

    if op == "and":
        return KnownBits(width, (a.zeros | b.zeros) & mask, (a.ones & b.ones) & mask)
    if op == "or":
        return KnownBits(width, (a.zeros & b.zeros) & mask, (a.ones | b.ones) & mask)
    if op == "xor":
        zeros = ((a.zeros & b.zeros) | (a.ones & b.ones)) & mask
        ones = ((a.zeros & b.ones) | (a.ones & b.zeros)) & mask
        return KnownBits(width, zeros, ones)
    if op == "add":
        z_out, o_out = 0, 0
        c_zero, c_one = 1, 0
        for i in range(width):
            az, ao = (a.zeros >> i) & 1, (a.ones >> i) & 1
            bz, bo = (b.zeros >> i) & 1, (b.ones >> i) & 1
            possible_sums = set()
            possible_carries = set()
            for va in ((0,) if az else (1,) if ao else (0, 1)):
                for vb in ((0,) if bz else (1,) if bo else (0, 1)):
                    for vc in ((0,) if c_zero else (1,) if c_one else (0, 1)):
                        s = va + vb + vc
                        possible_sums.add(s & 1)
                        possible_carries.add((s >> 1) & 1)
            if possible_sums == {0}:
                z_out |= (1 << i)
            elif possible_sums == {1}:
                o_out |= (1 << i)
            c_zero = 1 if possible_carries == {0} else 0
            c_one = 1 if possible_carries == {1} else 0
        return KnownBits(width, z_out & mask, o_out & mask)
    if op == "sub":
        not_b = KnownBits(width, b.ones, b.zeros)
        z_out, o_out = 0, 0
        c_zero, c_one = 0, 1
        for i in range(width):
            az, ao = (a.zeros >> i) & 1, (a.ones >> i) & 1
            bz, bo = (not_b.zeros >> i) & 1, (not_b.ones >> i) & 1
            possible_sums = set()
            possible_carries = set()
            for va in ((0,) if az else (1,) if ao else (0, 1)):
                for vb in ((0,) if bz else (1,) if bo else (0, 1)):
                    for vc in ((0,) if c_zero else (1,) if c_one else (0, 1)):
                        s = va + vb + vc
                        possible_sums.add(s & 1)
                        possible_carries.add((s >> 1) & 1)
            if possible_sums == {0}:
                z_out |= (1 << i)
            elif possible_sums == {1}:
                o_out |= (1 << i)
            c_zero = 1 if possible_carries == {0} else 0
            c_one = 1 if possible_carries == {1} else 0
        return KnownBits(width, z_out & mask, o_out & mask)
    if op == "mul":
        tz = min(width, _ctz(a.zeros, width) + _ctz(b.zeros, width))
        z_out = ((1 << tz) - 1) & mask
        o_out = 1 if ((a.ones & 1) and (b.ones & 1)) else 0
        return KnownBits(width, z_out, o_out)

    return KnownBits.unknown(width)


def simplify_demanded_bits(node, demanded_mask: int, env: dict[str, KnownBits], width: int):
    """Backward DemandedBits pruning: drop operations affecting only undemanded bits."""
    mask = (1 << width) - 1
    dmask = demanded_mask & mask
    if dmask == 0:
        return ("const", 0)

    kb = compute_known_bits(node, env, width)
    if ((kb.zeros | kb.ones) & dmask) == dmask:
        return ("const", kb.ones & dmask)

    op = node[0]
    if op in ("var", "const"):
        return node

    if op == "and":
        if node[2][0] == "const":
            c = node[2][1] & mask
            new_d = dmask & c
            lhs = simplify_demanded_bits(node[1], new_d, env, width)
            l_kb = compute_known_bits(lhs, env, width)
            if (l_kb.zeros & dmask) == (dmask & ~c):
                return lhs
            return ("and", lhs, ("const", c))
        if node[1][0] == "const":
            c = node[1][1] & mask
            new_d = dmask & c
            rhs = simplify_demanded_bits(node[2], new_d, env, width)
            r_kb = compute_known_bits(rhs, env, width)
            if (r_kb.zeros & dmask) == (dmask & ~c):
                return rhs
            return ("and", ("const", c), rhs)
        return ("and", simplify_demanded_bits(node[1], dmask, env, width), simplify_demanded_bits(node[2], dmask, env, width))

    if op == "or":
        if node[2][0] == "const":
            c = node[2][1] & mask
            if (c & dmask) == 0:
                return simplify_demanded_bits(node[1], dmask, env, width)
            return ("or", simplify_demanded_bits(node[1], dmask & ~c, env, width), ("const", c))
        return ("or", simplify_demanded_bits(node[1], dmask, env, width), simplify_demanded_bits(node[2], dmask, env, width))

    if op == "xor":
        if node[2][0] == "const":
            c = node[2][1] & mask
            if (c & dmask) == 0:
                return simplify_demanded_bits(node[1], dmask, env, width)
            return ("xor", simplify_demanded_bits(node[1], dmask, env, width), ("const", c))
        return ("xor", simplify_demanded_bits(node[1], dmask, env, width), simplify_demanded_bits(node[2], dmask, env, width))

    if op in ("add", "sub"):
        high = dmask.bit_length()
        low_mask = ((1 << high) - 1) & mask
        lhs = simplify_demanded_bits(node[1], low_mask, env, width)
        rhs = simplify_demanded_bits(node[2], low_mask, env, width)
        if rhs == ("const", 0):
            return lhs
        if op == "add" and lhs == ("const", 0):
            return rhs
        return (op, lhs, rhs)

    return node


def prove_under_known_bits(source, target, parameters, env: dict[str, KnownBits], width: int, demanded_mask: int | None = None):
    """Z3 formal proof that source == target (mod 2^width) under input KnownBits constraints."""
    if width not in WIDTHS:
        raise ValueError("INVALID_WIDTH")
    mask = (1 << width) - 1
    dmask = mask if demanded_mask is None else (demanded_mask & mask)

    variables = {name: z3.BitVec(name, width) for name in parameters}
    solver = z3.Solver()
    solver.set(timeout=5000)

    for name, var in variables.items():
        kb = env.get(name)
        if kb is None:
            continue
        if kb.width != width:
            raise ValueError("WIDTH_MISMATCH")
        if kb.zeros:
            solver.add((var & z3.BitVecVal(kb.zeros, width)) == z3.BitVecVal(0, width))
        if kb.ones:
            solver.add((var & z3.BitVecVal(kb.ones, width)) == z3.BitVecVal(kb.ones, width))

    lhs = symbolic(source, variables, width)
    rhs = symbolic(target, variables, width)
    if dmask != mask:
        dm = z3.BitVecVal(dmask, width)
        solver.add((lhs & dm) != (rhs & dm))
    else:
        solver.add(lhs != rhs)

    res = solver.check()
    if res == z3.unsat:
        return {"verdict": "PASS", "demanded_mask": hex(dmask)}
    if res == z3.sat:
        m = solver.model()
        return {
            "verdict": "FAIL",
            "counterexample": {k: m.eval(v, model_completion=True).as_long() for k, v in variables.items()},
        }
    return {"verdict": "ABSTAIN"}


def simplify_known_bits(node, env=None, width: int = 64):
    if env is None:
        env = {}
    mask = (1 << width) - 1
    op = node[0]
    if op in ("var", "const"):
        return node
    left = simplify_known_bits(node[1], env, width)
    right = simplify_known_bits(node[2], env, width)
    rebuilt = (op, left, right)
    kb = compute_known_bits(rebuilt, env, width)
    if kb.is_constant:
        return ("const", kb.constant_value & mask)
    if op == "add":
        if left == ("const", 0): return right
        if right == ("const", 0): return left
    elif op == "sub":
        if right == ("const", 0): return left
        if left == right: return ("const", 0)
    elif op == "mul":
        if left == ("const", 0) or right == ("const", 0): return ("const", 0)
        if left == ("const", 1): return right
        if right == ("const", 1): return left
    elif op == "and":
        if left == ("const", 0) or right == ("const", 0): return ("const", 0)
        if left == ("const", mask): return right
        if right == ("const", mask): return left
        if left == right: return left
    elif op == "or":
        if left == ("const", 0): return right
        if right == ("const", 0): return left
        if left == ("const", mask) or right == ("const", mask): return ("const", mask)
        if left == right: return left
    elif op == "xor":
        if left == ("const", 0): return right
        if right == ("const", 0): return left
        if left == right: return ("const", 0)
    return rebuilt
