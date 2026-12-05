"""R1 proposals are not certificates; v020 still owns all acceptance."""
import json
import random
import unittest

from benchmarks.performance_v020 import digest, frozen_holdout
from frontend.multivar import parse_expression, evaluate
from optimizer.polynomial import polynomial, polynomial_candidate
from verifier.integer_width import prove_width

P = ("x","y","z")

class A12Integration(unittest.TestCase):
    def test_cross_terms(self):
        src = parse_expression("(x+y)*(x+z)-x*x-x*(y+z)",P)
        target = parse_expression("y*z",P)
        for width in (32,64):
            self.assertEqual(polynomial_candidate(src,width),target)
            self.assertEqual(prove_width(src,target,P,width)["verdict"],"PASS")

    def test_width_isolation(self):
        src = parse_expression("x*4294967295+x+y",P)
        target = parse_expression("y",P)
        self.assertEqual(polynomial_candidate(src,32),target)
        self.assertNotEqual(polynomial_candidate(src,64),target)
        self.assertNotEqual(polynomial(src,32),polynomial(src,64))
        self.assertEqual(prove_width(src,target,P,32)["verdict"],"PASS")
        self.assertEqual(prove_width(src,target,P,64)["verdict"],"FAIL")

    def test_nonpoly_and_other_widths(self):
        src=parse_expression("x^y",P)
        self.assertIsNone(polynomial_candidate(src,64))
        src=parse_expression("(x+y)*(x+z)-x*x-x*(y+z)",P)
        for width in (8,16):
            self.assertIsNone(polynomial_candidate(src,width))

    def test_modular_differential(self):
        rng=random.Random(1202)
        for expr in ("(x+y)*(x+z)-x*x-x*(y+z)", "x*y+x*z-(y+z)*(x-1)", "x*4294967295+x+y"):
            src=parse_expression(expr,P)
            for width in (32,64):
                target=polynomial_candidate(src,width)
                if target is None:
                    continue
                mask=(1<<width)-1
                for _ in range(128):
                    values={p:rng.getrandbits(width) for p in P}
                    self.assertEqual(evaluate(src,values)&mask,evaluate(target,values)&mask)

    def test_frozen_bytes(self):
        corpus=[dict(width=32,parameters=["x"],expression=f"x+{i}",reference_llvm="fixture") for i in range(8)]
        raw=json.dumps(corpus).encode()
        self.assertEqual(frozen_holdout(raw,digest(raw)),corpus)
        with self.assertRaisesRegex(ValueError,"HOLDOUT_HASH_MISMATCH"):
            frozen_holdout(raw+b" ",digest(raw))
        short=json.dumps(corpus[:7]).encode()
        with self.assertRaisesRegex(ValueError,"INCOMPLETE_HOLDOUT"):
            frozen_holdout(short,digest(short))
