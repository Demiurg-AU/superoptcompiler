import os
import unittest
from unittest.mock import patch
from optimizer.search_v021 import search, cost, proof, _pass_cache, alternatives
from frontend.multivar import parse_expression
from verifier.integer_width import prove_width

P=("x","y")
def expr(s,p=P): return parse_expression(s,p)

class SearchV021(unittest.TestCase):
    def test_multivar_synthesis(self):
        for width in (32,64):
            source=expr("(x|y)-(x&y)")
            results,trace=search(source,P,width,seconds=5,max_candidates=20000)
            self.assertIn(expr("x^y"),results)
            self.assertTrue(any(a["method"]=="cegis" and a["proof"]["verdict"]=="PASS"
                                for a in trace["proof_attempts"]))
            for n in results:
                self.assertEqual(prove_width(source,n,P,width)["verdict"],"PASS")

    def test_critical_chain(self):
        p=("x","y","z")
        source=expr("((x+y)+z)+1",p)
        variants=alternatives(source)
        self.assertTrue(any(cost(n)<cost(source) for n in variants))
        for n in variants:
            self.assertEqual(prove_width(source,n,p,32)["verdict"],"PASS")

    def test_cache_and_negative(self):
        _pass_cache.cache_clear()
        a,b=expr("x+y"),expr("y+x")
        with patch("optimizer.search_v021.prove_width",wraps=prove_width) as spy:
            for w in (32,64):
                self.assertEqual(proof(a,b,P,w)["verdict"],"PASS")
                self.assertEqual(proof(a,b,P,w)["verdict"],"PASS")
            self.assertEqual(spy.call_count,2)
            for _ in range(2):
                self.assertEqual(proof(a,expr("x-y"),P,32)["verdict"],"FAIL")
            self.assertEqual(spy.call_count,4)
        with patch("optimizer.search_v021.prove_width",return_value={"verdict":"ABSTAIN"}):
            self.assertEqual(proof(a,expr("x*y"),P,32)["verdict"],"ABSTAIN")

    def test_budget(self):
        _,trace=search(expr("x+y"),P,32,max_candidates=0,seconds=0)
        self.assertEqual(trace["enumerated"],0)
        self.assertEqual(trace["proof_attempts"],[])

    @unittest.skipUnless(os.environ.get("SUPEROPT_V021_EGRAPH"),"new engine not selected")
    def test_real_egraph(self):
        _,trace=search(expr("(x+y)*x"),P,64,seconds=5)
        self.assertGreaterEqual(trace["egraph_extracted"],1)

if __name__=="__main__": unittest.main()
