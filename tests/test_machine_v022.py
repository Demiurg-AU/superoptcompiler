import tempfile
import unittest
from pathlib import Path
from frontend.multivar import parse_expression
from optimizer.machine_v022 import encode,decode,prove_code,search_machine,pareto,key,cache_write
P=('x','y')
class MachineV022(unittest.TestCase):
    def test_proof_and_wrong_op(self):
        src=parse_expression('x+y',P)
        for w in (32,64):
            for op in ('add','lea'):
                code=encode([('mov',0,7),(op,0,6)],w)
                self.assertEqual(prove_code(src,code,w,P)['verdict'],'PASS')
            wrong=encode([('mov',0,7),('sub',0,6)],w)
            self.assertEqual(prove_code(src,wrong,w,P)['verdict'],'FAIL')
    def test_decoder_rejects(self):
        for code in (b'\xc3',b'\x89\x38\xc3',b'\x89\xf8\xc3\x90',b'\x01\xf0\xc3',b'\xeb\x00\xc3'):
            with self.assertRaises(ValueError): decode(code,32,P)
        with self.assertRaises(ValueError): decode(encode([('mov',0,7)],32),64,P)
    def test_search_cache_and_budget(self):
        src=parse_expression('x+y',P)
        with tempfile.TemporaryDirectory() as d:
            k=key(src,32,P); wrong=encode([('mov',0,7),('sub',0,6)],32)
            cache_write(Path(d)/f'{k}.json',k,[wrong])
            codes,trace=search_machine(src,P,32,cache_dir=d,budget=100,seconds=5)
            self.assertTrue(codes); self.assertNotIn(wrong,codes)
            self.assertEqual(len(codes),len(set(codes)))
            codes2,trace2=search_machine(src,P,32,cache_dir=d,budget=100,seconds=5)
            self.assertTrue(any(r['origin']=='cache_revalidated' and r['proof']['verdict']=='PASS' for r in trace2['proofs']))
            self.assertEqual(search_machine(src,P,32,budget=0)[1]['enumerated'],0)
    def test_pareto(self):
        rows=[dict(cost=c) for c in ([2,2,2],[2,2,2],[1,3,2],[3,3,3])]
        self.assertEqual(pareto(rows),[rows[0],rows[2]])
