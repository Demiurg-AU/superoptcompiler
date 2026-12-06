import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from runtime import scalar_session as s


def fake_request(expr, params, selection):
    return tuple(params), ('fixture', expr.replace(' ', ''))


def fake_compile(expr, params, output, selection):
    output.mkdir()
    (output/'program.so').write_bytes(b'native')
    (output/'final-optimized.ll').write_bytes(b'final')
    (output/'proof.log').write_bytes(b'fixture proof')
    report={'expression':expr,'source':fake_request(expr,params,selection)[1],'parameters':params,'kind':'scalar','selection_requested':selection,'selected':'baseline',
            'candidate_proof':'PASS','verdict':'PASS_CODEGEN', 'native_binary':str(output/'program.so'),
            'native_sha256':hashlib.sha256(b'native').hexdigest(),
            'final_llvm_proof':{'verdict':'PASS','forward':{'verdict':'PASS'},'reverse':{'verdict':'PASS'},
                                'optimized_ir_sha256':hashlib.sha256(b'final').hexdigest()}}
    (output/'report.json').write_text('{}')
    return report


class SessionContract(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        for name,kw in [('_request',{'side_effect':fake_request}),('_compile',{'side_effect':fake_compile}),('_context',{'return_value':'A'})]:
            p=patch.object(s,name,**kw); setattr(self,name,p.start()); self.addCleanup(p.stop)
        self.session=s.ScalarCompileSession()

    def call(self,n,expr='x+1',params=('x',),selection='verified'):
        return self.session.compile(expr,params,self.root/str(n),selection)

    def test_exact_reuse_and_original_mutation(self):
        a=self.call(1); self.assertEqual(a['session_reuse']['status'],'MISS_STORED')
        (self.root/'1/program.so').write_bytes(b'evil')
        (self.root/'1/proof.log').unlink()
        b=self.call(2,'x + 1'); self.assertEqual(b['session_reuse']['status'],'HIT')
        self.assertEqual(b['native_sha256'],a['native_sha256'])
        self.assertEqual((self.root/'2/program.so').read_bytes(),b'native')
        self.assertEqual((self.root/'2/proof.log').read_bytes(),b'fixture proof')
        self.assertFalse(b['session_reuse']['new_proof']); self.assertEqual(self._compile.call_count,1)

    def test_contract_misses(self):
        self.call(1); self.call(2,'x+2'); self.call(3,params=('x','y')); self.call(4,selection='baseline')
        self.assertEqual(self._compile.call_count,4)

    def test_context_drift(self):
        self.call(1); self._context.return_value='B'; self.call(2); self._context.return_value='A'; self.call(3)
        self.assertEqual(self._compile.call_count,3)

    def test_context_failure_and_existing_output(self):
        self.call(1)
        with self.assertRaises(FileExistsError): self.call(1)
        self._context.side_effect=RuntimeError('toolchain drift')
        with self.assertRaisesRegex(RuntimeError,'toolchain drift'): self.call(2)
        self.assertFalse((self.root/'2').exists())

    def test_noncacheable_fallback(self):
        def fallback(*a):
            r=fake_compile(*a); r['selected']='baseline_fallback'; return r
        self._compile.side_effect=fallback
        self.assertEqual(self.call(1)['session_reuse']['status'],'MISS_NOT_CACHEABLE')
        self.call(2); self.assertEqual(self._compile.call_count,2)

    def test_artifact_mismatch_rejected(self):
        def corrupt(*a):
            r=fake_compile(*a); (a[2]/'program.so').write_bytes(b'bad'); return r
        self._compile.side_effect=corrupt
        with self.assertRaisesRegex(RuntimeError,'SESSION_ARTIFACT_IDENTITY'): self.call(1)
        self._compile.side_effect=fake_compile
        self.assertEqual(self.call(2)['session_reuse']['status'],'MISS_STORED')

    def test_bounded_and_no_cross_session(self):
        self.session=s.ScalarCompileSession(max_entries=1)
        self.call(1); self.call(2,'x+2'); self.call(3)
        self.session=s.ScalarCompileSession(); self.call(4)
        self.assertEqual(self._compile.call_count,4)

    def test_context_changed_during_compile(self):
        self._context.side_effect=['A','B']
        with self.assertRaisesRegex(RuntimeError,'SESSION_CONTEXT_CHANGED'): self.call(1)
        self.assertIn('HOLD',(self.root/'1/report.json').read_text())
        self._context.side_effect=None; self._context.return_value='A'
        self.assertEqual(self.call(2)['session_reuse']['status'],'MISS_STORED')

    def test_context_changed_during_hit(self):
        self.call(1)
        self._context.side_effect=['A','B']
        with self.assertRaisesRegex(RuntimeError,'SESSION_CONTEXT_CHANGED_DURING_REUSE'): self.call(2)
        self.assertFalse((self.root/'2/report.json').exists())

    def test_wrong_report_contract(self):
        def wrong(*a):
            r=fake_compile(*a); r['source']=('fixture','wrong'); return r
        self._compile.side_effect=wrong
        with self.assertRaisesRegex(RuntimeError,'SESSION_REPORT_CONTRACT_MISMATCH'): self.call(1)

    def test_capacity_bytes(self):
        self.session=s.ScalarCompileSession(max_entry_bytes=1)
        self.assertEqual(self.call(1)['session_reuse']['status'],'MISS_NOT_CACHEABLE')
        self.call(2); self.assertEqual(self._compile.call_count,2)

    def test_incomplete_final_proof_not_cached(self):
        def incomplete(*a):
            r=fake_compile(*a); r['final_llvm_proof']['reverse']['verdict']='ABSTAIN'; return r
        self._compile.side_effect=incomplete
        self.assertEqual(self.call(1)['session_reuse']['status'],'MISS_NOT_CACHEABLE')
        self.call(2); self.assertEqual(self._compile.call_count,2)

if __name__=='__main__': unittest.main()
