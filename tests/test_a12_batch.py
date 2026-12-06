import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from runtime import scalar_session as s
from test_a12_scalar_session import fake_request, fake_compile

class BatchContract(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name); self.session=s.ScalarCompileSession()
        for name,kw in [('_request',{'side_effect':fake_request}),('_compile',{'side_effect':fake_compile}),('_context',{'return_value':'A'})]:
            p=patch.object(s,name,**kw); setattr(self,name,p.start()); self.addCleanup(p.stop)
        self.seed=self.session.compile('x+1',('x',),self.root/'seed')
        self._context.reset_mock(); self._compile.reset_mock()
        self.req=('x + 1',('x',),'verified')
    def batch(self,reqs=None):
        return self.session.reuse_batch([self.req]*4 if reqs is None else reqs,self.root/'batch')
    def test_batch_hits(self):
        (self.root/'seed/program.so').write_bytes(b'evil')
        reports=self.batch()
        self.assertEqual(self._context.call_count,2); self._compile.assert_not_called()
        self.assertEqual(len(reports),4)
        manifest=json.loads((self.root/'batch/results/BATCH.json').read_text())
        self.assertEqual(manifest['items'],4)
        for r in reports:
            self.assertEqual(r['session_reuse']['status'],'BATCH_HIT')
            self.assertFalse(r['session_reuse']['new_proof'])
            self.assertEqual(r['native_sha256'],self.seed['native_sha256'])
            self.assertEqual(Path(r['native_binary']).read_bytes(),b'native')
    def test_miss_atomic(self):
        with self.assertRaisesRegex(LookupError,'BATCH_CACHE_MISS'):
            self.batch([self.req,('x+2',('x',),'verified')])
        self.assertFalse((self.root/'batch').exists()); self._compile.assert_not_called()
    def test_pre_context_drift(self):
        self._context.return_value='B'
        with self.assertRaisesRegex(RuntimeError,'BATCH_CONTEXT_CHANGED'):
            self.batch()
        self.assertFalse((self.root/'batch').exists())
    def test_post_context_drift(self):
        self._context.side_effect=['A','B']
        with self.assertRaisesRegex(RuntimeError,'BATCH_CONTEXT_CHANGED_DURING_REUSE'):
            self.batch()
        self.assertFalse((self.root/'batch').exists()); self.assertFalse(self.session._entries)
        self.assertFalse(list(self.root.glob('.superopt-batch-*')))
    def test_output_conflict(self):
        (self.root/'batch').mkdir(); (self.root/'batch/keep').write_text('keep')
        with self.assertRaises(FileExistsError): self.batch()
        self.assertEqual((self.root/'batch/keep').read_text(),'keep'); self._context.assert_not_called()
    def test_bounded(self):
        for reqs in ([],[self.req]*17):
            with self.assertRaisesRegex(ValueError,'BATCH_SIZE'): self.batch(reqs)
        self._context.assert_not_called(); self._compile.assert_not_called()
    def test_corrupt_cached_native(self):
        key=next(iter(self.session._entries)); body,records,origin=self.session._entries[key]
        self.session._entries[key]=(body,tuple((n,b'bad' if n=='program.so' else v) for n,v in records),origin)
        with self.assertRaisesRegex(RuntimeError,'BATCH_ARTIFACT_IDENTITY'): self.batch()
        self.assertFalse((self.root/'batch').exists()); self._compile.assert_not_called()
    def test_single_api_unchanged(self):
        r=self.session.compile('x + 1',('x',),self.root/'single')
        self.assertEqual(r['session_reuse']['status'],'HIT'); self.assertEqual(self._context.call_count,2)
        self._compile.assert_not_called()

if __name__=='__main__': unittest.main()
