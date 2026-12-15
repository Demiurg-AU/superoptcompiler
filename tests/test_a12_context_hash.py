"""R6: exercise real file hashing and existing guards without external tools."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch
from runtime import build_info as b, scalar_session as s
from runtime import cpu_contract


class ContextHash(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.toolroot = self.root/'bin'
        self.toolroot.mkdir()
        self.assets = {'alive2_sha256':'toolchain/alive-tv',
                       'egraph_sha256':'engine/egraph/target/release/superopt-egraph',
                       'dispatch_policy_sha256':'runtime/assets/dispatch-policy.json',
                       'baseline_sha256':'runtime/assets/llvm_baseline/kernel.so'}
        data = {'version':b.VERSION, 'system_tools':{}}
        for field, name in self.assets.items():
            p = self.write(name, b'asset\x00')
            data[field] = b.digest(p)
        for name in b.SYSTEM_TOOLS:
            p = self.write('bin/'+name,b'#!/bin/sh\nexit 0\n')
            p.chmod(0o700)
            data['system_tools'][name]={'path':str(p.resolve()),'sha256':b.digest(p)}
        self.write('DISTRIBUTION.json',json.dumps(data).encode())
        for name in ('superopt.py','requirements.lock','dependencies.lock.json',
                     'frontend/f.py','optimizer/o.py','verifier/v.py','runtime/r.py'):
            self.write(name,b'fixture\n')
        z = self.write('z3/__init__.py',b'fixture')
        self.write('z3/lib/libz3.so',b'z3-bytes')
        fake = types.SimpleNamespace(__file__=str(z), get_version_string=lambda:'fixture')
        for p in (patch.object(b,'ROOT',self.root),
                  patch.object(cpu_contract,'require_cpu',return_value={'verdict':'PASS'}),
                  patch.dict(sys.modules,{'z3':fake}),
                  patch.dict(os.environ,{'ALIVE':str(self.root/self.assets['alive2_sha256']),
                                         'PATH':str(self.toolroot)})):
            p.start(); self.addCleanup(p.stop)
        # C-29: the fixture tree is the installation here; an operator-level manifest override (OWNER-NATIVE-04)
        # must not replace the fixture's own DISTRIBUTION.json
        saved = os.environ.pop('SUPEROPT_DISTRIBUTION_MANIFEST', None)
        if saved is not None:
            self.addCleanup(os.environ.__setitem__, 'SUPEROPT_DISTRIBUTION_MANIFEST', saved)

    def write(self, name, data):
        p = self.root/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(data)
        return p

    def test_digest_identity_and_coverage(self):
        counts = Counter(); lock=threading.Lock(); original=b.digest
        def counted(p):
            with lock: counts[str(p)] += 1
            return original(p)
        with patch.object(b,'digest',side_effect=counted):
            a=s._context(1); serial=counts.copy(); counts.clear()
            self.assertEqual(a,s._context(4))
            self.assertEqual(serial,counts)
            self.assertEqual(len([x for x in counts if x.startswith(str(self.toolroot)+'/')]),13)
            self.assertIn(str(self.root/'z3/lib/libz3.so'),counts)
            self.assertIn(sys.executable,counts)
            self.assertIn(str(self.root/'DISTRIBUTION.json'),counts)

    def test_tool_same_size_and_mtime_tamper(self):
        p=self.toolroot/'z3'; st=p.stat()
        p.write_bytes(b'#!/bin/sh\nexit 1\n'); os.utime(p,ns=(st.st_atime_ns,st.st_mtime_ns))
        for workers in (1,4):
            with self.assertRaisesRegex(RuntimeError,'TOOLCHAIN_DRIFT:IDENTITY:z3'):
                s._context(workers)

    def test_asset_tamper(self):
        self.write(self.assets['alive2_sha256'],b'asset\x01')
        with self.assertRaisesRegex(RuntimeError,'ASSET_INTEGRITY_FAILURE'):
            s._context(4)

    def test_context_drift_source_and_z3(self):
        a=s._context(4)
        self.write('runtime/r.py',b'changed\n')
        c=s._context(4); self.assertNotEqual(a,c); self.assertEqual(c,s._context(1))
        self.write('z3/lib/libz3.so',b'z3-other')
        d=s._context(4); self.assertNotEqual(c,d); self.assertEqual(d,s._context(1))

    def test_missing_tool_and_invalid_inventory(self):
        (self.toolroot/'opt-22').unlink()
        with self.assertRaisesRegex(RuntimeError,'TOOLCHAIN_DRIFT:MISSING_OR_INVALID:opt-22'):
            s._context(4)
        p=self.root/'DISTRIBUTION.json'; data=json.loads(p.read_text()); del data['system_tools']['opt-22']
        p.write_text(json.dumps(data))
        with self.assertRaisesRegex(RuntimeError,'TOOLCHAIN_DRIFT:INVALID_INVENTORY'):
            s._context(4)

    def test_invalid_workers_rejected(self):
        for workers in (0,5,True):
            with self.assertRaisesRegex(ValueError,'INVALID_HASH_WORKERS'):
                s._context(workers)

    def test_phased_unified_digest_and_coverage(self):
        counts = Counter(); lock = threading.Lock(); original = b.digest
        def counted(p):
            with lock: counts[str(p)] += 1
            return original(p)
        with patch.object(b, 'digest', side_effect=counted):
            a = s._context(4, scheduling='phased')
            expected = counts.copy(); counts.clear()
            self.assertEqual(a, s._context(4, scheduling='unified'))
            self.assertEqual(counts, expected)
        with self.assertRaisesRegex(ValueError, 'INVALID_HASH_SCHEDULING'):
            s._context(4, scheduling='unknown')

    def test_large_first_order_and_result_mapping(self):
        small = self.write('small', b'a')
        big = self.write('big', b'b' * 100)
        other = self.write('other', b'a')
        requests = [(p, None, None, None) for p in (small, big, other, small)]
        seen = []; original = b.digest
        def track(p):
            seen.append(p); return original(p)
        with patch.object(b, 'digest', side_effect=track):
            values = b._unified_hash_requests(requests, 1)
        self.assertEqual(seen, [big, small, other, small])
        self.assertEqual(values, [original(x[0]) for x in requests])

    def test_identical_z3_copies_remain_independent(self):
        p = self.write('z3/lib/libz3.so.5.4', b'z3-bytes')
        before = s._context(4)
        st = p.stat()
        p.write_bytes(b'Z3-bytes'); os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
        after = s._context(4)
        self.assertNotEqual(before, after)
        self.assertEqual(after, s._context(4, scheduling='phased'))

    def test_persistent_manifest_change_during_scan(self):
        original = b.digest; changed = False
        def digest(p):
            nonlocal changed
            value = original(p)
            if Path(p) == self.root/'superopt.py' and not changed:
                changed = True
                m = self.root/'DISTRIBUTION.json'
                data = json.loads(m.read_text()); data['drift'] = True
                m.write_text(json.dumps(data))
            return value
        with patch.object(b, 'digest', side_effect=digest):
            with self.assertRaisesRegex(RuntimeError, 'SESSION_INVENTORY_CHANGED_DURING_SCAN'):
                s._context(4)


if __name__=='__main__': unittest.main()
