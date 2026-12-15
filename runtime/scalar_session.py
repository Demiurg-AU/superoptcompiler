"""Opt-in, process-local reuse of successful scalar compilation artifacts.

No on-disk certificate authority. Trusted process, source and system dependencies;
no cache entry is accepted from a file or from another process. Use load_verified
with the returned native digest at execution. Default compiler behavior is unchanged.
"""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import sys
import threading


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _request(expression, parameters, selection):
    from frontend.multivar import parse_expression, validate_parameters
    if selection not in ('baseline', 'verified'):
        raise ValueError('UNKNOWN_SELECTION')
    p = validate_parameters(parameters)
    return p, parse_expression(expression, p)


def _compile(expression, parameters, output, selection):
    from runtime.compiler import compile_program
    return compile_program(expression, parameters, output, 'scalar', selection)


def _context(workers=4, *, scheduling="unified"):
    # Every invocation still hashes every file, before AND after each request.
    # No metadata shortcut or persistent digest cache.
    # Deliberately fail closed without the existing pinned distribution and CPU.
    from runtime.build_info import (ROOT, provenance, _asset_requests, _system_tool_requests,
        _hash_request, _unified_hash_requests, _checked_map)
    from runtime.cpu_contract import require_cpu
    import z3
    import platform
    cpu = require_cpu()
    if scheduling not in ("unified", "phased"):
        raise ValueError("INVALID_HASH_SCHEDULING")
    distribution = provenance(ROOT)
    assets = _asset_requests(ROOT, distribution)
    tools = _system_tool_requests(distribution)
    alive = Path(os.environ['ALIVE']).resolve(strict=True)
    if alive != (ROOT/'toolchain/alive-tv').resolve(strict=True):
        raise RuntimeError('SESSION_ALIVE_PATH_MISMATCH')
    files = [ROOT/'superopt.py', ROOT/'requirements.lock', ROOT/'dependencies.lock.json']
    for directory in ('frontend', 'optimizer', 'verifier', 'runtime'):
        files.extend(sorted((ROOT/directory).rglob('*.py')))
    zr = Path(z3.__file__).resolve().parent
    zp = sorted(p for p in zr.rglob('*') if p.is_file() and
                (p.suffix == '.py' or '.so' in p.name))
    if not any('.so' in p.name for p in zp):
        raise RuntimeError('SESSION_Z3_LIBRARY_NOT_FOUND')
    from runtime.build_info import distribution_manifest_path   # C-24-A
    paths = files + zp + [distribution_manifest_path(ROOT), Path(sys.executable)]
    other = [(path, None, None, None) for path in paths]
    if scheduling == "phased":
        _checked_map(_hash_request, assets, workers)
        _checked_map(_hash_request, tools, workers)
        hashes = _checked_map(_hash_request, other, workers)
    else:
        all_hashes = _unified_hash_requests(assets + tools + other, workers)
        hashes = all_hashes[len(assets) + len(tools):]
    # Check persistent inventory changes, not a substitute for hashing bytes.
    if provenance(ROOT) != distribution or _system_tool_requests(distribution) != tools:
        raise RuntimeError("SESSION_INVENTORY_CHANGED_DURING_SCAN")
    code = {str(p.relative_to(ROOT)): h for p,h in zip(files, hashes[:len(files)])}
    zfiles = {str(p.relative_to(zr)): h for p,h in zip(zp, hashes[len(files):-2])}
    return _sha(_json({'schema':'scalar-session-v1', 'abi':'modular-u64-scalar-tigerlake',
        'distribution':distribution, 'distribution_sha256':hashes[-2],
        'code':code, 'cpu':cpu, 'python':sys.version, 'python_sha256':hashes[-1],
        'z3_version':z3.get_version_string(), 'z3_files':zfiles,
        'platform':platform.platform(), 'libc':platform.libc_ver(),
        'env':{k:os.environ.get(k) for k in ('ALIVE','PATH','LD_LIBRARY_PATH','LD_PRELOAD',
            'LD_AUDIT','PYTHONPATH','PYTHONHOME','PYTHONHASHSEED','LC_ALL','LANG','TZ',
            'SUPEROPT_ROOT','PYTHONNOUSERSITE')}}))


def _snapshot(output, report, limit):
    # A fallback is not a cacheable optimization success. Never turn unknown
    # or failed proofs into cache hits. The mandatory proof has already run.
    if report.get('verdict') != 'PASS_CODEGEN' or report.get('kind') != 'scalar':
        return None
    if report.get('selected') == 'baseline_fallback':
        return None
    if report.get('selection_requested') == 'verified' and report.get('candidate_proof') != 'PASS':
        return None
    if report.get('selected') == 'verified_candidate' and report.get('translation_proof', {}).get('verdict') != 'PASS':
        return None
    proof = report.get('final_llvm_proof', {})
    if proof.get('verdict') != 'PASS' or any(proof.get(d, {}).get('verdict') != 'PASS' for d in ('forward','reverse')):
        return None
    if Path(report['native_binary']).resolve() != output/'program.so':
        raise RuntimeError('SESSION_UNEXPECTED_NATIVE_PATH')
    records = []
    total = 0
    for p in sorted(output.rglob('*')):
        if p.is_symlink():
            raise RuntimeError('SESSION_SYMLINK_IN_OUTPUT')
        if p.is_dir() or p == output/'report.json':
            continue
        if not p.is_file():
            raise RuntimeError('SESSION_SPECIAL_FILE')
        if p.stat().st_size > limit-total:
            return None
        data = p.read_bytes()
        total += len(data)
        if total > limit:
            return None
        records.append((str(p.relative_to(output)), data))
    files = dict(records)
    if (_sha(files['program.so']) != report['native_sha256'] or
        _sha(files['final-optimized.ll']) != proof['optimized_ir_sha256']):
        raise RuntimeError('SESSION_ARTIFACT_IDENTITY')
    body = _json(report)
    if total+len(body)>limit:
        return None
    return (body, tuple(records), str(output))


class ScalarCompileSession:
    """Explicit serial session, at most eight entries by default; no disk reload."""
    def __init__(self, *, max_entries=8, max_entry_bytes=16*1024*1024):
        if type(max_entries) is not int or not 1<=max_entries<=32:
            raise ValueError('SESSION_CAPACITY')
        if type(max_entry_bytes) is not int or not 1<=max_entry_bytes<=64*1024*1024:
            raise ValueError('SESSION_ENTRY_LIMIT')
        self._entries = OrderedDict()
        self._lock = threading.Lock()
        self._identity = None
        self._max_entries = max_entries
        self._limit = max_entry_bytes

    def compile(self, expression, parameters, output, selection='verified'):
        """Return the ordinary scalar compiler report plus explicit reuse provenance."""
        output = Path(output).resolve()
        with self._lock:
            if output.exists():
                raise FileExistsError(output)
            parameters, ast = _request(expression, parameters, selection)
            try:
                context = _context()
            except Exception:
                self._entries.clear()
                self._identity = None
                raise
            if self._identity != context:
                self._entries.clear()
                self._identity = context
            key = _sha(_json({'context':context,'source':ast,'parameters':parameters,
                             'selection':selection,'kind':'scalar','width':64}))
            if key not in self._entries:
                report = _compile(expression, parameters, output, selection)
                try:
                    if _context() != context:
                        raise RuntimeError('SESSION_CONTEXT_CHANGED_DURING_COMPILE')
                    if (_json(report.get('source')) != _json(ast) or
                        _json(report.get('parameters')) != _json(parameters) or
                        report.get('selection_requested') != selection):
                        raise RuntimeError('SESSION_REPORT_CONTRACT_MISMATCH')
                    snapshot = _snapshot(output, report, self._limit)
                except Exception as exc:
                    self._entries.clear()
                    self._identity = None
                    report = dict(report, verdict='HOLD', session_error=str(exc))
                    (output/'report.json').write_bytes(_json(report)+b'\n')
                    raise
                report = json.loads(_json(report))
                report['session_reuse'] = {'status':'MISS_STORED' if snapshot is not None else 'MISS_NOT_CACHEABLE',
                    'key':key,'context_sha256':context,'new_proof':True}
                if snapshot is not None:
                    self._entries[key] = snapshot
                    while len(self._entries)>self._max_entries:
                        self._entries.popitem(last=False)
                (output/'report.json').write_bytes(_json(report)+b'\n')
                return report
            body, records, origin = self._entries[key]
            report = json.loads(body)
            # Bytes in records are immutable and originate only from this
            # session's completed compile. No file in the old output is read.
            if _sha(dict(records)['program.so']) != report['native_sha256']:
                raise RuntimeError('SESSION_MEMORY_IDENTITY')
            output.mkdir(parents=True, exist_ok=False)
            for name, data in records:
                target = output/name
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(data)
            try:
                if _context() != context:
                    raise RuntimeError('SESSION_CONTEXT_CHANGED_DURING_REUSE')
            except Exception:
                self._entries.clear()
                self._identity = None
                # No PASS report is published for this partial output.
                raise
            report.update(expression=expression, native_binary=str(output/'program.so'))
            report['session_reuse']={'status':'HIT','key':key,'context_sha256':context,
                'new_proof':False,'original_output':origin,'scope':'trusted same-process exact AST and context'}
            with (output/'report.json').open('xb') as stream:
                stream.write(_json(report)+b'\n')
            self._entries.move_to_end(key)
            return report

    def reuse_batch(self, requests, output):
        """Opt-in transaction of 1..16 *already cached* BV64 requests.

        Each item is (expression, parameters, selection). All must be hits in
        this session. Two full context scans bracket the entire transaction,
        not individual items. Trusted process and private output parent only;
        this does not protect against transient changes restored between scans.
        No compile/proof, disk-cache import, or automatic fallback on a miss.
        On success reports are published together under output/results/.
        """
        import tempfile
        from itertools import islice

        items = list(islice(iter(requests), 17))
        if not 1 <= len(items) <= 16:
            raise ValueError('BATCH_SIZE')
        output = Path(output).absolute()
        parent = output.parent.resolve(strict=True)
        output = parent / output.name
        if output.name in ('.', '..') or not parent.is_dir():
            raise ValueError('BATCH_OUTPUT')
        with self._lock:
            if os.path.lexists(output):
                raise FileExistsError(output)
            try:
                context = _context()
                if self._identity != context:
                    raise RuntimeError('BATCH_CONTEXT_CHANGED')
                prepared = []
                total = 0
                for expression, parameters, selection in items:
                    parameters, ast = _request(expression, parameters, selection)
                    key = _sha(_json({'context':context,'source':ast,
                                      'parameters':parameters,'selection':selection,
                                      'kind':'scalar','width':64}))
                    if key not in self._entries:
                        raise LookupError('BATCH_CACHE_MISS')
                    body, records, origin = self._entries[key]
                    report = json.loads(body)
                    if (_json(report.get('source')) != _json(ast) or
                        _json(report.get('parameters')) != _json(parameters) or
                        report.get('selection_requested') != selection):
                        raise RuntimeError('BATCH_REPORT_CONTRACT')
                    files = dict(records)
                    if (_sha(files['program.so']) != report['native_sha256'] or
                        _sha(files['final-optimized.ll']) != report['final_llvm_proof']['optimized_ir_sha256']):
                        raise RuntimeError('BATCH_ARTIFACT_IDENTITY')
                    total += len(body) + sum(len(data) for _, data in records)
                    if total > 64*1024*1024:
                        raise ValueError('BATCH_BYTES_LIMIT')
                    prepared.append((expression, key, report, records, origin))
                with tempfile.TemporaryDirectory(prefix='.superopt-batch-', dir=parent) as tmp:
                    payload = Path(tmp)/'results'
                    payload.mkdir(mode=0o700)
                    reports = []
                    for i,(expression,key,report,records,origin) in enumerate(prepared):
                        dest = payload/str(i)
                        dest.mkdir()
                        for name,data in records:
                            target = dest/name
                            target.parent.mkdir(parents=True,exist_ok=True)
                            with target.open('xb') as stream:
                                stream.write(data)
                        report.update(expression=expression,
                                      native_binary=str(output/'results'/str(i)/'program.so'))
                        report['session_reuse'] = {'status':'BATCH_HIT','key':key,
                            'context_sha256':context,'new_proof':False,'original_output':origin,
                            'scope':'trusted same-process exact AST; batch boundary checks'}
                        (dest/'report.json').write_bytes(_json(report)+b'\n')
                        reports.append(report)
                    if _context() != context:
                        raise RuntimeError('BATCH_CONTEXT_CHANGED_DURING_REUSE')
                    manifest = {'verdict':'PASS_BATCH_REUSE','schema':'scalar-batch-v1',
                        'context_sha256':context,'items':len(reports),'context_scans':2,
                        'scope':'one transaction; no independent per-item scan',
                        'report_sha256':[_sha((payload/str(i)/'report.json').read_bytes())
                                         for i in range(len(reports))]}
                    (payload/'BATCH.json').write_bytes(_json(manifest)+b'\n')
                    # Exclusive reservation, then atomic publication of the
                    # results directory. A failed/interrupted transaction has
                    # no results/BATCH.json. No existing root is overwritten.
                    output.mkdir(mode=0o700,exist_ok=False)
                    try:
                        os.rename(payload, output/'results')
                    except Exception:
                        output.rmdir()
                        raise
                    for _,key,_,_,_ in prepared:
                        self._entries.move_to_end(key)
                    return reports
            except Exception:
                self._entries.clear()
                self._identity = None
                raise
