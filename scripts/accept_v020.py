"""A12: external scalar integer fixed holdout, source-to-final proof, native paired timing."""
import ctypes
import itertools
import json
import os
from pathlib import Path
import random
import resource
import statistics
import subprocess
import time

from benchmarks.external_integer import extract, translate
from benchmarks.performance_v020 import digest, machine_bytes, interval, aggregate
from frontend.multivar import parse_expression, evaluate, verify_bidirectional
from optimizer.bridge import optimize_combined
from optimizer.multivar import normalize_fixed, run_egraph
from verifier.integer_width import prove_width, emit_width
from verifier.final_ir import compile_verified_scalar
from runtime.verified_library import load_verified

OUT = Path(os.environ['EVIDENCE']).resolve()
ROOT = Path(os.environ['SUPEROPT_ORIGINAL_ROOT']).resolve()
OLD = ROOT/'evidence/core-v0162-MhU3bnof/external-corpus.json'
TYPES = {8:ctypes.c_uint8,16:ctypes.c_uint16,32:ctypes.c_uint32,64:ctypes.c_uint64}
def run(args):
    return subprocess.check_output(list(map(str,args)), text=True, stderr=subprocess.STDOUT, timeout=120)
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')
def key(item):
    return (item['width'],parse_expression(item['expression'],tuple(item['parameters'])),tuple(item['parameters']))
def discover():
    excluded = {key(i) for i in json.loads(OLD.read_text())}
    found = {}
    roots = [ROOT/'third_party/alive2-v21', ROOT/'third_party/souper']
    extra = os.environ.get('SUPEROPT_HOLDOUT_REPO')
    if extra:
        roots.append(Path(extra).resolve())
    for repo in roots:
        if not repo.exists():
            continue
        revision = run(['git','-C',repo,'rev-parse','HEAD']).strip()
        if run(['git','-C',repo,'status','--porcelain','--untracked-files=no']).strip():
            raise RuntimeError('DIRTY_CORPUS:'+str(repo))
        for name in run(['git','-C',repo,'ls-files']).splitlines():
            if not name.endswith('.ll'):
                continue
            raw = (repo/name).read_bytes()
            for fn in extract(raw.decode(errors='replace')):
                try:
                    item = translate(fn)
                    k = key(item)
                except ValueError:
                    continue
                if k not in excluded:
                    found.setdefault(k,dict(item, repository=str(repo), revision=revision,
                        source_file=name, source_sha256=digest(raw), function=fn['name']))
    return sorted(found.values(),key=lambda i:digest(repr(key(i)).encode()))[:24]

def build(ir,reference,directory):
    directory.mkdir()
    src=directory/'input.ll'; src.write_text(ir)
    binary=directory/'kernel.so'
    # Compare every final module against original reference, not merely itself.
    def verify(a,b,p):
        import re
        layout=re.findall(r'^target datalayout = "[^"]+"$',b,re.M)
        ref=reference
        if len(layout)==1 and 'target datalayout =' not in ref:
            ref=layout[0]+'\n'+ref
        return verify_bidirectional(ref,b,p)
    start=time.monotonic()
    compile_verified_scalar(src,binary,run,verify)
    elapsed=time.monotonic()-start
    asm=run(['llvm-objdump-22','--disassemble-symbols=superopt',binary])
    (directory/'kernel.asm').write_text(asm)
    code=machine_bytes(asm)
    sha=digest(binary.read_bytes())
    return binary,sha,code,elapsed

def driver(width,arity,mode):
    typ=f'uint{width}_t'
    sig=','.join([typ]*arity)
    args=lambda v: ','.join([v,'y','z'][:arity])
    lines=[f'{v}=fn({args(v)});' for v in (['a'] if mode=='latency' else ['a','b','c','d'])]
    src=OUT/f'driver-{width}-{arity}-{mode}.c'
    so=src.with_suffix('.so')
    if not so.exists():
        src.write_text(f"""#include <stdint.h>
typedef {typ} (*kernel_t)({sig});
uint64_t benchmark(kernel_t fn,uint64_t n,uint64_t seed) {{
 {typ} a=seed,b=seed+1,c=seed+2,d=seed+3,y=seed^123,z=seed^456;
 for(uint64_t i=0;i<n;i++){{ {' '.join(lines)} y+=17; z^=y; }}
 return (uint64_t)a ^ b ^ c ^ d ^ y ^ z;
}}
""")
        run(['clang-22','-O3','-march=tigerlake','-shared','-fPIC',src,'-o',so])
    lib=load_verified(so,digest(so.read_bytes()))
    fn=lib.benchmark; fn.argtypes=[ctypes.c_void_p,ctypes.c_uint64,ctypes.c_uint64]; fn.restype=ctypes.c_uint64
    return fn

def paired(driver,a,b,n,seed):
    rng=random.Random(seed); rows=[]
    orders=[0]*10+[1]*11; rng.shuffle(orders)
    for order in orders:
        value=rng.getrandbits(64); times=[]; results=[]
        for fn in ([a,b] if order==0 else [b,a]):
            start=time.perf_counter_ns(); results.append(driver(fn,n,value)); times.append(time.perf_counter_ns()-start)
        if results[0]!=results[1]:
            raise RuntimeError('TIMED_CHECKSUM_MISMATCH')
        if order: times.reverse()
        rows.append(dict(a_ns=times[0],b_ns=times[1],seed=value,order=order))
    return rows

def measure(driver,a,b,seed,identical):
    n=10000
    while n<2000000:
        t=time.perf_counter_ns(); driver(a,n,1)
        if time.perf_counter_ns()-t>=10000000: break
        n*=2
    aa=paired(driver,a,a,n,seed)
    ab=[] if identical else paired(driver,a,b,n,seed+1)
    ratios=lambda rows:[r['a_ns']/r['b_ns'] for r in rows]
    control=interval(ratios(aa))
    noise=max(abs(1-control[0]),abs(1-control[1]))
    samples=[1.0]*21 if identical else ratios(ab)
    return dict(status='PASS' if noise<=0.05 else 'ABSTAIN_NOISE', samples=samples,
                median=statistics.median(samples), interval_95=interval(samples), aa=aa,ab=ab,noise=noise,iterations=n)

def main():
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    corpus=discover(); write(OUT/'holdout.json',corpus)
    report={'scope':'external scalar modular integers; fixed corpus; not blind independent review',
            'corpus_sha256':digest((OUT/'holdout.json').read_bytes()),'cases':[],
            'global_target_110':'NOT_PROVEN','production_release':'HOLD'}
    write(OUT/'report.json',report)
    for i,item in enumerate(corpus):
        folder=OUT/f'case-{i:02}'; folder.mkdir()
        p=tuple(item['parameters']); w=item['width']; source=parse_expression(item['expression'],p)
        ref=item['reference_llvm']; row={'id':i,'width':w,'expression':item['expression'],'candidates':[]}
        start=time.monotonic()
        baseline=build(ref,ref,folder/'llvm')
        variants=[('algebra',normalize_fixed(source))]
        try:
            egg,_=run_egraph(source,p); variants.extend([('egraph',egg),('combined',normalize_fixed(egg))])
            best,trace=optimize_combined(source,p); variants.append(('legacy_bridge',best))
            if 'legacy_engine' in trace: variants.append(('legacy_candidate',trace['legacy_engine']['candidate']))
        except Exception as exc:
            row['optimizer_abstain']=str(exc)
        seen_ast={source}; seen_code={baseline[2]}; selected=baseline
        for j,(name,node) in enumerate(variants):
            if node in seen_ast: continue
            seen_ast.add(node)
            proof=prove_width(source,node,p,w)
            record={'method':name,'candidate':node,'proof':proof}; row['candidates'].append(record)
            if proof['verdict']!='PASS': continue
            try:
                candidate=build(emit_width(node,p,w),ref,folder/f'candidate-{j}')
            except Exception as exc:
                record['rejected']=str(exc); continue
            record.update(machine_sha256=digest(candidate[2]),code_bytes=len(candidate[2]),compile_seconds=candidate[3])
            if candidate[2] in seen_code:
                record['duplicate']=True; continue
            seen_code.add(candidate[2])
            # Predeclared static ranking; baseline wins ties. No holdout timing used.
            if len(candidate[2])<len(selected[2]): selected=candidate
        row['compile_seconds']=time.monotonic()-start
        row['baseline_machine_sha256']=digest(baseline[2]); row['selected_machine_sha256']=digest(selected[2])
        row['selected_binary']=str(selected[0]); row['selected_sha256']=selected[1]
        libs=[load_verified(v[0],v[1]) for v in (baseline,selected)]
        funcs=[lib.superopt for lib in libs]
        for fn in funcs: fn.argtypes=[TYPES[w]]*len(p); fn.restype=TYPES[w]
        rng=random.Random(200+i); mask=(1<<w)-1
        inputs=list(itertools.product([0,1,mask,1<<(w-1)],repeat=len(p)))
        inputs.extend(tuple(rng.getrandbits(w) for _ in p) for _ in range(1000))
        for values in inputs:
            expected=evaluate(source,dict(zip(p,values)))&mask
            if any(fn(*values)!=expected for fn in funcs): raise RuntimeError('NATIVE_MISMATCH')
        row['native_inputs']=len(inputs); row['identical_code']=baseline[2]==selected[2]
        for mode in ('latency','throughput'):
            row[mode]=measure(driver(w,len(p),mode),*funcs,2000+i,row['identical_code'])
        report['cases'].append(row); write(OUT/'report.json',report)
        print(i,w,row['identical_code'],row['latency']['median'],row['throughput']['median'],flush=True)
    report['latency']=aggregate([r['latency'] for r in report['cases']])
    report['throughput']=aggregate([r['throughput'] for r in report['cases']])
    report['python_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['child_peak_rss_kib']=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    report['verdict']='PASS_MEASUREMENT_COMPLETED' if corpus else 'ABSTAIN_NO_HOLDOUT'
    # External-review independence and broader workloads still required.
    write(OUT/'report.json',report); print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2))
if __name__=='__main__':
    main()
