"""External holdout and research portfolio. No timing-based selection."""
import os
import sys
from pathlib import Path
# The reusable v020 driver reads these environment variables at import.
import accept_v020 as old
from benchmarks.search_v0201 import partition, assembly_body, mca_rank, choose
from optimizer.bridge import rename
from optimizer.polynomial import variables_used, polynomial, reconstruct, polynomial_candidate
from optimizer.cegis import synthesize
from optimizer.parametric import synthesize_parameters
from optimizer.machine import demanded_bits
from optimizer.multivar import normalize_fixed, run_egraph
from verifier.integer_width import emit_width, prove_width
from benchmarks.performance_v020 import digest, aggregate

OUT=old.OUT
ROOT=old.ROOT

def discover():
    import collections
    prior=[old.OLD, ROOT/'evidence/core-v020-EGmsoesf/performance/holdout.json']
    excluded={old.key(item) for path in prior for item in old.json.loads(path.read_text())}
    repo=Path(os.environ['SUPEROPT_HOLDOUT_REPO']).resolve()
    revision=old.run(['git','-C',repo,'rev-parse','HEAD']).strip()
    if old.run(['git','-C',repo,'status','--porcelain','--untracked-files=no']).strip():
        raise RuntimeError('DIRTY_EXTERNAL_CORPUS')
    found={}; skipped=collections.Counter()
    paths=old.run(['git','-C',repo,'ls-files']).splitlines()
    for name in paths:
        if not name.endswith('.ll') or not (repo/name).is_file(): continue
        raw=(repo/name).read_bytes()
        for fn in old.extract(raw.decode(errors='replace')):
            try:
                item=old.translate(fn); key=old.key(item)
            except ValueError as exc:
                skipped[str(exc)]+=1; continue
            if key in excluded or key in found: continue
            found[key]=dict(item,repository=repo.name,revision=revision,source_file=name,
                            source_sha256=digest(raw),function=fn['name'])
    items=sorted(found.values(),key=lambda x:digest(repr(old.key(x)).encode()))
    research,holdout=partition(items)
    old.write(OUT/'corpus-inventory.json',dict(revision=revision,supported=len(items),skipped=dict(skipped),
                                                research=len(research),holdout=len(holdout)))
    old.write(OUT/'research.json',research); old.write(OUT/'holdout.json',holdout)
    return research,holdout

def portfolio(source,p,w,errors):
    if w in (32,64):
        from optimizer.search_v021 import search
        try:
            candidates, details = search(source,p,w)
            for node in candidates: yield "search_v021",node
        except Exception as exc: errors.append(["search_v021",str(exc)])
    # Include different forms even when the AST has equal or greater cost.
    yield 'cse',source
    yield 'algebra',normalize_fixed(source)
    try:
        egg,_=run_egraph(source,p)
        yield 'egraph',egg
        yield 'combined',normalize_fixed(egg)
    except Exception as exc: errors.append(['egraph',str(exc)])
    try:
        node=polynomial_candidate(source,w) if w in (32,64) else reconstruct(polynomial(source))
        if node is not None: yield 'polynomial',node
    except ValueError as exc: errors.append(['polynomial',str(exc)])
    used=variables_used(source)
    if len(used)==1:
        var=next(iter(used)); unary=rename(source,var,'x')
        for name,engine in [('cegis',lambda: synthesize(unary,max_candidates=30000,time_budget=2.0)[0]),
                            ('parametric',lambda: synthesize_parameters(unary,time_budget=3.0,max_rounds=3)[0]),
                            ('demanded_bits',lambda: demanded_bits(unary,w))]:
            try: yield name,rename(engine(),'x',var)
            except Exception as exc: errors.append([name,str(exc)])

def rank(binary):
    path=binary[0].parent
    body=assembly_body((path/'kernel.asm').read_text())
    if not body: return (0,0,0,len(binary[2]))
    asm=path/'mca.s'; asm.write_text('.text\n'+'\n'.join(body)+'\n')
    output=old.run(['llvm-mca-22','-mcpu=tigerlake','-iterations=100',asm])
    (path/'mca.log').write_text(output)
    return mca_rank(output,len(binary[2]))

def case(item,i,kind):
    folder=OUT/f'{kind}-{i:02}'; folder.mkdir()
    p=tuple(item['parameters']); w=item['width']; source=old.parse_expression(item['expression'],p)
    ref=item['reference_llvm']; start=old.time.monotonic()
    base=old.build(ref,ref,folder/'llvm')
    baseline=dict(machine=base[2],proof='PASS',rank=rank(base),binary=base,method='llvm')
    records=[]; errors=[]; variants=[]; seen_ast=set(); seen_machine={base[2]}
    for j,(method,node) in enumerate(portfolio(source,p,w,errors)):
        if node in seen_ast: continue
        seen_ast.add(node)
        proof=prove_width(source,node,p,w)
        record=dict(method=method,candidate=node,proof=proof); records.append(record)
        if proof['verdict']!='PASS': continue
        try:
            candidate=old.build(emit_width(node,p,w),ref,folder/f'candidate-{j}')
            record['machine_sha256']=digest(candidate[2])
            if candidate[2] in seen_machine:
                record['duplicate']=True; continue
            seen_machine.add(candidate[2])
            costs=rank(candidate); record['rank']=costs
            variants.append(dict(machine=candidate[2],proof='PASS',rank=costs,binary=candidate,method=method))
        except Exception as exc: record['rejected']=str(exc)
    winner=choose(baseline,variants); selected=winner['binary']
    row=dict(id=i,width=w,expression=item['expression'],candidates=records,errors=errors,
             selected=winner['method'],baseline_rank=baseline['rank'],selected_rank=winner['rank'],
             unique_machine=len(seen_machine),compile_seconds=old.time.monotonic()-start,
             identical_code=base[2]==selected[2])
    libs=[old.load_verified(v[0],v[1]) for v in (base,selected)]
    funcs=[lib.superopt for lib in libs]
    for fn in funcs: fn.argtypes=[old.TYPES[w]]*len(p); fn.restype=old.TYPES[w]
    rng=old.random.Random(201+i); mask=(1<<w)-1
    inputs=list(old.itertools.product([0,1,mask,1<<(w-1)],repeat=len(p)))
    inputs.extend(tuple(rng.getrandbits(w) for _ in p) for _ in range(1000))
    for values in inputs:
        expected=old.evaluate(source,dict(zip(p,values)))&mask
        if any(fn(*values)!=expected for fn in funcs): raise RuntimeError('NATIVE_MISMATCH')
    row['native_inputs']=len(inputs)
    for mode in ('latency','throughput'):
        if row['identical_code']:
            row[mode]=dict(status='PASS',samples=[1.0]*21,median=1.0,interval_95=[1.0,1.0],
                           basis='IDENTICAL_MACHINE_CODE_NO_TIMING')
        else:
            row[mode]=old.measure(old.driver(w,len(p),mode),*funcs,2100+i,False)
    return row

def main():
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    research,holdout=discover()
    report=dict(scope='external scalar modular integer; deterministic file split; not blind independent review',
                global_target_110='NOT_PROVEN',production_release='HOLD',research=[],holdout=[])
    old.write(OUT/'report.json',report)
    for kind,items in [('research',research),('holdout',holdout)]:
        for i,item in enumerate(items):
            row=case(item,i,kind); report[kind].append(row)
            old.write(OUT/'report.json',report)
            print(kind,i,row['selected'],row['unique_machine'],row['latency']['median'],row['throughput']['median'],flush=True)
    for mode in ('latency','throughput'):
        report[mode]=aggregate([r[mode] for r in report['holdout']])
    report['verdict']='PASS_MEASUREMENT_COMPLETED' if holdout else 'ABSTAIN_NO_HOLDOUT'
    old.write(OUT/'report.json',report)
    print(old.json.dumps({k:v for k,v in report.items() if k not in ('research','holdout')},indent=2))
if __name__=='__main__': main()
