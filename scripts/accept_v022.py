"""Experimental native machine search; development only, never global acceptance."""
import os
import re
import shutil
from pathlib import Path
import accept_v020 as old
import accept_v0201 as portfolio
from optimizer.machine_v022 import search_machine, prove_code, pareto
from verifier.integer_width import emit_width
from benchmarks.performance_v020 import digest, machine_bytes

def direct(code, source, p, w, folder):
    folder.mkdir()
    asm=folder/'kernel.s'
    asm.write_text('.text\n.globl superopt\n.type superopt,@function\nsuperopt:\n.byte '+','.join(map(str,code))+'\n.size superopt,.-superopt\n.section .note.GNU-stack,"",@progbits\n')
    binary=folder/'kernel.so'
    old.run(['clang-22','-shared','-fPIC','-nostdlib','-Wl,-z,noexecstack',asm,'-o',binary])
    dis=old.run(['llvm-objdump-22','--disassemble-symbols=superopt',binary])
    (folder/'kernel.asm').write_text(dis)
    actual=machine_bytes(dis)
    if actual!=code: raise RuntimeError('LINKED_BYTES_MISMATCH')
    proof=prove_code(source,actual,w,p)
    old.write(folder/'machine-proof.json',proof)
    if proof['verdict']!='PASS': raise RuntimeError('MACHINE_PROOF_REQUIRED')
    return binary,digest(binary.read_bytes()),actual,0

def cost(binary):
    throughput,_,_,size=portfolio.rank(binary)
    path=binary[0].parent
    if not (path/'mca.s').exists(): raise RuntimeError('MCA_EMPTY')
    raw=old.run(['llvm-mca-22','-mcpu=tigerlake','-iterations=1',path/'mca.s'])
    (path/'mca-single.log').write_text(raw)
    match=re.search(r'^Total Cycles:\s+(\d+)',raw,re.M)
    if not match or throughput<=0: raise RuntimeError('MCA_MISSING')
    return [int(match[1]),throughput,size]

def main():
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    report=dict(scope='development only; register-only SysV BV32/BV64',
                global_target_110='NOT_PROVEN',production_release='HOLD',cases=[])
    cases=[('(x+y)*(x+z)-x*x-x*(y+z)',('x','y','z')),
           ('(x^y)+2*(x&y)',('x','y')),
           ('(x|y)-(x&y)',('x','y')),
           ('x*y+x*z',('x','y','z'))]
    for w in (32,64):
        for expression,p in cases:
            i=len(report['cases']); folder=old.OUT/f'case-{i:02}'; folder.mkdir()
            source=old.parse_expression(expression,p); ref=emit_width(source,p,w)
            base=old.build(ref,ref,folder/'llvm')
            errors=[]; seeds=[node for _,node in portfolio.portfolio(source,p,w,errors)]
            codes,trace=search_machine(source,p,w,seeds,os.environ['SUPEROPT_MACHINE_CACHE'])
            if not codes: raise RuntimeError('NO_MACHINE_WITNESS:'+expression)
            rows=[dict(method='llvm',cost=cost(base),binary=base)]
            seen={base[2]}; duplicates=0
            for j,code in enumerate(codes):
                if code in seen: duplicates+=1; continue
                seen.add(code)
                binary=direct(code,source,p,w,folder/f'machine-{j}')
                rows.append(dict(method=f'machine-{j}',cost=cost(binary),binary=binary))
            # Baseline wins ties, primary objective modeled single-block completion.
            front=pareto(rows)
            winner=min(front,key=lambda r:(r['cost'],r['method']!='llvm'))
            selected=winner['binary']
            libs=[old.load_verified(v['binary'][0],v['binary'][1]) for v in rows]
            funcs=[lib.superopt for lib in libs]
            for fn in funcs: fn.argtypes=[old.TYPES[w]]*len(p); fn.restype=old.TYPES[w]
            rng=old.random.Random(2200+i); mask=(1<<w)-1
            inputs=list(old.itertools.product([0,1,mask,1<<(w-1)],repeat=len(p)))
            inputs.extend(tuple(rng.getrandbits(w) for _ in p) for _ in range(1000))
            for values in inputs:
                expected=old.evaluate(source,dict(zip(p,values)))&mask
                if any(fn(*values)!=expected for fn in funcs): raise RuntimeError('NATIVE_MISMATCH')
            row=dict(expression=expression,width=w,trace=trace,errors=errors,
                     native_inputs=len(inputs),native_implementations=len(rows),duplicates=duplicates,
                     selected=winner['method'],pareto=[dict(method=r['method'],cost=r['cost']) for r in front],
                     costs=[dict(method=r['method'],cost=r['cost']) for r in rows])
            for mode in ('latency','throughput'):
                row[mode]=dict(status='PASS',median=1.0,basis='IDENTICAL_BYTES_NO_TIMING') if selected[2]==base[2] else old.measure(old.driver(w,len(p),mode),funcs[0],funcs[rows.index(winner)],2200+i,False)
            report['cases'].append(row); old.write(old.OUT/'report.json',report)
            print(w,expression,row['selected'],len(rows),flush=True)
    report['verdict']='PASS_DEVELOPMENT_WITNESSES'
    old.write(old.OUT/'report.json',report)
if __name__=='__main__': main()
