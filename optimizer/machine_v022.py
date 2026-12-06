"""Restricted x86-64 SysV register-only machine superoptimizer.
No arbitrary assembly, memory, calls, jumps, flags dependencies or stack writes.
Proof is over independently decoded actual function bytes.
"""
import hashlib
import json
import os
import random
import time
from pathlib import Path

from optimizer.search_v021 import evaluate
from verifier.integer_width import prove_width

# Architectural register encodings, caller-saved only.
ARGS = (7, 6, 2)  # rdi, rsi, rdx
REGS = (0, 1, 2, 6, 7)
OPCODE = {"mov": 0x89, "add": 0x01, "sub": 0x29,
          "and": 0x21, "or": 0x09, "xor": 0x31}
REVERSE = {v:k for k,v in OPCODE.items()}


def encode(program, width):
    if width not in (32,64): raise ValueError("WIDTH")
    out = bytearray()
    for inst in program:
        op = inst[0]
        if op == "lea_scale":
            _, d, base, idx, scale_log2 = inst
            if d not in (0,1) or base not in REGS or idx not in REGS or base == 5 or idx == 4:
                raise ValueError("REGISTER")
            if scale_log2 not in (0,1,2,3):
                raise ValueError("SCALE")
            if width == 64: out.append(0x48)
            out.extend((0x8d, 0x04 | (d<<3), (scale_log2<<6) | (idx<<3) | base))
            continue
        _, d, s = inst
        if d not in (0,1) or s not in REGS: raise ValueError("REGISTER")
        if width == 64: out.append(0x48)
        if op == "mul":
            out.extend((0x0f,0xaf,0xc0 | d<<3 | s))
        elif op == "lea":
            # lea (base,index),dst; scale 1. No memory access.
            out.extend((0x8d,0x04 | d<<3, (s<<3) | d))
        else:
            out.extend((OPCODE[op],0xc0 | s<<3 | d))
    return bytes(out)+b"\xc3"


def decode(code, width, parameters):
    """Strict decoder, initialized register tracking, no unmodeled suffix."""
    if width not in (32,64) or not 1 <= len(parameters) <= 3:
        raise ValueError("CONTRACT")
    state = {r:("var",p) for r,p in zip(ARGS,parameters)}
    i=0
    while i<len(code):
        if code[i]==0xc3:
            if i != len(code)-1 or 0 not in state: raise ValueError("RETURN")
            return state[0]
        if width==64:
            if code[i]!=0x48: raise ValueError("REX")
            i+=1
        if i+1>=len(code): raise ValueError("TRUNCATED")
        op, mod=code[i:i+2]; i+=2
        if op==0x0f:
            if mod!=0xaf or i>=len(code): raise ValueError("OPCODE")
            mod=code[i]; i+=1
            d,s=(mod>>3)&7,mod&7
            name="mul"
        elif op==0x8d:
            if i>=len(code) or (mod&0xc7)!=4: raise ValueError("LEA")
            sib=code[i]; i+=1
            d=(mod>>3)&7
            idx=(sib>>3)&7
            base=sib&7
            scale_log2=(sib>>6)&3
            if d not in (0,1) or base not in state or idx not in state or base == 5 or idx == 4:
                raise ValueError("REGISTER_OR_MEMORY")
            rhs = state[idx] if scale_log2 == 0 else ("mul", state[idx], ("const", 1 << scale_log2))
            state[d] = ("add", state[base], rhs)
            continue
        else:
            if op not in REVERSE: raise ValueError("OPCODE")
            d,s=mod&7,(mod>>3)&7
            name=REVERSE[op]
        if mod>>6!=3 or d not in (0,1) or s not in state:
            raise ValueError("REGISTER_OR_MEMORY")
        if name=="mov": state[d]=state[s]
        else:
            if d not in state: raise ValueError("UNINITIALIZED")
            state[d]=(name,state[d],state[s])
    raise ValueError("NO_RETURN")


def lower(node, params, dst=0):
    """Compile trees with one scratch register; no spills or ABI clobbers."""
    if node[0]=="var":
        return [("mov",dst,ARGS[params.index(node[1])])]
    if node[0]=="const": raise ValueError("CONSTANT_UNSUPPORTED")
    op,a,b=node
    if op=="add":
        if a[0]=="var" and b[0]=="var":
            return [("lea_scale", dst, ARGS[params.index(a[1])], ARGS[params.index(b[1])], 0)]
        for base_n, mul_n in ((a, b), (b, a)):
            if base_n[0]=="var" and mul_n[0]=="mul":
                m1, m2 = mul_n[1], mul_n[2]
                for idx_n, cst_n in ((m1, m2), (m2, m1)):
                    if idx_n[0]=="var" and cst_n[0]=="const" and cst_n[1] in (2, 4, 8):
                        sc = {2:1, 4:2, 8:3}[cst_n[1]]
                        return [("lea_scale", dst, ARGS[params.index(base_n[1])], ARGS[params.index(idx_n[1])], sc)]
    if b[0]=="var": return lower(a,params,dst)+[(op,dst,ARGS[params.index(b[1])])]
    if op in ("add","mul","and","or","xor") and a[0]=="var":
        return lower(b,params,dst)+[(op,dst,ARGS[params.index(a[1])])]
    if dst==0 and len(b)==3 and all(t[0]=="var" for t in b[1:]):
        return lower(a,params,0)+lower(b,params,1)+[(op,0,1)]
    raise ValueError("REGISTER_PRESSURE")


def prove_code(source, code, width, params):
    try: target=decode(code,width,params)
    except ValueError as exc: return {"verdict":"FAIL","reason":str(exc)}
    return prove_width(source,target,params,width)


def key(source, width, params):
    import z3
    identity=[source,width,list(params),"sysv-register-v1","tigerlake",z3.get_version_string(),
              hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
    return hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()


def cache_read(path,k):
    try:
        if path.stat().st_size > 65536: return []
        data=json.loads(path.read_text())
        return [bytes.fromhex(x) for x in data.get(k,[]) if isinstance(x,str) and len(x)<=128][:32]
    except (OSError,ValueError,TypeError,AttributeError): return []


def cache_write(path,k,codes):
    # Per-source cache file, atomic replacement. Cache is an untrusted hint.
    path.parent.mkdir(parents=True,exist_ok=True)
    import tempfile
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"w") as f:
            json.dump({k:[c.hex() for c in codes[:32]]},f)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def search_machine(source,params,width,seeds=(),cache_dir=None,budget=8000,seconds=3):
    params=tuple(params); k=key(source,width,params)
    path=Path(cache_dir)/f"{k}.json" if cache_dir else None
    rng=random.Random(22)
    mask=(1<<width)-1
    points=[dict(zip(params,[rng.getrandbits(width) for _ in params])) for _ in range(12)]
    points += [dict.fromkeys(params,v) for v in (0,1,mask,1<<(width-1))]
    target=tuple(evaluate(source,p,mask) for p in points)
    seen=set(); candidates=[]; records=[]; count=0; duplicates=0
    start=time.monotonic()
    def test(code,origin):
        nonlocal count,duplicates
        if code in seen: duplicates+=1; return
        if count>=budget or time.monotonic()-start>=seconds: return
        seen.add(code); count+=1
        try: n=decode(code,width,params)
        except ValueError: return
        if tuple(evaluate(n,p,mask) for p in points)!=target: return
        if len(records)>=24: return
        result=prove_code(source,code,width,params)
        records.append(dict(origin=origin,code=code.hex(),proof=result))
        if result["verdict"]=="PASS": candidates.append(code)
    for code in cache_read(path,k) if path else []: test(code,"cache_revalidated")
    for node in (source,*seeds):
        try:
            program=lower(node,params)
            test(encode(program,width),"lowered")
            alternative=[("lea" if op=="add" else op,d,s) for op,d,s in program]
            test(encode(alternative,width),"lea")
        except (ValueError,KeyError): pass
    # Enumerate accumulator machine sequences independently of AST grammar.
    # Width-specific opcodes and LEA are included; initial inputs remain intact.
    regs=ARGS[:len(params)]
    frontier=[(("mov",0,r),) for r in regs]
    for r1 in regs:
        for r2 in regs:
            for sc in (0, 1, 2, 3):
                frontier.append((("lea_scale", 0, r1, r2, sc),))
    for depth in range(1,5):
        next_frontier=[]
        signatures=set()
        for program in frontier:
            if count>=budget or time.monotonic()-start>=seconds: break
            code=encode(program,width); test(code,"machine")
            ast=decode(code,width,params)
            sig=tuple(evaluate(ast,p,mask) for p in points)
            if sig in signatures: continue
            signatures.add(sig)
            if depth<4:
                for op in ("add","sub","mul","and","or","xor","lea"):
                    for r in regs:
                        next_frontier.append(program+((op,0,r),))
        # Adaptive beam: allocate more space to signatures close to target.
        def mismatch(program):
            ast=decode(encode(program,width),width,params)
            return sum((evaluate(ast,p,mask)^t).bit_count() for p,t in zip(points,target))
        if count>=budget or time.monotonic()-start>=seconds: break
        frontier=sorted(next_frontier,key=mismatch)[:max(16,min(256,(budget-count)//max(1,len(regs)*7)))]
    if path: cache_write(path,k,candidates)
    return candidates,dict(enumerated=count,duplicates=duplicates,proofs=records,
                           seconds=time.monotonic()-start,cache_key=k)


def pareto(rows):
    """Minimize all objectives; exact ties keep the first (baseline)."""
    result=[]
    for row in rows:
        c=row["cost"]
        if any(all(x<=y for x,y in zip(a["cost"],c)) for a in result): continue
        result=[a for a in result if not all(x<=y for x,y in zip(c,a["cost"]))]
        result.append(row)
    return result
