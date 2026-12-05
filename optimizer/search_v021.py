"""Bounded modular synthesis, alternative extraction and proof cache.

The cache is process-local: never accept an untrusted persisted proof.
All candidates, including heuristic rewrites, require an SMT UNSAT result.
"""
import itertools
import random
import os
import subprocess
import time
from functools import lru_cache
from verifier.integer_width import prove_width

OPS = ("add", "sub", "mul", "and", "or", "xor")
COMM = set(OPS) - {"sub"}


def nodes(n):
    yield n
    if n[0] in OPS:
        yield from nodes(n[1])
        yield from nodes(n[2])


def cost(n):
    """Estimated latency, resource pressure, DAG size; not measured speed."""
    unique = set(nodes(n))
    def depth(t):
        if t[0] not in OPS:
            return 0
        return (3 if t[0] == "mul" else 1) + max(depth(t[1]), depth(t[2]))
    return (depth(n), sum(3 if t[0] == "mul" else 1 for t in unique
                          if t[0] in OPS), sum(t[0] in OPS for t in unique))


def evaluate(n, env, mask):
    op = n[0]
    if op == "const": return n[1] & mask
    if op == "var": return env[n[1]]
    a, b = (evaluate(t, env, mask) for t in n[1:])
    return {"add": a+b, "sub": a-b, "mul": a*b,
            "and": a&b, "or": a|b, "xor": a^b}[op] & mask


@lru_cache(maxsize=4096)
def _pass_cache(source, candidate, parameters, width):
    result = prove_width(source, candidate, parameters, width)
    # Exceptions are not cached, including failures and solver unknown.
    if result.get("verdict") != "PASS":
        raise Unproved(result)
    return True


class Unproved(Exception):
    pass


def proof(source, candidate, parameters, width):
    try:
        _pass_cache(source, candidate, tuple(parameters), width)
        return {"verdict": "PASS"}
    except Unproved as exc:
        return exc.args[0]


def alternatives(source, limit=48):
    """Bounded rewrite-class extraction, including reassociation at any depth."""
    def local(n):
        op = n[0]
        if op not in OPS: return
        a, b = n[1:]
        if op in COMM:
            yield (op,b,a)
            if a[0] == op: yield (op,a[1],(op,a[2],b))
            if b[0] == op: yield (op,(op,a,b[1]),b[2])
        if op == "mul":
            for x,y in ((a,b),(b,a)):
                if y[0] in ("add","sub"):
                    yield (y[0],("mul",x,y[1]),("mul",x,y[2]))
        if op in ("add","sub") and a[0] == b[0] == "mul":
            for x,y in (a[1:],a[1:][::-1]):
                for u,v in (b[1:],b[1:][::-1]):
                    if x == u: yield ("mul",x,(op,y,v))
        for index in (1,2):
            for replacement in local(n[index]):
                yield (op,replacement,b) if index == 1 else (op,a,replacement)
    seen = {source}
    queue = [source]
    for n in queue:
        for candidate in local(n):
            if candidate not in seen and len(list(nodes(candidate))) <= 96:
                seen.add(candidate)
                queue.append(candidate)
                if len(queue) >= limit:
                    return sorted(queue,key=cost)
    return sorted(queue,key=cost)


def search(source, parameters, width, *, max_candidates=12000, seconds=1.0,
           max_proofs=8, seeds=()):
    if width not in (32,64): raise ValueError("UNSUPPORTED_WIDTH")
    parameters = tuple(parameters)
    if sum(1 for _ in nodes(source)) > 96: raise ValueError("SEARCH_SIZE_LIMIT")
    if not 1 <= len(parameters) <= 3: raise ValueError("UNSUPPORTED_ARITY")
    mask = (1 << width)-1
    rng = random.Random(21)
    points = [dict(zip(parameters,v)) for v in itertools.product((0,1,mask),repeat=len(parameters))]
    points += [dict(zip(parameters,(rng.getrandbits(width) for _ in parameters))) for _ in range(12)]
    start = time.monotonic()
    checked = 0
    attempts = []
    verified = []
    seen = set()
    def signature(n):
        return tuple(evaluate(n,p,mask) for p in points)
    def test(n, method):
        if time.monotonic()-start >= seconds or n == source or n in seen or len(attempts) >= max_proofs: return False
        if signature(n) != signature(source): return False
        seen.add(n)
        result = proof(source,n,parameters,width)
        attempts.append(dict(method=method,candidate=n,proof=result))
        if result["verdict"] == "PASS":
            verified.append(n)
        elif result["verdict"] == "FAIL":
            points.append(result["counterexample"])
            return True
        return False
    graph = []
    from pathlib import Path
    local = Path(__file__).resolve().parents[1]/"build/egraph-v021/superopt-egraph"
    engine = os.environ.get("SUPEROPT_V021_EGRAPH") or (str(local) if local.is_file() else None)
    if engine and seconds > 0:
        from optimizer.multivar import encode, decode
        run = subprocess.run([engine, encode(source), "--alternatives"],
                             capture_output=True, text=True, check=True, timeout=10)
        graph = [decode(line, parameters) for line in run.stdout.splitlines()]
        if len(graph) != 3: raise RuntimeError("EGRAPH_ALTERNATIVE_PROTOCOL")
        start = time.monotonic()
    # Reserve half of proof attempts for synthesis rather than commuted rewrites.
    for n in sorted(set(seeds) | set(graph) | set(alternatives(source)),key=lambda n:(cost(n),n)):
        if len(attempts) >= max_proofs//2: break
        if time.monotonic()-start >= seconds: break
        test(n,"alternative")
    # Enumerate instruction sequences of bounded tree size. Retain distinct
    # structures per sampled signature; restart after a genuine counterexample.
    leaves = [("var",p) for p in parameters]
    constants = {0,1,2,3,mask}
    constants.update(t[1]&mask for t in nodes(source) if t[0]=="const")
    leaves += [("const",c) for c in sorted(constants)[:16]]
    for leaf in leaves:
        test(leaf,"cegis")
    stopped = False
    while not stopped:
        layers = [leaves]
        signatures = {}
        restart = False
        for size in range(1,4):
            layer = []
            for left_size in range(size):
                for a,b in itertools.product(layers[left_size],layers[size-1-left_size]):
                    for op in OPS:
                        if op in COMM and a>b: continue
                        if checked >= max_candidates or time.monotonic()-start >= seconds or len(attempts)>=max_proofs:
                            stopped=True; break
                        checked += 1
                        n=(op,a,b)
                        sig=signature(n)
                        if test(n,"cegis"):
                            restart=True; break
                        bucket=signatures.setdefault(sig,[])
                        if len(bucket)<2 and n not in bucket:
                            bucket.append(n); layer.append(n)
                    if stopped or restart: break
                if stopped or restart: break
            if stopped or restart: break
            layers.append(layer)
        if not restart: break
    return sorted(set(verified),key=lambda n:(cost(n),n)), dict(enumerated=checked,
        proof_attempts=attempts, samples=len(points), egraph_extracted=len(set(graph)), elapsed=time.monotonic()-start,
        cache=_pass_cache.cache_info()._asdict())
