"""Deterministic, proof-gated candidate portfolio and machine-cost selection."""
import re
import math
import hashlib

def partition(items, max_research=8, max_holdout=24):
    """Split by source-file group, not by individual expression."""
    groups = {}
    for item in items:
        group = (item['repository'], item['source_file'])
        groups.setdefault(group, []).append(item)
    research, holdout = [], []
    for group in sorted(groups, key=lambda g: hashlib.sha256(repr(g).encode()).hexdigest()):
        bucket = research if int(hashlib.sha256(repr(group).encode()).hexdigest(),16)%3==0 else holdout
        bucket.extend(groups[group])
    return research[:max_research], holdout[:max_holdout]

def assembly_body(text):
    active=False
    body=[]
    for line in text.splitlines():
        if re.search(r'<superopt>:$',line):
            active=True
            continue
        if not active: continue
        match=re.match(r'^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+\s*(.*)$',line)
        if not match: continue
        asm=match.group(1).split('#',1)[0].strip()
        if re.match(r'ret\w*\b',asm): return body
        if not asm or re.search(r'\b(?:call\w*|j\w*)\b|%rip',asm):
            raise ValueError('UNSUPPORTED_MACHINE_BODY')
        body.append(asm)
    raise ValueError('NO_RETURN')

def mca_rank(text, code_size):
    def number(pattern):
        match=re.search(pattern,text,re.M)
        if not match: raise ValueError('MCA_FIELDS_MISSING')
        value=float(match.group(1))
        if not math.isfinite(value) or value<=0: raise ValueError('BAD_MCA_METRIC')
        return value
    return (number(r'^Block RThroughput:\s*([0-9.]+)'),
            number(r'^Total Cycles:\s*([0-9.]+)'),
            number(r'^Total uOps:\s*([0-9.]+)'),code_size)

def choose(baseline, candidates):
    """Candidate with proof and valid ranking only; baseline wins ties."""
    best=baseline
    seen={baseline['machine']}
    for row in candidates:
        if row.get('proof')!='PASS' or row.get('rank') is None: continue
        if row['machine'] in seen: continue
        seen.add(row['machine'])
        if row['rank'] < best['rank']: best=row
    return best
