"""Frozen-corpus paired native acceptance; no timing-driven candidate selection."""
import hashlib
import math
import random
import re
import statistics

def digest(data):
    return hashlib.sha256(data).hexdigest()

def machine_bytes(disassembly):
    # Only the named, straight-line scalar function, no padding after ret.
    active = False
    data = bytearray()
    for line in disassembly.splitlines():
        if re.search(r'<superopt>:$', line):
            active = True
            continue
        if not active:
            continue
        match = re.match(r'^\s*[0-9a-f]+:\s+((?:[0-9a-f]{2}\s+)+)\s*(.*)$', line)
        if not match:
            continue
        raw, asm = match.groups()
        if re.search(r'\b(?:call\w*|j\w*)\b', asm):
            raise ValueError('NON_STRAIGHT_LINE_MACHINE_CODE')
        data.extend(bytes.fromhex(raw))
        if re.match(r'ret\w*\b', asm):
            return bytes(data)
    raise ValueError('MISSING_FUNCTION_RETURN')

def interval(samples, seed=20):
    if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError('INVALID_TIMINGS')
    rng = random.Random(seed)
    values = sorted(statistics.median(rng.choices(samples,k=len(samples))) for _ in range(5000))
    return [values[125], values[4874]]

def aggregate(rows, minimum=8):
    # Fixed corpus, including ties and losses. No dropping noisy/missing rows.
    if len(rows) < minimum or any(r.get('status') != 'PASS' for r in rows):
        return {'verdict':'ABSTAIN','reason':'INCOMPLETE_OR_NOISY_CORPUS'}
    rng = random.Random(2020)
    def gm(values):
        return math.exp(statistics.mean(math.log(x) for x in values))
    samples = [r['samples'] for r in rows]
    estimate = gm([statistics.median(x) for x in samples])
    # Fixed-corpus paired uncertainty (not population generalization).
    draws = sorted(gm([statistics.median(rng.choices(x,k=len(x))) for x in samples]) for _ in range(5000))
    low, high = draws[125], draws[4874]
    return {'verdict':'PASS' if low >= 1.10 else 'FAIL' if high < 1.10 else 'ABSTAIN',
            'geomean':estimate,'interval_95':[low,high],'cases':len(rows)}
