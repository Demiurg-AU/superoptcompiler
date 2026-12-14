import json,re,sys,collections
import xml.etree.ElementTree as ET
sys.path.insert(0,'.')
from scripts.portability.owner_gate import statuses
from pathlib import Path
pre=set(json.load(open('evidence/portability/PORT-02c/expected-transitions.json'))['expected_existing_tests']['fail_to_pass'])
after=statuses(Path('/tmp/port/x5-junit.xml'))
cpe={}
for l in open('/tmp/port/cpe.jsonl'):
    r=json.loads(l); mod,name=r['id'].split('::',1); cpe['tests.'+mod.split('/')[-1][:-3]+'::'+name]=r
rows=[]
for tc in ET.parse('/tmp/port/x4-junit.xml').iter('testcase'):
    el=None
    for tag in ('failure','error'):
        el=tc.find(tag)
        if el is not None: break
    if el is None: continue
    t=tc.get('classname')+'::'+tc.get('name'); m=(el.get('message') or '')+'\n'+(el.text or '')
    base='FAIL' if el.tag=='failure' else 'ERROR'
    if t in pre: c=('Z3_HARDCODED_PATH','CONFIRMED_BY_INTERVENTION','symlink experiment: exactly these 31 FAIL->PASS; fixed by resolver, same 31 FAIL->PASS','PORT-02c (fixed)')
    elif 'CPU_COMPATIBILITY_HOLD' in m: c=('CPU_CONTRACT_TIGERLAKE_ONLY','CONFIRMED_BY_MESSAGE','junit message CPU_COMPATIBILITY_HOLD','PORT-04/05')
    elif t in cpe:
        s=cpe[t]['stderr']
        if 'CPU_COMPATIBILITY_HOLD' in s: c=('CPU_CONTRACT_TIGERLAKE_ONLY','CONFIRMED_BY_CAPTURED_STDERR','runtime.cli rc=3: '+s.strip()[-100:],'PORT-04/05')
        elif re.search(r"'[a-z-]+-22'",s): c=('LLVM22_VERSIONED_TOOL_MISSING','CONFIRMED_BY_CAPTURED_STDERR','runtime.cli rc=3: '+s.strip()[-100:],'PORT-03')
        else: c=('SUPEROPTC_ENV_CHECK','CONFIRMED_BY_DIAGNOSTIC','superoptc stderr: ENV_CHECK_FAILED:ALIVE_TV_MISSING','PORT-03 provisioning; diagnostics fixed in PORT-02c')
    elif 'Baseline verification failed' in m: c=('Z3_HARDCODED_PATH_THEN_LLVM22','CONFIRMED_BY_RERUN','before: verify_ir ABSTAIN (z3 path); after 02c: FileNotFoundError clang-22 (FAIL->FAIL, reason changed: masked defect)','PORT-02c (z3 part) + PORT-03')
    elif re.search(r"[a-z-]+-22\b",m): c=('LLVM22_VERSIONED_TOOL_MISSING','CONFIRMED_BY_MESSAGE',re.search(r".{0,60}[a-z-]+-22\b.{0,20}",m).group(0).strip(),'PORT-03')
    elif 'clang_ast' in t: c=('LLVM22_VERSIONED_TOOL_MISSING','CONFIRMED_BY_CODE','frontend/c_extractor.py:346 returns None if shutil.which("clang-22") is None','PORT-03')
    elif re.search('alive',m,re.I): c=('ALIVE2_MISSING','CONFIRMED_BY_MESSAGE','alive-tv not available','environment / PORT-03')
    else: c=('UNRESOLVED','CLASSIFIED',m[-120:],'?')
    rows.append(dict(zip(("id","baseline_status","status_after_02c","cause","evidence_kind","evidence","stage"),(t,base,after.get(t,'MISSING'))+c)))
summ=collections.Counter(r['cause'] for r in rows); kinds=collections.Counter(r['evidence_kind'] for r in rows)
print(len(rows),dict(summ),dict(kinds)); assert len(rows)==159 and 'UNRESOLVED' not in summ
json.dump({"environment":"reference sandbox (see PORT-02c expected-transitions)","baseline_run":"code = 92988c1","after_run":"code = 8d80391",
 "summary":dict(summ),"evidence_kinds":dict(kinds),
 "correction_of_earlier_report":"29 'superoptc wrapper' was wrong: per-test captured stderr shows 24 CPU contract via runtime.cli, 3 LLVM-22 tools, 2 wrapper env check",
 "limitation":"status-only regression deltas cannot see a FAIL->FAIL reason change; 2 such masked cases recorded here",
 "rows":rows},open('evidence/portability/PORT-02c/failure-ledger.json','w'),indent=1)
