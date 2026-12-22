#!/usr/bin/env python3
"""Persistent local proof runner. One sealed attempt per invocation; never changes system tools."""
import argparse,hashlib,json,os,re,shutil,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path.home()/'workspace'
CODE=Path(__file__).resolve().parent
STATE=ROOT/'SUPEROPT-FORMAL-WORK'
LEAN=Path.home()/'.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean'
ALLOWED={'propext','Classical.choice','Quot.sound'}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text())
def save(p,r):p.write_text(json.dumps(r,indent=2)+'\n')
def need(x,msg):
    if not x:raise RuntimeError(msg)
def verify(p,out,name):
    q=subprocess.run(['sha256sum','--strict','-c','SHA256SUMS'],cwd=p,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
    (out/(name+'.integrity.log')).write_bytes(q.stdout)
    need(q.returncode==0,name+'_INTEGRITY')
def bound(p,n):
    h=sha(p/n)
    need(len(re.findall(r'^'+h+r' [ *](?:\./)?'+re.escape(n)+r'$',(p/'SHA256SUMS').read_text(),re.M))==1,'UNBOUND '+n)
    return h
def reports(log,ns,names):
    need('sorryAx' not in log and 'error:' not in log and 'uses sorry' not in log,'LEAN_ERRORS')
    rows=re.findall(rf"^'{ns}\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])$",log,re.M)
    need([n for n,_ in rows]==names,'THEOREM_LIST')
    result={n:sorted(x.strip() for x in raw.split(',') if x.strip()) for n,raw in rows}
    need(all(set(a)<=ALLOWED for a in result.values()),'UNAPPROVED_AXIOM')
    return result
def run(stage, state, expected_commit):
    need(re.fullmatch(r'\d{2}\.\d{2}(?:-R[1-9]\d*)?',stage),'STAGE_NAME')
    public=load(CODE/stage/'stage.json')
    local=load(state/'bindings'/(stage+'.json'))
    local_keys={'predecessor','lean_sha256','intake','input_ir_sha256','previous_canonical_sha256'}
    need(set(local)==local_keys and not (set(local)&set(public)),'LOCAL_BINDING_SCHEMA')
    for key in ('predecessor','intake'):
        need(Path(local[key]).name==local[key] and local[key] not in ('','.','..'),'LOCAL_PATH_SCOPE')
    for key in local_keys-{'predecessor','intake'}:
        need(re.fullmatch(r'[a-f0-9]{64}',local[key]),'LOCAL_HASH_SCHEMA')
    spec=public|local
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()
    need(commit==expected_commit,'RESEARCH_COMMIT_PIN')
    need(not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=CODE,text=True).strip(),'RESEARCH_TRACKED_DIRTY')
    need(Path(spec['source']).name==spec['source'],'SOURCE_PATH_SCOPE')
    src=CODE/stage/spec['source']
    names=re.findall(r'^#print axioms (\w+)$',src.read_text(),re.M)
    need(names==spec['theorem_names'] and len(names)==spec['count'] and len(set(names))==len(names),'STAGE_THEOREMS')
    out=Path(tempfile.mkdtemp(prefix=spec['folder_prefix']+'.',dir=ROOT))
    print('EVIDENCE='+str(out),flush=True)
    for p in (src,CODE/stage/'stage.json',CODE/'run.py'):shutil.copyfile(p,out/p.name)
    save(out/'local-binding.json',local)
    (out/'research-commit.txt').write_text(commit+'\n')
    prior=ROOT/spec['predecessor']
    result=dict(experiment=spec['experiment'],research_commit=commit,verdict='ABSTAIN_LOCAL_PROOF_INCOMPLETE',theorems_expected=len(names),theorems_passed=0,production='HOLD',architecture_changed=False,system_toolchain_changed=False,new_native_execution=False,formal_machine_code_refinement='NOT_PROVEN',full_llvm_semantics_formalization='NOT_PROVEN',native_alive2_full_success=False)
    try:
        verify(prior,out,'prior')
        r=load(prior/'result.json')
        need(r['experiment']==spec['previous_experiment'] and r['verdict']==spec['previous_verdict'] and r['lean_exit']==0 and r['theorems_passed']==r['theorems_expected']==spec['previous_count'],'PRIOR_VERDICT')
        need(sha(LEAN)==spec['lean_sha256'],'LEAN_PIN')
        need(hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':')).encode()).hexdigest()==spec['previous_canonical_sha256'],'PRIOR_CANONICAL_RESULT')
        modules=r.get('module_hashes') or (r['binding']['modules']|{'RetABI.lean':r['repair_binding']['repaired_source_sha256'],'RetABI.olean':r['olean_sha256']})
        elf=r.get('elf_artifacts') or {k.replace('_obj','/pick.o').replace('_bin','/pick.bin'):v for k,v in r['binding']['artifact_sha256'].items()}
        for n,h in modules.items():
            need(bound(prior,n)==h,'PIN '+n)
        previous_ns=spec['previous_namespace']
        prev_order=list(r['theorems'])
        prior_log=(prior/'lean.log').read_text()
        ax=reports(prior_log,previous_ns,prev_order)
        need(all(r['theorems'][n]['status']=='PASS' and ax[n]==sorted(r['theorems'][n]['axioms']) for n in prev_order),'PRIOR_AXIOMS')
        for n,h in modules.items():
            if n.endswith(('.lean','.olean')):
                shutil.copyfile(prior/n,out/n)
        # Exact source text from the independently pinned intake module.
        intake=ROOT/spec['intake']
        verify(intake,out,'intake')
        text=intake/'fixed/input.ll'
        need(bound(intake,'fixed/input.ll')==spec['input_ir_sha256'],'IR_PIN')
        ir=text.read_text()
        pick=re.search(r'(?m)^define <4 x double> @pick\(ptr %src\) \{\n[\s\S]*?^\}\n',ir)
        literal=re.search(r'^def pickText : String := (".*")$',(out/'Contract.lean').read_text(),re.M)
        need(pick and literal and pick.group()==json.loads(literal.group(1)),'EXACT_IR_TEXT_BINDING')
        (out/'pick.ll').write_text(pick.group())
        # Both preserved ELF body hashes from the intake and decoder chain.
        for n,h in elf.items():need(bound(intake,n)==h,'ELF_PIN '+n)
        save(out/'binding.json',dict(prior_result_sha256=sha(prior/'result.json'),prior_manifest_sha256=sha(prior/'SHA256SUMS'),source_sha256=sha(src),input_ir_sha256=sha(text),intake_manifest_sha256=sha(intake/'SHA256SUMS'),modules=modules,elf=elf,lean_sha256=sha(LEAN)))
        print('PRIOR_LEAN=PASS; EXACT_IR_AND_ELF_BINDINGS=PASS',flush=True)
        env=os.environ.copy();env['LEAN_PATH']=str(out)
        with (out/'lean.log').open('wb') as f:
            q=subprocess.run(['timeout','-k','10s','240s','nice','-n','10',str(LEAN),'-o',src.stem+'.olean',src.name],cwd=out,env=env,stdout=f,stderr=subprocess.STDOUT)
        result['lean_exit']=q.returncode
        log=(out/'lean.log').read_text()
        print(log,flush=True)
        need(q.returncode==0 and (out/(src.stem+'.olean')).is_file(),'LEAN_EXIT')
        ax=reports(log,spec['namespace'],names)
        result.update(verdict=spec['verdict'],theorems_passed=len(names),theorems={n:dict(status='PASS',axioms=a) for n,a in ax.items()},olean_sha256=sha(out/(src.stem+'.olean')),next_action=spec['next_action'],scoped_end_to_end='PASS_MODEL',negative_control='PASS_MODEL_COUNTEREXAMPLE',module_hashes=modules|{src.name:sha(out/src.name),src.stem+'.olean':sha(out/(src.stem+'.olean'))},elf_artifacts=elf)
    except Exception as e:
        result.update(reason=str(e),next_action=spec['experiment']+'_DIAGNOSTIC',scoped_end_to_end='NOT_PROVEN')
    save(out/'result.json',result)
    files=sorted(p for p in out.rglob('*') if p.is_file() and p.name!='SHA256SUMS')
    (out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  ./{p.relative_to(out)}\n' for p in files))
    q=subprocess.run(['sha256sum','--strict','-c','SHA256SUMS'],cwd=out,capture_output=True)
    (out.parent/(out.name+'.integrity.log')).write_bytes(q.stdout+q.stderr)
    need(q.returncode==0,'FINAL_MANIFEST')
    if result['verdict']==spec['verdict']:
        checkpoint=state/'current.json'
        with tempfile.NamedTemporaryFile(mode='w',dir=state,prefix='.current-',delete=False) as f:
            json.dump(dict(stage=stage,evidence=str(out),result_sha256=sha(out/'result.json'),manifest_sha256=sha(out/'SHA256SUMS')),f,indent=2)
            f.write('\n')
            tmp=Path(f.name)
        os.replace(tmp,checkpoint)
    print(json.dumps({k:v for k,v in result.items() if k not in ('theorems','module_hashes','elf_artifacts')},indent=2))
    print('FINAL_MANIFEST_VERIFICATION=PASS\nEVIDENCE='+str(out))
    return 0 if result['verdict']==spec['verdict'] else 2
if __name__=='__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage')
    ap.add_argument('--state',type=Path,default=STATE)
    ap.add_argument('--commit',required=True)
    args=ap.parse_args()
    state=args.state.resolve()
    # Do not let state/checkpoints enter the Git checkout.
    checkout=Path(subprocess.check_output(['git','rev-parse','--show-toplevel'],cwd=CODE,text=True).strip()).resolve()
    need(not state.is_relative_to(checkout),'LOCAL_STATE_INSIDE_CHECKOUT')
    if args.stage == '01.11':
        import runpy
        audit = runpy.run_path(str(CODE/'01.11'/'audit.py'))
        sys.exit(audit['run_audit'](state,args.commit))
    sys.exit(run(args.stage,state,args.commit))
