#!/usr/bin/env python3
"""FORMAL-02.04-R3: continue sealed theorem chain at vector write boundary."""
import argparse
import difflib
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import diagnose as d
import state as stage
import repair as r2
from run import ROOT, STATE, OLD_LEAN, OLD_LEAN_SHA, Runner, need, sha, save, seal, capture

SOURCE=Path(__file__).resolve().parent
R2=ROOT/"SUPEROPT-FORMAL-02-04-R2.6vger0y3"
R2_COMMIT="d2306e9814edbbe555a82260f3740e24762f1d76"
PIN8="1b9b6ea72c2815e779a4bcb2688e1bfe33ef26906cca2e4d44fbb35317bd24af"
HELPER_PINS={
    "XorReadBoundary":"b837cc1d942496dbc358a153272f7d673c2e37ed46897898c030e9791b3e7f9a",
    "XorExpandBoundary":"0d6ae3fde830fb966b41293504b16f0a713eae88766beb397dbb395d18277b47"
}
NEW_HELPERS=[
    ("LaneReadBoundary",["lane_read_boundary"]),
    ("LaneExpandBoundary",["zero_lanes_expanded"]),
    ("VecWriteBoundary",["vec_write_expanded","vec_zero_boundary","vec_set_zero_run"])
]
OLD9="""  change Sem.run (writeVec .vex 0 (Bits.zext 128
    (setLanes (preLow128 r) [(0,0#64),(1,0#64)]))) cpu r = _
  rw [clear_two_lanes]
  all_goals rfl"""
NEW9="""  exact (congrArg (fun m : Sem Unit => Sem.run m cpu r) zero_lanes_expanded).trans
    (lane_read_boundary (writeVec .vex 0) cpu r)"""
OLD10="""theorem zero_write_to_post (cpu : CpuModel) (r : Regs) :
    Sem.run (writeVec .vex 0 (0#128)) cpu r = .ret (xorPost r) := by
  rfl"""
NEW10=OLD10.removesuffix("  rfl")+"""  exact (congrArg (fun m : Sem Unit => Sem.run m cpu r) vec_write_expanded).trans
    ((vec_zero_boundary (setVec 0) cpu r).trans (vec_set_zero_run cpu r))"""
OLD11="  rw [xor_exec_to_lanes, xor_raw_zero, zero_lanes_to_write, zero_write_to_post]"
NEW11="""  exact (xor_exec_to_lanes cpu r).trans
    ((congrArg (fun x : Bits 128 => Sem.run (writeLanes xorShape 0 x) cpu r) (xor_raw_zero r)).trans
      ((zero_lanes_to_write cpu r).trans (zero_write_to_post cpu r)))"""
PATCHES={
    9:("StateChunk08","LaneExpandBoundary",OLD9,NEW9),
    10:("StateChunk09","VecWriteBoundary",OLD10,NEW10),
    11:(None,None,OLD11,NEW11)
}

def repair_chunk(i,text):
    if i not in PATCHES: return text
    prev,imp,old,new=PATCHES[i]
    need(text.count(old)==1,"EXACT_PATCH_ANCHOR "+str(i))
    patched=text.replace(old,new)
    if prev:
        need(patched.count("import "+prev+"\n")==1,"EXACT_IMPORT_ANCHOR")
        patched=patched.replace("import "+prev+"\n","import "+imp+"\n")
    restored=patched.replace(new,old)
    if prev: restored=restored.replace("import "+imp+"\n","import "+prev+"\n")
    need(restored==text,"PATCH_REVERSIBILITY")
    # Compare every original declaration header up to its proof body.
    headers=lambda s:re.findall(r"(?ms)^theorem\s.*? := by",s)
    need(headers(text)==headers(patched),"THEOREM_STATEMENT_CHANGED")
    return patched

def copy_module(src,out,module,pin):
    need(sha(src/(module+".olean"))==pin,"OLEAn_PIN "+module)
    shutil.copyfile(src/(module+".lean"),out/(module+".lean"))
    for artifact in sorted(src.glob(module+".olean*")):
        if artifact.is_file(): shutil.copyfile(artifact,out/artifact.name)

def bind_r2(r,result,plans,rows):
    r.cmd("r2-integrity",["sha256sum","--strict","-c","SHA256SUMS"],R2,seconds=300)
    p=stage.prev.load(R2/"result.json")
    rr=p["rattle"]; blocked=rr["first_blocked"]
    need(p["research_commit"]==R2_COMMIT and p["verdict"]=="ABSTAIN_STATE_SEMANTICS_INCOMPLETE"
         and rr["status"]=="ABSTAIN" and rr["theorems_passed"]==8 and rr["theorems_expected"]==22
         and rr["original_theorem_statements_unchanged"] is True
         and rr["helpers_passed"]==rr["helpers_expected"]==2
         and blocked["theorem"]=="zero_lanes_to_write" and blocked["command"]["exit_code"]==124,
         "R2_CONTRACT")
    for key in ["previous_state_binding","r1_binding","preparation_binding","decoder_binding",
                "rattle_lean_sha256","rattle_root_olean_sha256","sail_emulator_sha256",
                "exact_elf_symbols","byte_delta_index","sail"]:
        need(p[key]==result[key],"R2_CHAIN "+key)
    need(p["rattle_import_tree_unchanged"] is True and p["rattle_import_tree_files"]==2490
         and stage.prev.load(R2/"rattle-imports-after.json")==stage.prev.load(r.out/"rattle-imports-before.json"),
         "R2_IMPORT_CHAIN")
    need(sha(R2/"StateExact.original.lean")==d.SOURCE_SHA,"R2_SOURCE_PIN")
    need(set(rr["rows"])=={n for _,n,_ in plans[:8]},"R2_ROWS")
    for i,(module,name,text) in enumerate(plans,1):
        need((R2/(module+".lean")).read_text()==(r2.repair_chunk(text) if i==8 else text),
             "R2_MODULE_SOURCE "+module)
        if i<=8:
            pin=(r2.PINS+[PIN8])[i-1]
            rec=rr["rows"][name]
            need(rec["status"]=="PASS" and set(rec["axioms"])<=stage.prev.AXIOMS
                 and sha(R2/(module+".olean"))==pin==rec["olean_sha256"],"R2_PROOF "+module)
            if i<=7:
                need(rows[name]["axioms"]==rec["axioms"],"R2_R1_AXIOM_MISMATCH")
            else: copy_module(R2,r.out,module,pin)
    rows={k:dict(v,reused=True) for k,v in rr["rows"].items()}
    helpers={}
    need(set(rr["helpers"])=={n for _,n in r2.HELPERS},"R2_HELPERS")
    for module,name in r2.HELPERS:
        pin=HELPER_PINS[module]; rec=rr["helpers"][name]
        need(rec["status"]=="PASS" and set(rec["axioms"])<=stage.prev.AXIOMS
             and pin==rec["olean_sha256"]
             and sha(R2/(module+".lean"))==sha(SOURCE/(module+".lean")),"R2_HELPER "+name)
        copy_module(R2,r.out,module,pin)
        helpers[name]=dict(rec,reused=True)
    shutil.copyfile(R2/"result.json",r.out/"r2-result.json")
    log=R2/"chunk-StateChunk09-zero_lanes_to_write.log"
    need(sha(log)==blocked["log_sha256"],"R2_TIMEOUT_LOG")
    shutil.copyfile(log,r.out/"r2-chunk09.log")
    result["r2_binding"]=dict(result_sha256=sha(R2/"result.json"),manifest_sha256=sha(R2/"SHA256SUMS"))
    print("R2_REUSED_ORIGINAL_PROOFS=8/8; R2_REUSED_HELPERS=2/2; EXACT_MODULE_SOURCES=22/22",flush=True)
    return rows,helpers

def prove(r,lean,olean,result,plans,rows,helpers):
    for i,(module,name,text) in enumerate(plans,1):
        if i<=8: continue
        new=repair_chunk(i,text)
        if i in PATCHES:
            (r.out/f"chunk{i:02d}.patch").write_text("".join(difflib.unified_diff(
                text.splitlines(True),new.splitlines(True),fromfile="before",tofile="after")))
        (r.out/(module+".lean")).write_text(new)
    for m,_ in NEW_HELPERS: shutil.copyfile(SOURCE/(m+".lean"),r.out/(m+".lean"))
    result["proof_text_patch"]="EXACT_ORIGINAL_PROOFS_9_10_11; STATEMENTS_UNCHANGED"
    result["proactive_composition_repair"]=[10,11]
    env=r.env|{"LEAN_PATH":str(r.out)+":"+str(olean.parent),"PATH":str(lean.parent)+":"+r.env["PATH"]}
    r.cmd("rattle-lean-version",[lean,"--version"],env=env)
    smoke=r.out/"ReuseAudit.lean"
    smoke.write_text("import StateChunk08\n"+"\n".join(
        "#print axioms Formal0204."+n for n in list(rows)+list(helpers))+"\n")
    log=r.cmd("reused-proof-axiom-audit",[lean,smoke],r.out,seconds=90,env=env)
    need(d.parse_reports(log)=={k:v["axioms"] for k,v in (rows|helpers).items()},"R2_REUSE_AXIOMS")
    start=time.monotonic(); failure=None
    jobs=[(m,ns,True) for m,ns in NEW_HELPERS[:2]]
    jobs += [(plans[8][0],[plans[8][1]],False)]
    jobs += [(NEW_HELPERS[2][0],NEW_HELPERS[2][1],True)]
    jobs += [(m,[n],False) for m,n,_ in plans[9:]]
    for module,names,helper in jobs:
        left=2400-int(time.monotonic()-start)
        if left<=0:
            failure=dict(theorem=names[0],status="NOT_RUN",reason="TOTAL_BUDGET")
            break
        label=("helper-" if helper else "chunk-")+module+"-"+names[0]
        try:
            log=r.cmd(label,[lean,"-o",r.out/(module+".olean"),r.out/(module+".lean")],
                      r.out,seconds=min(left,180),env=env)
            reports=d.parse_reports(log)
            need(set(reports)==set(names) and all(set(v)<=stage.prev.AXIOMS for v in reports.values()),
                 "AXIOM_REPORT "+module)
            need((r.out/(module+".olean")).is_file(),"MISSING_OLEAN")
            for n in names:
                rec=dict(status="PASS",axioms=reports[n],olean_sha256=sha(r.out/(module+".olean")),reused=False)
                (helpers if helper else rows)[n]=rec
                print(("HELPER" if helper else f"THEOREM {len(rows)}/22"),n,"PASS",flush=True)
        except Exception as e:
            failure=dict(theorem=names[0],module=module,obligations=names,status="ABSTAIN",
                         reason=str(e),helper=helper,command=r.commands[-1] if r.commands else None)
            f=r.out/(label+".log")
            if f.is_file():
                failure["log_sha256"]=sha(f)
                print("=== FIRST BLOCKED MODULE LOG ===",flush=True)
                print("\n".join(f.read_text(errors="replace").splitlines()[-60:]),flush=True)
            print("FIRST_BLOCKED_MODULE="+module,flush=True)
            break
        finally:
            save(r.out/"progress.json",dict(passed=rows,helpers=helpers,first_blocked=failure))
    result["rattle"]=dict(status="ABSTAIN",theorems_expected=22,theorems_passed=len(rows),
                            reused_theorems=8,helpers_expected=7,helpers_passed=len(helpers),
                            helpers=helpers,rows=rows,first_blocked=failure,
                            original_theorem_statements_unchanged=True,proof_mode="SEGMENTED_BOUNDARY_REPAIR")
    if len(rows)==22 and len(helpers)==7:
        final=r.out/"StateExact.lean"
        final.write_text("import StateChunk22\n"+"\n".join(
            "#print axioms Formal0204."+name for name in list(rows)+list(helpers))+"\n")
        log=r.cmd("aggregate-axiom-audit",[lean,"-o",r.out/"StateExact.olean",final],
                  r.out,seconds=120,env=env)
        need(d.parse_reports(log)=={k:v["axioms"] for k,v in (rows|helpers).items()},"AGGREGATE_AXIOMS")
        need((r.out/"StateExact.olean").is_file(),"AGGREGATE_OLEAN")
        result["rattle"].update(status="PASS",proof_olean_sha256=sha(r.out/"StateExact.olean"))
    print(f"RATTLE_THEOREMS={len(rows)}/22; HELPERS={len(helpers)}/7",flush=True)

def main(commit):
    need(re.fullmatch(r"[a-f0-9]{40}",commit) and capture(["git","rev-parse","HEAD"],SOURCE)==commit,
         "RESEARCH_COMMIT")
    need(capture(["git","branch","--show-current"],SOURCE)=="research/formal-02","RESEARCH_BRANCH")
    need(not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_DIRTY")
    need(subprocess.run(["git","merge-base","--is-ancestor",R2_COMMIT,commit],cwd=SOURCE).returncode==0,
         "R2_ANCESTRY")
    lock=(STATE/"02.04.lock").open("a"); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-04-R3.",dir=ROOT))
    work=Path(tempfile.mkdtemp(prefix="state-repair-",dir=STATE))
    print("EVIDENCE="+str(out),flush=True)
    r=Runner(out,work,1)
    shutil.copyfile(__file__,out/"repair_r3.py")
    result=dict(experiment="SUPEROPT-FORMAL-02.04-R3",research_commit=commit,
                verdict="ABSTAIN_STATE_SEMANTICS_INCOMPLETE",production="HOLD",
                architecture_changed=False,system_toolchain_changed=False,model_rebuild=False,
                new_native_kernel_execution=False,formal_machine_code_refinement="NOT_PROVEN",
                external_model_refinement="NOT_PROVEN",full_vaddpd_semantics="NOT_PROVEN",
                sail=dict(status="NOT_RUN"),rattle=dict(status="NOT_RUN"),
                next_action="SUPEROPT-FORMAL-02.04_MINIMAL_PROOF_REPAIR")
    try:
        r.cmd("previous-state-integrity",["sha256sum","--strict","-c","SHA256SUMS"],d.PRIOR,seconds=300)
        saved=stage.prev.load(d.PRIOR/"result.json")
        result["previous_state_binding"]=dict(result_sha256=sha(d.PRIOR/"result.json"),
                                                manifest_sha256=sha(d.PRIOR/"SHA256SUMS"))
        source=SOURCE/"StateExact.lean"
        need(sha(source)==sha(d.PRIOR/"StateExact.lean")==d.SOURCE_SHA,"SOURCE_UNCHANGED")
        shutil.copyfile(source,out/"StateExact.original.lean")
        plans=r2.original_plan(source.read_text())
        lean,olean,emu,paths,bodies=stage.prev.verify_preflight(r,result)
        before=stage.bind_previous(r,result,bodies,olean)
        d.bind_sail(r,result,bodies,saved)
        rows=r2.bind_r1(r,result,plans)
        rows,helpers=bind_r2(r,result,plans,rows)
        result["rattle"]=dict(status="ABSTAIN",theorems_expected=22,theorems_passed=8,rows=rows,
                                reused_theorems=8,helpers=helpers,helpers_passed=2,helpers_expected=7)
        try:
            prove(r,lean,olean,result,plans,rows,helpers)
        except Exception as e:
            result["rattle"].update(status="ABSTAIN",reason=str(e))
            print("RATTLE_ABSTAIN",e,flush=True)
        after=stage.prev.tree_manifest(olean.parent)
        save(out/"rattle-imports-after.json",after)
        need(before==after,"RATTLE_IMPORT_TREE_CHANGED")
        result["rattle_import_tree_unchanged"]=True
        result["rattle_import_tree_files"]=len(before)
        stage.prev.check_sources(r,paths,"after")
        need(sha(OLD_LEAN)==OLD_LEAN_SHA and sha(lean)==result["rattle_lean_sha256"]
             and sha(olean)==result["rattle_root_olean_sha256"] and sha(emu)==result["sail_emulator_sha256"]
             and sha(out/"DecodeExact.olean")==stage.LAST_OLEAN,"TOOLCHAIN_CHANGED")
        need(all(sha(out/f"StateChunk{i:02d}.olean")==pin for i,pin in enumerate(r2.PINS+[PIN8],1)),"REUSED_PROOF_CHANGED")
        need(all(sha(out/(m+".olean"))==h for m,h in HELPER_PINS.items()),"REUSED_HELPER_CHANGED")
        need(all(sha(stage.prev.INTAKE/p)==h for p,h in stage.prev.PINS.items()),"INPUT_CHANGED")
        need(capture(["git","rev-parse","HEAD"],SOURCE)==commit and
             not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_CHANGED")
        if result["rattle"]["status"]==result["sail"]["status"]=="PASS":
            result.update(verdict="PASS_SCOPED_INDEPENDENT_XOR_STATE_SEMANTICS",
                          next_action="SUPEROPT-FORMAL-02.05_MEMORY_AND_FP64_SEMANTICS")
    except Exception as e:
        result.update(reason=str(e)); print("ABSTAIN",e,flush=True)
    save(out/"result.json",result); seal(out)
    print(json.dumps(result,indent=2),flush=True)
    print("FINAL_MANIFEST_VERIFICATION=PASS\nEVIDENCE="+str(out),flush=True)
    return 0 if result["verdict"].startswith("PASS_") else 2

if __name__=="__main__":
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--commit",required=True)
    sys.exit(main(ap.parse_args().commit))
