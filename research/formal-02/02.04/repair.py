#!/usr/bin/env python3
"""FORMAL-02.04-R2: reuse seven sealed proofs; split XOR transition at read/write boundary."""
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

import diagnose as d
import state as stage
from run import ROOT, STATE, OLD_LEAN, OLD_LEAN_SHA, Runner, need, sha, save, seal, capture

SOURCE=Path(__file__).resolve().parent
R1=ROOT/"SUPEROPT-FORMAL-02-04-R1.nn9d2bqs"
R1_COMMIT="834f3a6272eaf57fa7cc95674ff090d9c0d45465"
PINS=[
    "f9c65fed1bf267f689c450da19adf77a823dc74ce35e772238c6be6aa8af8f58",
    "e8dbb594cd6915fe9227f0f48721d2f0b542b999bb3b266cdcf0d6a0a2700414",
    "0c0ffcc41aa947be1d88b5c8719cabc93fcb0677a3f21377e05956f82545b663",
    "99c08b65b163e398814ee54005c12b1d04e825a33f504eaf3c6a303e59bfedde",
    "b540b18ff9a080396e7551cf2169758a53758a735c2af417d8d9d2265303e1d6",
    "58d1eab7ee675a674fad113605697c77bd76fc201d4b5f4cc55064ba74a3ad85",
    "427635c3207b5d20e33e69162038a97665b7c3286efc074f97144c6f9a7abdcf",
]
OLD_PROOF="""theorem xor_exec_to_lanes (cpu : CpuModel) (r : Regs) :
    Sem.run xorExpected.exec cpu r =
    Sem.run (writeLanes xorShape 0 (rawXor r)) cpu r := by
  rfl"""
NEW_PROOF=OLD_PROOF.removesuffix("  rfl")+"""  exact (congrArg (fun m : Sem Unit => Sem.run m cpu r) xor_exec_expanded).trans
    (xor_read_boundary (writeLanes xorShape 0) cpu r)"""
HELPERS=[("XorReadBoundary","xor_read_boundary"),("XorExpandBoundary","xor_exec_expanded")]

def original_plan(src):
    header, groups=d.split_source(src)
    plans=[]; parent="DecodeExact"
    for i,(name,code) in enumerate(groups,1):
        m=f"StateChunk{i:02d}"
        text=header.replace("import DecodeExact","import "+parent).replace(
            "set_option maxHeartbeats 0",f"set_option maxHeartbeats {d.HEARTBEATS}")+code+(
            "\n#print axioms "+name+"\nend Formal0204\n")
        plans.append((m,name,text))
        parent=m
    return plans

def repair_chunk(text):
    need(text.count("import StateChunk07")==1 and text.count(OLD_PROOF)==1,"EXACT_PATCH_ANCHOR")
    repaired=text.replace("import StateChunk07","import XorExpandBoundary").replace(OLD_PROOF,NEW_PROOF)
    need(repaired.replace("import XorExpandBoundary","import StateChunk07").replace(NEW_PROOF,OLD_PROOF)==text,
         "PATCH_REVERSIBILITY")
    need(OLD_PROOF.split(" := by")[0]==NEW_PROOF.split(" := by")[0],"THEOREM_STATEMENT_CHANGED")
    return repaired

def bind_r1(r,result,plans):
    r.cmd("r1-integrity",["sha256sum","--strict","-c","SHA256SUMS"],R1,seconds=300)
    p=stage.prev.load(R1/"result.json")
    need(p["research_commit"]==R1_COMMIT and p["verdict"]=="ABSTAIN_STATE_SEMANTICS_INCOMPLETE"
         and p["rattle"]["theorems_passed"]==7 and p["rattle"]["theorems_expected"]==22
         and p["rattle"]["first_blocked"]["theorem"]=="xor_exec_to_lanes"
         and p["rattle"]["first_blocked"]["command"]["exit_code"]==124
         and p["rattle"]["source_declarations_unchanged"] is True,"R1_CONTRACT")
    need(p["previous_state_binding"]==result["previous_state_binding"]
         and p["sail"]==result["sail"],"R1_SAIL_CHAIN")
    need(sha(R1/"StateExact.original.lean")==d.SOURCE_SHA,"R1_SOURCE_PIN")
    for key in ["preparation_binding","decoder_binding","rattle_lean_sha256","rattle_root_olean_sha256",
                "sail_emulator_sha256","exact_elf_symbols","byte_delta_index"]:
        need(p[key]==result[key],"R1_CHAIN "+key)
    need(p["rattle_import_tree_unchanged"] is True and p["rattle_import_tree_files"]==2490
         and stage.prev.load(R1/"rattle-imports-after.json")==stage.prev.load(r.out/"rattle-imports-before.json"),
         "R1_IMPORT_CHAIN")
    records=p["rattle"]["rows"]
    need(set(records)=={name for _,name,_ in plans[:7]},"R1_PROOF_SET")
    for i,(module,name,text) in enumerate(plans,1):
        need((R1/(module+".lean")).read_text()==text,"R1_MODULE_SOURCE "+module)
        if i<=7:
            rec=records[name]
            need(rec["status"]=="PASS" and set(rec["axioms"])<=stage.prev.AXIOMS
                 and sha(R1/(module+".olean"))==PINS[i-1]==rec["olean_sha256"],"R1_OLEAN "+module)
            for artifact in sorted(R1.glob(module+".olean*")):
                if artifact.is_file(): shutil.copyfile(artifact,r.out/artifact.name)
            shutil.copyfile(R1/(module+".lean"),r.out/(module+".lean"))
    shutil.copyfile(R1/"result.json",r.out/"r1-result.json")
    shutil.copyfile(R1/"chunk-08-xor_exec_to_lanes.log",r.out/"r1-chunk08.log")
    need(sha(r.out/"r1-chunk08.log")==p["rattle"]["first_blocked"]["log_sha256"],"R1_TIMEOUT_LOG")
    result["r1_binding"]=dict(result_sha256=sha(R1/"result.json"),manifest_sha256=sha(R1/"SHA256SUMS"))
    print("R1_VERIFIED_PROOFS_REUSED=7/7; EXACT_MODULE_SOURCES=22/22",flush=True)
    return {k:dict(v,reused=True) for k,v in records.items()}

def prove(r,lean,olean,result,plans,rows):
    for i,(module,name,text) in enumerate(plans,1):
        if i<=7: continue
        if i==8:
            new=repair_chunk(text)
            (r.out/"chunk08.patch").write_text("".join(difflib.unified_diff(
                text.splitlines(True),new.splitlines(True),fromfile="before",tofile="after")))
            text=new
        (r.out/(module+".lean")).write_text(text)
    for module,_ in HELPERS:
        shutil.copyfile(SOURCE/(module+".lean"),r.out/(module+".lean"))
    result["proof_text_patch"]="EXACT_ONE_ORIGINAL_PROOF; STATEMENT_UNCHANGED"
    result["module08_import_changed_for_helpers"]=True
    env=r.env|{"LEAN_PATH":str(r.out)+":"+str(olean.parent),"PATH":str(lean.parent)+":"+r.env["PATH"]}
    r.cmd("rattle-lean-version",[lean,"--version"],env=env)
    smoke=r.out/"ReuseAudit.lean"
    smoke.write_text("import StateChunk07\n"+"\n".join(
        "#print axioms Formal0204."+name for _,name,_ in plans[:7])+"\n")
    log=r.cmd("reused-proof-axiom-audit",[lean,smoke],r.out,seconds=90,env=env)
    need(d.parse_reports(log)=={k:v["axioms"] for k,v in rows.items()},"R1_REUSE_AXIOMS")
    start=time.monotonic(); helpers={}; failure=None
    jobs=[(m,n,True) for m,n in HELPERS]+[(m,n,False) for m,n,_ in plans[7:]]
    for module,name,helper in jobs:
        left=d.TOTAL_SECONDS-int(time.monotonic()-start)
        if left<=0:
            failure=dict(theorem=name,status="NOT_RUN",reason="TOTAL_BUDGET")
            break
        label=("helper-" if helper else "chunk-")+module+"-"+name
        try:
            log=r.cmd(label,[lean,"-o",r.out/(module+".olean"),r.out/(module+".lean")],
                      r.out,seconds=min(left,d.PER_MODULE_SECONDS),env=env)
            rr=d.parse_reports(log)
            need(set(rr)=={name} and set(rr[name])<=stage.prev.AXIOMS,"AXIOM_REPORT "+name)
            need((r.out/(module+".olean")).is_file(),"MISSING_OLEAN")
            rec=dict(status="PASS",axioms=rr[name],olean_sha256=sha(r.out/(module+".olean")),reused=False)
            (helpers if helper else rows)[name]=rec
            print(("HELPER" if helper else f"THEOREM {len(rows)}/22"),name,"PASS",flush=True)
        except Exception as e:
            failure=dict(theorem=name,status="ABSTAIN",reason=str(e),helper=helper,
                         command=r.commands[-1] if r.commands else None)
            f=r.out/(label+".log")
            if f.is_file():
                failure["log_sha256"]=sha(f)
                print("=== FIRST BLOCKED PROOF LOG ===",flush=True)
                print("\n".join(f.read_text(errors="replace").splitlines()[-60:]),flush=True)
            print("FIRST_BLOCKED_PROOF="+name,flush=True)
            break
        finally:
            save(r.out/"progress.json",dict(passed=rows,helpers=helpers,first_blocked=failure))
    result["rattle"]=dict(status="ABSTAIN",theorems_expected=22,theorems_passed=len(rows),
                            reused_theorems=7,helpers_expected=2,helpers_passed=len(helpers),
                            helpers=helpers,rows=rows,first_blocked=failure,
                            original_theorem_statements_unchanged=True,proof_mode="SEGMENTED_BOUNDARY_REPAIR")
    if len(rows)==22 and len(helpers)==2:
        final=r.out/"StateExact.lean"
        final.write_text("import StateChunk22\n"+"\n".join(
            "#print axioms Formal0204."+name for _,name,_ in plans)+"\n")
        log=r.cmd("aggregate-axiom-audit",[lean,"-o",r.out/"StateExact.olean",final],
                  r.out,seconds=120,env=env)
        need(d.parse_reports(log)=={k:v["axioms"] for k,v in rows.items()},"AGGREGATE_AXIOMS")
        need((r.out/"StateExact.olean").is_file(),"AGGREGATE_OLEAN")
        result["rattle"].update(status="PASS",proof_olean_sha256=sha(r.out/"StateExact.olean"))
    print(f"RATTLE_THEOREMS={len(rows)}/22; HELPERS={len(helpers)}/2",flush=True)

def main(commit):
    need(re.fullmatch(r"[a-f0-9]{40}",commit) and capture(["git","rev-parse","HEAD"],SOURCE)==commit,
         "RESEARCH_COMMIT")
    need(capture(["git","branch","--show-current"],SOURCE)=="research/formal-02","RESEARCH_BRANCH")
    need(not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_DIRTY")
    need(subprocess.run(["git","merge-base","--is-ancestor",R1_COMMIT,commit],cwd=SOURCE).returncode==0,
         "R1_ANCESTRY")
    lock=(STATE/"02.04.lock").open("a"); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-04-R2.",dir=ROOT))
    work=Path(tempfile.mkdtemp(prefix="state-repair-",dir=STATE))
    print("EVIDENCE="+str(out),flush=True)
    r=Runner(out,work,1)
    shutil.copyfile(__file__,out/"repair.py")
    result=dict(experiment="SUPEROPT-FORMAL-02.04-R2",research_commit=commit,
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
        plans=original_plan(source.read_text())
        lean,olean,emu,paths,bodies=stage.prev.verify_preflight(r,result)
        before=stage.bind_previous(r,result,bodies,olean)
        d.bind_sail(r,result,bodies,saved)
        rows=bind_r1(r,result,plans)
        result["rattle"]=dict(status="ABSTAIN",theorems_expected=22,theorems_passed=7,rows=rows,
                                reused_theorems=7)
        try:
            prove(r,lean,olean,result,plans,rows)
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
        need(all(sha(out/f"StateChunk{i:02d}.olean")==pin for i,pin in enumerate(PINS,1)),"REUSED_PROOF_CHANGED")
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
