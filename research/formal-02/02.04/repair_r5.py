#!/usr/bin/env python3
"""FORMAL-02.04-R5: reuse 9/22 original and 4/7 helper proofs; resume at vector write."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import repair_r3 as r3
import repair_r4 as r4
from repair_r3 import (
    argparse, fcntl, json, os, re, shutil, subprocess, tempfile, time, difflib,
    ROOT, STATE, OLD_LEAN, OLD_LEAN_SHA, Runner, need, sha, save, seal, capture,
    SOURCE, d, stage, r2, PIN8, HELPER_PINS, bind_r2,
)
R4=ROOT/"SUPEROPT-FORMAL-02-04-R4.3kqk_re0"
R4_COMMIT="4e5775e695e466776f8f86a5aead6619d72b6b89"
PIN9="99b756b88e80968805a2c6b77ecec7f4ac15b73d509196fb9f0c16947ae96945"
MORE_HELPERS={
    "LaneReadBoundary":("lane_read_boundary","7308de7978ac2c026ad286828a0da2bf3e9a1e72fd37b9c24fea516d064feae7"),
    "LaneExpandBoundary":("zero_lanes_expanded","71603b355c6dc64c968bfc811af9980a50bfb95aa27c7fc75883527fa83172eb"),
}
R4_LOG_SHA="9bcc2983ddd8a99562c3528bc321db2f4d8586949d9b9cd5154af7ad6a45d9b1"

def bind_r4(r,result,plans,rows,helpers):
    r.cmd("r4-integrity",["sha256sum","--strict","-c","SHA256SUMS"],R4,seconds=300)
    p=stage.prev.load(R4/"result.json")
    rr=p["rattle"]; blocked=rr["first_blocked"]
    need(p["research_commit"]==R4_COMMIT and p["verdict"]=="ABSTAIN_STATE_SEMANTICS_INCOMPLETE"
         and rr["status"]=="ABSTAIN" and rr["theorems_passed"]==9 and rr["theorems_expected"]==22
         and rr["helpers_passed"]==4 and rr["helpers_expected"]==7
         and rr["original_theorem_statements_unchanged"] is True
         and blocked["module"]=="VecWriteBoundary" and blocked["command"]["exit_code"]==1,
         "R4_CONTRACT")
    for key in ["previous_state_binding","r1_binding","r2_binding","r3_binding","preparation_binding",
                "decoder_binding","rattle_lean_sha256","rattle_root_olean_sha256","sail_emulator_sha256",
                "exact_elf_symbols","byte_delta_index","sail"]:
        need(p[key]==result[key],"R4_CHAIN "+key)
    need(p["rattle_import_tree_unchanged"] is True and p["rattle_import_tree_files"]==2490
         and stage.prev.load(R4/"rattle-imports-after.json")==stage.prev.load(r.out/"rattle-imports-before.json"),
         "R4_IMPORT_CHAIN")
    need(sha(R4/"StateExact.original.lean")==d.SOURCE_SHA,"R4_SOURCE_PIN")
    need(set(rr["rows"])==set(rows)|{"zero_lanes_to_write"} and
         set(rr["helpers"])==set(helpers)|{n for n,_ in MORE_HELPERS.values()},"R4_PROOF_SET")
    for k,v in rows.items(): need(rr["rows"][k]==v,"R4_REUSED_ROW "+k)
    for k,v in helpers.items(): need(rr["helpers"][k]==v,"R4_REUSED_HELPER "+k)
    for i,(module,name,text) in enumerate(plans,1):
        expected=r2.repair_chunk(text) if i==8 else r3.repair_chunk(i,text)
        need((R4/(module+".lean")).read_text()==expected,"R4_MODULE_SOURCE "+module)
        if i<=9:
            pin=(r2.PINS+[PIN8,PIN9])[i-1]
            rec=rr["rows"][name]
            need(rec["status"]=="PASS" and set(rec["axioms"])<=stage.prev.AXIOMS
                 and sha(R4/(module+".olean"))==pin==rec["olean_sha256"],"R4_PROOF "+module)
            if i==9: r3.copy_module(R4,r.out,module,pin)
    for m,h in HELPER_PINS.items():
        need(sha(R4/(m+".olean"))==h,"R4_OLD_HELPER_PIN "+m)
    for module,(name,pin) in MORE_HELPERS.items():
        rec=rr["helpers"][name]
        need(rec["status"]=="PASS" and set(rec["axioms"])<=stage.prev.AXIOMS
             and pin==rec["olean_sha256"] and sha(R4/(module+".lean"))==sha(SOURCE/(module+".lean")),
             "R4_HELPER "+name)
        r3.copy_module(R4,r.out,module,pin)
    rows={k:dict(v,reused=True) for k,v in rr["rows"].items()}
    helpers={k:dict(v,reused=True) for k,v in rr["helpers"].items()}
    log=R4/"helper-VecWriteBoundary-vec_write_expanded.log"
    need(sha(log)==R4_LOG_SHA==blocked["log_sha256"] and "vec_zero_boundary" in log.read_text()
         and "vec_set_zero_run" in log.read_text() and "sorryAx" in log.read_text(),"R4_ERROR_BINDING")
    old=R4/"VecWriteBoundary.lean"
    need(sha(old)==sha(SOURCE/"VecWriteBoundary.lean"),"R4_FAILED_SOURCE")
    new=SOURCE/"VecWriteBoundaryR5.lean"
    headers=lambda s:re.findall(r"(?ms)^theorem\s.*? := by",s)
    need(headers(old.read_text())==headers(new.read_text()) and len(headers(new.read_text()))==3,
         "R5_HELPER_STATEMENTS_CHANGED")
    shutil.copyfile(log,r.out/"r4-failure.log")
    shutil.copyfile(old,r.out/"VecWriteBoundary.before.lean")
    shutil.copyfile(R4/"result.json",r.out/"r4-result.json")
    result["r4_binding"]=dict(result_sha256=sha(R4/"result.json"),manifest_sha256=sha(R4/"SHA256SUMS"),
         failed_helper_sha256=sha(old),failed_log_sha256=R4_LOG_SHA)
    result["failure_diagnosis"]="CLOSED_ZERO_SPLICE_NOT_DEFINITIONAL_AND_UNAPPLIED_XORPOST"
    result["repair"]="SEPARATE_KERNEL_ZERO_SPLICE_EQUALITY_AND_POINTWISE_STATE_TRANSITION"
    print("R4_REUSED_ORIGINAL_PROOFS=9/9; R4_REUSED_HELPERS=4/4; EXACT_MODULE_SOURCES=22/22",flush=True)
    return rows,helpers

def prove(r,lean,olean,result,plans,rows,helpers):
    for i,(module,name,text) in enumerate(plans,1):
        if i<=9: continue
        new=r3.repair_chunk(i,text)
        if i in r3.PATCHES:
            (r.out/f"chunk{i:02d}.patch").write_text("".join(difflib.unified_diff(
                text.splitlines(True),new.splitlines(True),fromfile="before",tofile="after")))
        (r.out/(module+".lean")).write_text(new)
    shutil.copyfile(SOURCE/"VecWriteBoundaryR5.lean",r.out/"VecWriteBoundary.lean")
    result["proof_text_patch"]="EXACT_ORIGINAL_PROOFS_9_10_11; STATEMENTS_UNCHANGED"
    result["proactive_composition_repair"]=[10,11]
    env=r.env|{"LEAN_PATH":str(r.out)+":"+str(olean.parent),"PATH":str(lean.parent)+":"+r.env["PATH"]}
    r.cmd("rattle-lean-version",[lean,"--version"],env=env)
    smoke=r.out/"ReuseAudit.lean"
    smoke.write_text("import StateChunk09\n"+"\n".join(
        "#print axioms Formal0204."+n for n in list(rows)+list(helpers))+"\n")
    log=r.cmd("reused-proof-axiom-audit",[lean,smoke],r.out,seconds=90,env=env)
    need(d.parse_reports(log)=={k:v["axioms"] for k,v in (rows|helpers).items()},"R4_REUSE_AXIOMS")
    start=time.monotonic(); failure=None
    jobs=[(r3.NEW_HELPERS[2][0],r3.NEW_HELPERS[2][1],True)]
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
                            reused_theorems=9,helpers_expected=7,helpers_passed=len(helpers),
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
    need(subprocess.run(["git","merge-base","--is-ancestor",R4_COMMIT,commit],cwd=SOURCE).returncode==0,
         "R4_ANCESTRY")
    lock=(STATE/"02.04.lock").open("a"); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-04-R5.",dir=ROOT))
    work=Path(tempfile.mkdtemp(prefix="state-repair-",dir=STATE))
    print("EVIDENCE="+str(out),flush=True)
    r=Runner(out,work,1)
    shutil.copyfile(__file__,out/"repair_r5.py")
    shutil.copyfile(SOURCE/"repair_r4.py",out/"repair_r4.py")
    shutil.copyfile(SOURCE/"repair_r3.py",out/"repair_r3.py")
    result=dict(experiment="SUPEROPT-FORMAL-02.04-R5",research_commit=commit,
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
        r4.bind_r3(r,result,plans,rows,helpers)
        rows,helpers=bind_r4(r,result,plans,rows,helpers)
        result["rattle"]=dict(status="ABSTAIN",theorems_expected=22,theorems_passed=9,rows=rows,
                                reused_theorems=9,helpers=helpers,helpers_passed=4,helpers_expected=7)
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
        need(all(sha(out/f"StateChunk{i:02d}.olean")==pin for i,pin in enumerate(r2.PINS+[PIN8,PIN9],1)),"REUSED_PROOF_CHANGED")
        need(all(sha(out/(m+".olean"))==h for m,h in HELPER_PINS.items()),"REUSED_HELPER_CHANGED")
        need(all(sha(out/(m+".olean"))==h for m,(_,h) in MORE_HELPERS.items()),"R4_REUSED_HELPER_CHANGED")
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
