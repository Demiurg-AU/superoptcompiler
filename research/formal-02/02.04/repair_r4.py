#!/usr/bin/env python3
"""FORMAL-02.04-R4: repair the explicit Bits.lane call and recheck from theorem 9."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import repair_r3 as r3
from repair_r3 import (
    argparse, fcntl, json, os, re, shutil, subprocess, tempfile,
    ROOT, STATE, OLD_LEAN, OLD_LEAN_SHA, Runner, need, sha, save, seal, capture,
    SOURCE, d, stage, r2, PIN8, HELPER_PINS, bind_r2, prove,
)
R3=ROOT/"SUPEROPT-FORMAL-02-04-R3.3yd_nz26"
R3_COMMIT="2340e36ad064c689fa21bd1462a8ce7924ef0155"
R3_HELPER_SHA="0afb7d35746b7635b38f6f55f3cad3131b5179db607c4661283ec077e200acd2"
R3_LOG_SHA="5ed570be1ce5a45c2e538a9b255fbef41f25c0af369fa96bb45f3a04093e16ac"

def bind_r3(r,result,plans,rows,helpers):
    r.cmd("r3-integrity",["sha256sum","--strict","-c","SHA256SUMS"],R3,seconds=300)
    p=stage.prev.load(R3/"result.json")
    rr=p["rattle"]; blocked=rr["first_blocked"]
    need(p["research_commit"]==R3_COMMIT and p["verdict"]=="ABSTAIN_STATE_SEMANTICS_INCOMPLETE"
         and rr["status"]=="ABSTAIN" and rr["theorems_passed"]==8 and rr["theorems_expected"]==22
         and rr["helpers_passed"]==2 and rr["helpers_expected"]==7
         and rr["original_theorem_statements_unchanged"] is True
         and blocked["theorem"]=="lane_read_boundary" and blocked["module"]=="LaneReadBoundary"
         and blocked["command"]["exit_code"]==1,"R3_CONTRACT")
    for key in ["previous_state_binding","r1_binding","r2_binding","preparation_binding","decoder_binding",
                "rattle_lean_sha256","rattle_root_olean_sha256","sail_emulator_sha256",
                "exact_elf_symbols","byte_delta_index","sail"]:
        need(p[key]==result[key],"R3_CHAIN "+key)
    need(rr["rows"]==rows and rr["helpers"]==helpers,"R3_REUSED_RECORDS")
    need(p["rattle_import_tree_unchanged"] is True and p["rattle_import_tree_files"]==2490
         and stage.prev.load(R3/"rattle-imports-after.json")==stage.prev.load(r.out/"rattle-imports-before.json"),
         "R3_IMPORT_CHAIN")
    need(sha(R3/"StateExact.original.lean")==d.SOURCE_SHA,"R3_SOURCE_PIN")
    for i,(module,name,text) in enumerate(plans,1):
        expected=r2.repair_chunk(text) if i==8 else r3.repair_chunk(i,text)
        need((R3/(module+".lean")).read_text()==expected,"R3_MODULE_SOURCE "+module)
        if i<=8:
            need(sha(R3/(module+".olean"))==(r2.PINS+[PIN8])[i-1],"R3_PROOF_PIN "+module)
    for m,h in HELPER_PINS.items():
        need(sha(R3/(m+".olean"))==h,"R3_HELPER_PIN "+m)
    for m in ["LaneExpandBoundary","VecWriteBoundary"]:
        need(sha(R3/(m+".lean"))==sha(SOURCE/(m+".lean")),"R3_UNCHANGED_HELPER "+m)
    old=R3/"LaneReadBoundary.lean"
    need(sha(old)==R3_HELPER_SHA,"R3_FAILED_HELPER")
    new=SOURCE/"LaneReadBoundary.lean"
    header=lambda s:s.split("theorem lane_read_boundary",1)[1].split(" := by",1)[0]
    need(header(old.read_text())==header(new.read_text()),"HELPER_STATEMENT_CHANGED")
    log=R3/"helper-LaneReadBoundary-lane_read_boundary.log"
    need(sha(log)==R3_LOG_SHA==blocked["log_sha256"] and "Invalid field `lane`" in log.read_text(),
         "R3_ERROR_BINDING")
    shutil.copyfile(log,r.out/"r3-failure.log")
    shutil.copyfile(old,r.out/"LaneReadBoundary.before.lean")
    shutil.copyfile(R3/"result.json",r.out/"r3-result.json")
    result["r3_binding"]=dict(result_sha256=sha(R3/"result.json"),manifest_sha256=sha(R3/"SHA256SUMS"),
         failed_helper_sha256=R3_HELPER_SHA,failed_log_sha256=R3_LOG_SHA)
    result["failure_diagnosis"]="INVALID_FIELD_BITVEC_LANE"
    result["repair"]="EXPLICIT_BITS_LANE_AND_SEPARATE_CLOSED_LANE_LIST_EQUALITY"
    print("R3_EVIDENCE_AND_10_REUSED_PROOFS=PASS; FAILED_HELPER_HEADER_UNCHANGED",flush=True)

def main(commit):
    need(re.fullmatch(r"[a-f0-9]{40}",commit) and capture(["git","rev-parse","HEAD"],SOURCE)==commit,
         "RESEARCH_COMMIT")
    need(capture(["git","branch","--show-current"],SOURCE)=="research/formal-02","RESEARCH_BRANCH")
    need(not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_DIRTY")
    need(subprocess.run(["git","merge-base","--is-ancestor",R3_COMMIT,commit],cwd=SOURCE).returncode==0,
         "R3_ANCESTRY")
    lock=(STATE/"02.04.lock").open("a"); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-04-R4.",dir=ROOT))
    work=Path(tempfile.mkdtemp(prefix="state-repair-",dir=STATE))
    print("EVIDENCE="+str(out),flush=True)
    r=Runner(out,work,1)
    shutil.copyfile(__file__,out/"repair_r4.py")
    shutil.copyfile(SOURCE/"repair_r3.py",out/"repair_r3.py")
    result=dict(experiment="SUPEROPT-FORMAL-02.04-R4",research_commit=commit,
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
        bind_r3(r,result,plans,rows,helpers)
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
