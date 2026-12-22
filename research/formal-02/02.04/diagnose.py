#!/usr/bin/env python3
"""FORMAL-02.04-R1: bounded declaration isolation, reuse sealed Sail witnesses."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

# Reuse the published, unchanged stage code and preparation bindings.
import state as stage
from run import ROOT, STATE, OLD_LEAN, OLD_LEAN_SHA, Runner, need, sha, save, seal, capture

SOURCE = Path(__file__).resolve().parent
PRIOR = ROOT / "SUPEROPT-FORMAL-02-04.xwe21xej"
PRIOR_COMMIT = "3f068ca524fc255dbd76df395139935c09ebd5ae"
HEARTBEATS = 1000000
PER_MODULE_SECONDS = 120
TOTAL_SECONDS = 1200
SOURCE_SHA = "9201d52038b1e0ff365655365fe352f3db8eb723a739da1abde5c35104363e82"

def split_source(src):
    footer = src.index("\n#print axioms ")
    decls = list(re.finditer(r"(?m)^(theorem|def) (\w+)\b",src[:footer]))
    need(bool(decls),"SOURCE_DECLARATIONS")
    header=src[:decls[0].start()]
    need(header.count("import DecodeExact")==header.count("set_option maxHeartbeats 0")==1,
         "SOURCE_HEADER")
    expected = re.findall(r"(?m)^#print axioms (\w+)$",src[footer:])
    groups=[]; pending=""
    for i,m in enumerate(decls):
        end=decls[i+1].start() if i+1<len(decls) else footer
        pending+=src[m.start():end]
        if m[1]=="theorem":
            groups.append((m[2],pending)); pending=""
    need(not pending and [n for n,_ in groups]==expected and set(expected)==stage.THEOREMS
         and len(expected)==22,"EXACT_DECLARATION_ORDER")
    need(header+"".join(x for _,x in groups)+src[footer:]==src,"EXACT_DECLARATION_RECONSTRUCTION")
    return header, groups

def bind_sail(r, result, bodies, saved):
    need(saved["research_commit"]==PRIOR_COMMIT
         and saved["verdict"]=="ABSTAIN_STATE_SEMANTICS_INCOMPLETE"
         and saved["rattle"]["status"]=="ABSTAIN"
         and "exit=124" in saved["rattle"]["reason"],"PRIOR_TIMEOUT_CONTRACT")
    need(saved["sail"]["status"]=="PASS" and saved["sail"]["oracle_controls"]==7,
         "PRIOR_SAIL_CONTRACT")
    for key in ["exact_elf_symbols","byte_delta_index","preparation_binding","decoder_binding",
                "rattle_lean_sha256","rattle_root_olean_sha256","sail_emulator_sha256"]:
        need(saved[key]==result[key],"PRIOR_CHAIN "+key)
    need(saved["rattle_import_tree_unchanged"] is True and saved["rattle_import_tree_files"]==2490
         and stage.prev.load(PRIOR/"rattle-imports-after.json")==
             stage.prev.load(r.out/"rattle-imports-before.json"),"PRIOR_IMPORT_CHAIN")
    expected={"fixed":(bodies["fixed"],struct.pack("<4d",7,8,9,10)),
              "defective":(bodies["defective"],struct.pack("<4d",5,6,7,8)),
              "xor_isolated":(bodies["fixed"][:4]+b"\x90"*5+bodies["fixed"][9:],b"\0"*32)}
    need(set(saved["sail"]["cases"])==set(expected),"PRIOR_SAIL_CASES")
    for name,(body,want) in expected.items():
        rec=saved["sail"]["cases"][name]
        executable=PRIOR/(name+".elf")
        raw,elf=stage.prev.read_pick(executable,2)
        binding=stage.prev.load(PRIOR/(name+"-wrapper-binding.json"))
        need(raw==body and sha(executable)==binding["sha256"]
             and elf["symbol_value"]==binding["symbols"]["pick"],"SAIL_ELF "+name)
        stdout=PRIOR/(name+".stdout.bin"); trace=PRIOR/(name+".trace.log")
        need(rec["status"]=="PASS" and rec["synthetic"]==(name=="xor_isolated")
             and sha(stdout)==rec["bytes_sha256"] and sha(trace)==rec["trace_sha256"]
             and stage.verify_state(stdout.read_bytes(),want)==rec["state"],"SAIL_RECORD "+name)
        # Re-evaluate the exact instruction/return trace from the sealed record.
        steps=[(int(a,16),int(b,16)) for a,b in re.findall(
            r"(?m)^\[\d+\] RIP=0x([0-9a-f]+).*? RSP=0x([0-9a-f]+)$",trace.read_text(errors="replace"))]
        pick=binding["symbols"]["pick"]
        ids=[i for i,(rip,_) in enumerate(steps) if rip==pick]
        offsets=[0,4,5,6,7,8,9] if name=="xor_isolated" else [0,4,9]
        need(len(ids)==1 and len(steps)==rec["trace_steps"],"SAIL_STEPS "+name)
        span=steps[ids[0]:ids[0]+len(offsets)+1]
        need([a for a,_ in span]==[pick+x for x in offsets]+[binding["symbols"]["after_call"]]
             and [b for _,b in span]==[rec["state"]["rsp"]-8]*len(offsets)+[rec["state"]["rsp"]]
             and "fault #" not in trace.read_text(errors="replace"),"SAIL_TRACE "+name)
    controls=stage.prev.load(PRIOR/"oracle-controls.json")
    need(controls=={"valid":"PASS",**{x:"PASS_REJECTED" for x in
         ["ymm0","ymm1","rdi","rsp","flags","mxcsr"]}},"ORACLE_RECORD")
    result["sail"]={"status":"PASS","reused":True,"cases":saved["sail"]["cases"],
                    "oracle_controls":7,"scope":saved["sail"]["scope"]}
    print("SAIL_HISTORICAL_WITNESSES=3/3_PASS; NO_EMULATOR_REPLAY",flush=True)

def parse_reports(log):
    rows={}
    for m in re.finditer(r"'Formal0204\.(\w+)' (does not depend on any axioms|depends on axioms: \[(.*?)\])",log):
        need(m[1] not in rows,"DUPLICATE_AXIOM_REPORT")
        rows[m[1]]=[] if m[3] is None else [x.strip() for x in m[3].split(",") if x.strip()]
    return rows

def split_check(r,lean,olean,result):
    src=(r.out/"StateExact.original.lean").read_text()
    header, groups=split_source(src)
    module="DecodeExact"
    plans=[]
    for i,(name,code) in enumerate(groups,1):
        nextmodule=f"StateChunk{i:02d}"
        localheader=header.replace("import DecodeExact","import "+module).replace(
            "set_option maxHeartbeats 0",f"set_option maxHeartbeats {HEARTBEATS}")
        p=r.out/(nextmodule+".lean")
        p.write_text(localheader+code+"\n#print axioms "+name+"\nend Formal0204\n")
        plans.append(dict(module=nextmodule,theorem=name,import_module=module,
                          source_sha256=sha(p),declarations=code))
        module=nextmodule
    save(r.out/"plan.json",plans)
    env=r.env|{"LEAN_PATH":str(r.out)+":"+str(olean.parent),"PATH":str(lean.parent)+":"+r.env["PATH"]}
    r.cmd("rattle-lean-version",[lean,"--version"],env=env)
    smoke=r.out/"ImportSmoke.lean"; smoke.write_text("import DecodeExact\n#check Formal0203.xor_exact\n")
    r.cmd("import-smoke",[lean,smoke],r.out,seconds=60,env=env)
    start=time.monotonic(); rows={}; failure=None
    for i,plan in enumerate(plans,1):
        name=plan["theorem"]; module=plan["module"]
        left=TOTAL_SECONDS-int(time.monotonic()-start)
        if left<=0:
            failure=dict(theorem=name,status="NOT_RUN",reason="TOTAL_BUDGET")
            break
        label=f"chunk-{i:02d}-{name}"
        try:
            log=r.cmd(label,[lean,"-o",r.out/(module+".olean"),r.out/(module+".lean")],
                      r.out,seconds=min(left,PER_MODULE_SECONDS),env=env)
            rr=parse_reports(log)
            need(set(rr)=={name} and set(rr[name])<=stage.prev.AXIOMS,"AXIOM_REPORT "+name)
            need((r.out/(module+".olean")).is_file(),"MISSING_OLEAN")
            rows[name]=dict(status="PASS",axioms=rr[name],olean_sha256=sha(r.out/(module+".olean")))
            print(f"THEOREM {i}/22 {name} PASS",flush=True)
        except Exception as e:
            failure=dict(theorem=name,status="ABSTAIN",reason=str(e),
                         command=r.commands[-1] if r.commands else None)
            logpath=r.out/(label+".log")
            if logpath.is_file():
                print("=== FIRST BLOCKED THEOREM LOG ===",flush=True)
                print("\n".join(logpath.read_text(errors="replace").splitlines()[-60:]),flush=True)
                failure["log_sha256"]=sha(logpath)
            print("FIRST_BLOCKED_THEOREM="+name,flush=True)
            break
        finally:
            save(r.out/"progress.json",dict(passed=rows,first_blocked=failure))
    result["rattle"]=dict(status="ABSTAIN",theorems_expected=22,theorems_passed=len(rows),
                            rows=rows,first_blocked=failure,source_declarations_unchanged=True,
                            proof_mode="SEGMENTED_ORIGINAL_DECLARATIONS")
    if len(rows)==22:
        # An independent final import checks all 22 names and their transitive axioms.
        final=r.out/"StateExact.lean"
        final.write_text("import StateChunk22\n"+"\n".join(
            "#print axioms Formal0204."+p["theorem"] for p in plans)+"\n")
        log=r.cmd("aggregate-axiom-audit",[lean,"-o",r.out/"StateExact.olean",final],
                  r.out,seconds=120,env=env)
        ax=parse_reports(log)
        need(ax=={k:v["axioms"] for k,v in rows.items()},"AGGREGATE_AXIOMS")
        need((r.out/"StateExact.olean").is_file(),"AGGREGATE_OLEAN")
        result["rattle"].update(status="PASS",proof_olean_sha256=sha(r.out/"StateExact.olean"))
    print(f"RATTLE_THEOREMS={len(rows)}/22",flush=True)

def main(commit):
    need(re.fullmatch(r"[a-f0-9]{40}",commit) and capture(["git","rev-parse","HEAD"],SOURCE)==commit,
         "RESEARCH_COMMIT")
    need(capture(["git","branch","--show-current"],SOURCE)=="research/formal-02","RESEARCH_BRANCH")
    need(not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_DIRTY")
    need(subprocess.run(["git","merge-base","--is-ancestor",PRIOR_COMMIT,commit],cwd=SOURCE).returncode==0,
         "PRIOR_ANCESTRY")
    lock=(STATE/"02.04.lock").open("a"); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-04-R1.",dir=ROOT))
    work=Path(tempfile.mkdtemp(prefix="state-diag-",dir=STATE))
    print("EVIDENCE="+str(out),flush=True)
    r=Runner(out,work,1)
    shutil.copyfile(__file__,out/"diagnose.py")
    result=dict(experiment="SUPEROPT-FORMAL-02.04-R1",research_commit=commit,
                verdict="ABSTAIN_STATE_SEMANTICS_INCOMPLETE",production="HOLD",
                architecture_changed=False,system_toolchain_changed=False,model_rebuild=False,
                new_native_kernel_execution=False,formal_machine_code_refinement="NOT_PROVEN",
                external_model_refinement="NOT_PROVEN",full_vaddpd_semantics="NOT_PROVEN",
                sail=dict(status="NOT_RUN"),rattle=dict(status="NOT_RUN"),
                next_action="SUPEROPT-FORMAL-02.04_MINIMAL_PROOF_REPAIR")
    try:
        r.cmd("previous-state-integrity",["sha256sum","--strict","-c","SHA256SUMS"],PRIOR,seconds=300)
        saved=stage.prev.load(PRIOR/"result.json")
        result["previous_state_binding"]=dict(result_sha256=sha(PRIOR/"result.json"),
                                               manifest_sha256=sha(PRIOR/"SHA256SUMS"))
        shutil.copyfile(PRIOR/"result.json",out/"prior-state-result.json")
        shutil.copyfile(PRIOR/"rattle-transition.log",out/"prior-transition.log")
        print("=== ORIGINAL LEAN LOG (TAIL) ===",flush=True)
        print("\n".join((out/"prior-transition.log").read_text(errors="replace").splitlines()[-40:]),flush=True)
        source=SOURCE/"StateExact.lean"
        need(sha(source)==sha(PRIOR/"StateExact.lean")==SOURCE_SHA,"SOURCE_UNCHANGED")
        shutil.copyfile(source,out/"StateExact.original.lean")
        lean,olean,emu,paths,bodies=stage.prev.verify_preflight(r,result)
        before=stage.bind_previous(r,result,bodies,olean)
        bind_sail(r,result,bodies,saved)
        try:
            split_check(r,lean,olean,result)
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
