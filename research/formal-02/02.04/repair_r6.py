#!/usr/bin/env python3
"""FORMAL-02.04-R6: reuse 12 original and all 7 helper proofs; resolve dependent widths."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import repair_r3 as r3
import repair_r4 as r4
import repair_r5 as r5
from repair_r5 import (
    argparse, fcntl, json, os, re, shutil, subprocess, tempfile, time, difflib,
    ROOT, STATE, OLD_LEAN, OLD_LEAN_SHA, Runner, need, sha, save, seal, capture,
    SOURCE, d, stage, r2, PIN8, PIN9, HELPER_PINS, MORE_HELPERS, bind_r2, bind_r4,
)
R5=ROOT/"SUPEROPT-FORMAL-02-04-R5.p5ahrai5"
R5_COMMIT="5731983bab5b192cccccc58103d1d1a8469e6dfb"
PINS_10_12=[
    "cbe58cef710a159e0153644f148b48b6096b24b5a8a9cf728d6e4659657c7a0f",
    "d6b71b93ca2549dc7e4e3608de7bbe935c53e11c484ac13c0a8bc220090aebf8",
    "fc6bba17c3d05d2acf812ded4e35976fc3e4cdee651851adb1a7b6ac1b7d715d",
]
VEC_PIN="3ae063b13ef963fa40af0890035782846c25fd47966f82febda0e0c59eaa5c25"
R5_LOG_SHA="284b101b2fccd317f5ed856cbff938b9daaedfd7d03d4085676b4221cf103001"
PINS=r2.PINS+[PIN8,PIN9]+PINS_10_12
OLD13="""  cases h : r.xcr0.zmmHi256
  · simpa [xorPost, Table.get_set, h] using clear_low256 (r.vec.get 0)
  · simpa [xorPost, Table.get_set, h] using
      congrArg (fun x : Bits 512 => x.slice 0 256) (clear_all512 (r.vec.get 0))"""
OLD14="  simpa [xorPost, Table.get_set, h] using preserve_high256 (r.vec.get 0)"
OLD15="  simpa [xorPost, Table.get_set, h] using clear_all512 (r.vec.get 0)"
# Keep the dependent width inside a constant-result function.  Applying
# congrArg to the existing Boolean hypothesis cannot create an ill-typed
# dependent rewrite of Bits.zext.
COMMON="""let f (b : Bool) : Bits 512 :=
  (r.vec.get 0).splice 0 (Bits.zext (if b then 512 else 256) (0#512))
have hr : (xorPost r).vec.get 0 = f r.xcr0.zmmHi256 := by
  simp [xorPost, Table.get_set, f]"""
def branch(width):
    b="false" if width==256 else "true"
    return COMMON+f"""
have hz : Bits.zext {width} (0#512) = 0#{width} := by
  decide +kernel
have hw : f {b} = (r.vec.get 0).splice 0 (0#{width}) := by
  change (r.vec.get 0).splice 0 (Bits.zext {width} (0#512)) = _
  rw [hz]
have hs : (xorPost r).vec.get 0 = (r.vec.get 0).splice 0 (0#{width}) :=
  hr.trans ((congrArg f h).trans hw)"""
def ind(s,n):
    return "\n".join(" "*n+l for l in s.splitlines())
low0=branch(256)+"""
exact (congrArg (fun x : Bits 512 => x.slice 0 256) hs).trans
  (clear_low256 (r.vec.get 0))"""
low1=branch(512)+"""
have hslice : Bits.slice (0#512) 0 256 = 0#256 := by
  decide +kernel
exact (congrArg (fun x : Bits 512 => x.slice 0 256)
  (hs.trans (clear_all512 (r.vec.get 0)))).trans hslice"""
NEW13="  cases h : r.xcr0.zmmHi256\n  · "+ind(low0,4).lstrip()+"\n  · "+ind(low1,4).lstrip()
NEW14=ind(branch(256)+"""
exact (congrArg (fun x : Bits 512 => x.slice 256 256) hs).trans
  (preserve_high256 (r.vec.get 0))""",2)
NEW15=ind(branch(512)+"""
exact hs.trans (clear_all512 (r.vec.get 0))""",2)
PATCHES={13:(OLD13,NEW13),14:(OLD14,NEW14),15:(OLD15,NEW15)}

def repair_chunk(i,text):
    if i not in PATCHES: return r3.repair_chunk(i,text)
    old,new=PATCHES[i]
    need(text.count(old)==1,"EXACT_PATCH_ANCHOR "+str(i))
    patched=text.replace(old,new)
    need(patched.replace(new,old)==text,"PATCH_REVERSIBILITY")
    headers=lambda s:re.findall(r"(?ms)^theorem\s.*? := by",s)
    need(headers(text)==headers(patched),"THEOREM_STATEMENT_CHANGED")
    return patched

def bind_r5(r,result,plans,rows,helpers):
    r.cmd("r5-integrity",["sha256sum","--strict","-c","SHA256SUMS"],R5,seconds=300)
    p=stage.prev.load(R5/"result.json")
    rr=p["rattle"]; blocked=rr["first_blocked"]
    need(p["research_commit"]==R5_COMMIT and p["verdict"]=="ABSTAIN_STATE_SEMANTICS_INCOMPLETE"
         and rr["status"]=="ABSTAIN" and rr["theorems_passed"]==12 and rr["theorems_expected"]==22
         and rr["helpers_passed"]==rr["helpers_expected"]==7
         and rr["original_theorem_statements_unchanged"] is True
         and blocked["theorem"]=="xor_low256" and blocked["module"]=="StateChunk13"
         and blocked["command"]["exit_code"]==1,"R5_CONTRACT")
    for key in ["previous_state_binding","r1_binding","r2_binding","r3_binding","r4_binding",
                "preparation_binding","decoder_binding","rattle_lean_sha256","rattle_root_olean_sha256",
                "sail_emulator_sha256","exact_elf_symbols","byte_delta_index","sail"]:
        need(p[key]==result[key],"R5_CHAIN "+key)
    need(p["rattle_import_tree_unchanged"] is True and p["rattle_import_tree_files"]==2490
         and stage.prev.load(R5/"rattle-imports-after.json")==stage.prev.load(r.out/"rattle-imports-before.json"),
         "R5_IMPORT_CHAIN")
    need(sha(R5/"StateExact.original.lean")==d.SOURCE_SHA,"R5_SOURCE_PIN")
    need(set(rr["rows"])=={n for _,n,_ in plans[:12]} and
         set(rr["helpers"])==set(helpers)|set(r3.NEW_HELPERS[2][1]),"R5_PROOF_SET")
    for k,v in rows.items(): need(rr["rows"][k]==v,"R5_REUSED_ROW "+k)
    for k,v in helpers.items(): need(rr["helpers"][k]==v,"R5_REUSED_HELPER "+k)
    for i,(module,name,text) in enumerate(plans,1):
        expected=r2.repair_chunk(text) if i==8 else r3.repair_chunk(i,text)
        need((R5/(module+".lean")).read_text()==expected,"R5_MODULE_SOURCE "+module)
        if i<=12:
            pin=PINS[i-1]; rec=rr["rows"][name]
            need(rec["status"]=="PASS" and set(rec["axioms"])<=stage.prev.AXIOMS
                 and sha(R5/(module+".olean"))==pin==rec["olean_sha256"],"R5_PROOF "+module)
            if i>=10: r3.copy_module(R5,r.out,module,pin)
    for m,h in HELPER_PINS.items():
        need(sha(R5/(m+".olean"))==h,"R5_OLD_HELPER_PIN "+m)
    for m,(_,h) in MORE_HELPERS.items():
        need(sha(R5/(m+".olean"))==h,"R5_OLD_HELPER_PIN "+m)
    need(sha(R5/"VecWriteBoundary.lean")==sha(SOURCE/"VecWriteBoundaryR5.lean"),
         "R5_VEC_SOURCE")
    for name in r3.NEW_HELPERS[2][1]:
        rec=rr["helpers"][name]
        need(rec["status"]=="PASS" and set(rec["axioms"])<=stage.prev.AXIOMS
             and VEC_PIN==rec["olean_sha256"],"R5_VEC_HELPER "+name)
    r3.copy_module(R5,r.out,"VecWriteBoundary",VEC_PIN)
    rows={k:dict(v,reused=True) for k,v in rr["rows"].items()}
    helpers={k:dict(v,reused=True) for k,v in rr["helpers"].items()}
    log=R5/"chunk-StateChunk13-xor_low256.log"
    need(sha(log)==R5_LOG_SHA==blocked["log_sha256"] and "Type mismatch" in log.read_text()
         and "sorryAx" in log.read_text(),"R5_ERROR_BINDING")
    shutil.copyfile(log,r.out/"r5-failure.log")
    shutil.copyfile(R5/"result.json",r.out/"r5-result.json")
    result["r5_binding"]=dict(result_sha256=sha(R5/"result.json"),manifest_sha256=sha(R5/"SHA256SUMS"),
         failed_log_sha256=R5_LOG_SHA)
    result["failure_diagnosis"]="CONDITIONAL_DEPENDENT_WIDTH_NOT_SIMPLIFIED"
    result["repair"]="CONGRUENCE_OVER_FIXED_RESULT_FUNCTION_AND_CLOSED_ZERO_WIDTH_EQUALITIES"
    print("R5_REUSED_ORIGINAL_PROOFS=12/12; R5_REUSED_HELPERS=7/7; EXACT_MODULE_SOURCES=22/22",flush=True)
    return rows,helpers

def prove(r,lean,olean,result,plans,rows,helpers):
    for i,(module,name,text) in enumerate(plans,1):
        if i<=12: continue
        new=repair_chunk(i,text)
        if i in PATCHES:
            (r.out/f"chunk{i:02d}.patch").write_text("".join(difflib.unified_diff(
                text.splitlines(True),new.splitlines(True),fromfile="before",tofile="after")))
        (r.out/(module+".lean")).write_text(new)
    result["proof_text_patch"]="EXACT_ORIGINAL_PROOFS_9_10_11_13_14_15; STATEMENTS_UNCHANGED"
    result["proactive_composition_repair"]=[10,11,14,15]
    env=r.env|{"LEAN_PATH":str(r.out)+":"+str(olean.parent),"PATH":str(lean.parent)+":"+r.env["PATH"]}
    r.cmd("rattle-lean-version",[lean,"--version"],env=env)
    smoke=r.out/"ReuseAudit.lean"
    smoke.write_text("import StateChunk12\n"+"\n".join(
        "#print axioms Formal0204."+n for n in list(rows)+list(helpers))+"\n")
    log=r.cmd("reused-proof-axiom-audit",[lean,smoke],r.out,seconds=90,env=env)
    need(d.parse_reports(log)=={k:v["axioms"] for k,v in (rows|helpers).items()},"R5_REUSE_AXIOMS")
    start=time.monotonic(); failure=None
    jobs=[(m,[n],False) for m,n,_ in plans[12:]]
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
                            reused_theorems=12,helpers_expected=7,helpers_passed=len(helpers),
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
    need(subprocess.run(["git","merge-base","--is-ancestor",R5_COMMIT,commit],cwd=SOURCE).returncode==0,
         "R5_ANCESTRY")
    lock=(STATE/"02.04.lock").open("a"); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-04-R6.",dir=ROOT))
    work=Path(tempfile.mkdtemp(prefix="state-repair-",dir=STATE))
    print("EVIDENCE="+str(out),flush=True)
    r=Runner(out,work,1)
    shutil.copyfile(__file__,out/"repair_r6.py")
    shutil.copyfile(SOURCE/"repair_r5.py",out/"repair_r5.py")
    shutil.copyfile(SOURCE/"repair_r4.py",out/"repair_r4.py")
    shutil.copyfile(SOURCE/"repair_r3.py",out/"repair_r3.py")
    result=dict(experiment="SUPEROPT-FORMAL-02.04-R6",research_commit=commit,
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
        rows,helpers=bind_r5(r,result,plans,rows,helpers)
        result["rattle"]=dict(status="ABSTAIN",theorems_expected=22,theorems_passed=12,rows=rows,
                                reused_theorems=12,helpers=helpers,helpers_passed=7,helpers_expected=7)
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
        need(all(sha(out/f"StateChunk{i:02d}.olean")==pin for i,pin in enumerate(PINS,1)),"REUSED_PROOF_CHANGED")
        need(all(sha(out/(m+".olean"))==h for m,h in HELPER_PINS.items()),"REUSED_HELPER_CHANGED")
        need(all(sha(out/(m+".olean"))==h for m,(_,h) in MORE_HELPERS.items()),"R4_REUSED_HELPER_CHANGED")
        need(sha(out/"VecWriteBoundary.olean")==VEC_PIN,"R5_REUSED_VEC_HELPER_CHANGED")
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
