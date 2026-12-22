#!/usr/bin/env python3
"""FORMAL-02.05.03: exact-rational rounding and operand class routes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import memory as memory_stage
import route
from run import ROOT, STATE, PRIOR, OLD_LEAN, OLD_LEAN_SHA, Runner, need, sha, save, seal, capture

SOURCE = Path(__file__).resolve().parent
prev, stage = route.prev, route.stage
bind_route = memory_stage.bind_route
bind_local = memory_stage.bind_local
TABLE_BLOB = memory_stage.TABLE_BLOB
MEMORY = ROOT/"SUPEROPT-FORMAL-02-05-02.vqfz0xpv"
MEMORY_COMMIT = "89c2f8ce6556dc8d97d7ccb72f370f28e9219c01"
MEMORY_PINS = {
    "LocalRead":"ee12e4171bcddd4490756396bb9744e0db6c0f52d78d09f6268abbb453b0ab75",
    "RattleRead":"dc0eda76176483b3cdea7a84b06c65da28aa7b9d1d97d1193e81b9cdd08b2798",
}
SHARED_PIN = "add44035f35fe04a7e9c75f187355a637dcc73916d2380a18a2bb3bbb5468dfa"
MXCSR_BLOB = "2c404e5bf5bdecb20a5926219a34ea91c471ceac"
MODULES = {
    "LocalFP64":("Formal020503Local",{"raw_contract_binding","quad_contract_binding","local_fp_admitted"}),
    "ExactRoundRoute":("Formal020503Rattle",{"exact_round_div","normal_excess","subnormal_excess",
        "round_value_no_flush","normal_round_value","subnormal_round_value","zero_exact_sum"}),
    "FPLaneRoute":("Formal020503Rattle",{"exponent_binding","fraction_binding","zero_unpack",
        "lane_finite_from_unpack","lane_infinity_from_unpack","lane_nan_from_unpack",
        "normal_unpack","subnormal_unpack","lane_normal_code","lane_subnormal_code",
        "lane_infinity_code","lane_nan_code"}),
}

def bind_memory(r,result,before,local):
    r.cmd("prior-memory-integrity",["sha256sum","--strict","-c","SHA256SUMS"],MEMORY,seconds=300)
    p=prev.load(MEMORY/"result.json")
    need(p["research_commit"]==MEMORY_COMMIT and
         p["verdict"]=="PASS_SCOPED_RESOLVED_BYTE_READ_RELATION" and
         p["theorems_expected"]==p["theorems_passed"]==13 and
         p["prior_axiom_reports"]==43 and p["shared_read_source_sha256"]==SHARED_PIN and
         p["rattle_import_tree_unchanged"] is True,"MEMORY_CONTRACT")
    for k in ["preparation_binding","decoder_binding","r9_binding","route_binding","local_binding",
              "rattle_lean_sha256","rattle_root_olean_sha256","sail_emulator_sha256",
              "exact_elf_symbols","byte_delta_index"]:
        need(p[k]==result[k],"MEMORY_CHAIN "+k)
    need(before==prev.load(MEMORY/"rattle-imports-after.json"),"MEMORY_IMPORT_TREE")
    rows=p["new_proofs"]
    need(set(rows)==set().union(*(v[1] for v in memory_stage.MODULES.values())),"MEMORY_THEOREM_SET")
    copied={}
    local_copied={}
    for mod,folder,dest,prefix,bindings in [
        ("RattleRead",MEMORY,r.out,"",copied),
        ("LocalRead",MEMORY/"local-model",local,"local-model/",local_copied)]:
        names=memory_stage.MODULES[mod][1]
        need(sha(SOURCE/(mod+".lean"))==sha(folder/(mod+".lean")),"MEMORY_SOURCE "+mod)
        need(sha(folder/(mod+".olean"))==MEMORY_PINS[mod],"MEMORY_OLEAN "+mod)
        need(all(rows[n]["status"]=="PASS" and set(rows[n]["axioms"])<=prev.AXIOMS and
            rows[n]["olean_sha256"]==MEMORY_PINS[mod] for n in names),"MEMORY_AXIOMS "+mod)
        need(sha(folder/"SharedRead.lean")==SHARED_PIN==sha(SOURCE/"SharedRead.lean"),"SHARED_PIN")
        for m in [mod,"SharedRead"]:
            bindings.update(memory_stage.manifest_copy(MEMORY,[folder/(m+".lean"),
                *sorted(folder.glob(m+".olean*"))],dest,prefix=prefix))
    d=PRIOR/"fresh"
    rec=prev.load(PRIOR/"replay-records.json")["FPContract"]
    need(sha(d/"FPContract.lean")==rec["source_sha256"]=="1fbabe8ed0fb6cc812ac24bf893f6d5f42abf7358c8f1bb610d85b0e048db38a" and
         sha(d/"FPContract.olean")==rec["rebuilt_olean_sha256"] and rec["bit_identical_olean"] is True,
         "LOCAL_FP_MODEL")
    need(all(set(v)<=prev.AXIOMS for v in rec["axioms"].values()),"LOCAL_FP_AXIOMS")
    local_copied.update(memory_stage.manifest_copy(PRIOR,[d/"FPContract.lean",
        *sorted(d.glob("FPContract.olean*"))],local,prefix="fresh/"))
    result["memory_binding"]=dict(result_sha256=sha(MEMORY/"result.json"),
        manifest_sha256=sha(MEMORY/"SHA256SUMS"),theorems=13,proof_pins=MEMORY_PINS,
        shared_source_sha256=SHARED_PIN,fp_contract_source_sha256=rec["source_sha256"])
    shutil.copyfile(MEMORY/"result.json",r.out/"memory-result.json")
    shutil.copyfile(MEMORY/"SHA256SUMS",r.out/"memory-manifest.txt")
    return ([{n:rows[n] for n in memory_stage.MODULES[m][1]} for m in ["LocalRead","RattleRead"]],
            copied,local_copied)

def main(commit):
    need(re.fullmatch(r"[a-f0-9]{40}",commit) and capture(["git","rev-parse","HEAD"],SOURCE)==commit,
         "RESEARCH_COMMIT")
    need(capture(["git","branch","--show-current"],SOURCE)=="research/formal-02","RESEARCH_BRANCH")
    need(not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_DIRTY")
    need(subprocess.run(["git","merge-base","--is-ancestor",MEMORY_COMMIT,commit],
                       cwd=SOURCE).returncode==0,"MEMORY_ANCESTRY")
    lock=(STATE/"02.05.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-05-03.",dir=ROOT))
    work=Path(tempfile.mkdtemp(prefix="fp-lane-check-",dir=STATE))
    print("EVIDENCE="+str(out),flush=True)
    r=Runner(out,work,1)
    local=out/"local-model"
    local.mkdir()
    shutil.copyfile(__file__,out/"fp_lane.py")
    for mod in ["SharedFP64","ExactRoundRoute","FPLaneRoute"]:
        shutil.copyfile(SOURCE/(mod+".lean"),out/(mod+".lean"))
    for mod in ["SharedFP64","LocalFP64"]:
        shutil.copyfile(SOURCE/(mod+".lean"),local/(mod+".lean"))
    result=dict(experiment="SUPEROPT-FORMAL-02.05.03",research_commit=commit,
        verdict="ABSTAIN_FP64_LANE_ROUTE_INCOMPLETE",production="HOLD",
        architecture_changed=False,system_toolchain_changed=False,
        model_rebuild=False,new_native_kernel_execution=False,
        formal_machine_code_refinement="NOT_PROVEN",external_model_refinement="NOT_PROVEN",
        full_memory_semantics="NOT_PROVEN",full_vaddpd_semantics="NOT_PROVEN",
        full_fp64_semantics="NOT_PROVEN",resolved_byte_relation="NOT_REVALIDATED",fp64_lane_raw_equivalence="NOT_PROVEN",
        theorems_expected=sum(len(v[1]) for v in MODULES.values()),theorems_passed=0,
        new_proofs={},next_action="SUPEROPT-FORMAL-02.05.03_DIAGNOSTIC")
    try:
        lean,olean,emu,paths,bodies=prev.verify_preflight(r,result)
        before=stage.bind_previous(r,result,bodies,olean)
        old,copied=route.bind_r9(r,result,before)
        route_rows,route_copies=bind_route(r,result,before)
        copied.update(route_copies)
        local_copies=bind_local(r,result,local)
        memory_rows,mem_copies,local_mem=bind_memory(r,result,before,local)
        copied.update(mem_copies)
        local_copies.update(local_mem)
        source_path=next(path for name,path,_ in paths if name=="rattle")
        upstream=route.bind_sources(r,result,source_path)
        rel="Base/Table.lean"
        table=source_path/route.ROOT_PATH/rel
        need(capture(["git","hash-object",str(table)],source_path)==TABLE_BLOB==
             capture(["git","rev-parse","HEAD:"+route.ROOT_PATH+rel],source_path),"TABLE_SOURCE")
        target=out/"source-binding"/rel
        shutil.copyfile(table,target)
        upstream[rel]=dict(git_blob=TABLE_BLOB,sha256=sha(target))
        rel="State/Mxcsr.lean"
        src=source_path/route.ROOT_PATH/rel
        need(capture(["git","hash-object",str(src)],source_path)==MXCSR_BLOB==
             capture(["git","rev-parse","HEAD:"+route.ROOT_PATH+rel],source_path),"MXCSR_SOURCE")
        target=out/"source-binding"/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,target)
        upstream[rel]=dict(git_blob=MXCSR_BLOB,sha256=sha(target))
        save(out/"upstream-source-binding.json",upstream)
        result["upstream_sources_bound"]=len(upstream)
        env=r.env|{"LEAN_PATH":str(out)+":"+str(olean.parent),"PATH":str(lean.parent)+":"+r.env["PATH"]}
        old_env=r.env|{"LEAN_PATH":str(local),"PATH":str(OLD_LEAN.parent)+":"+r.env["PATH"]}
        audit=out/"ReuseMemoryAudit.lean"
        audit.write_text("import RattleRead\n"+
            "\n".join("#print axioms Formal0204."+n for n in sorted(old))+"\n"+
            "\n".join("#print axioms Formal020501."+n for n in sorted(route_rows))+"\n"+
            "\n".join("#print axioms Formal020502Rattle."+n for n in sorted(memory_rows[1]))+"\n")
        log=r.cmd("reused-axiom-audit",[lean,audit],out,seconds=120,env=env)
        for ns,rows in [("Formal0204",old),("Formal020501",route_rows),("Formal020502Rattle",memory_rows[1])]:
            actual=route.reports(log,ns)
            need(set(actual)==set(rows) and all(set(actual[k])==set(v["axioms"])
                 for k,v in rows.items()),"LIVE_AXIOMS "+ns)
        local_audit=local/"ReuseLocalAudit.lean"
        local_audit.write_text("import LocalRead\n"+"\n".join(
            "#print axioms Formal020502Local."+n for n in sorted(memory_rows[0]))+"\n")
        local_log=r.cmd("reused-local-axiom-audit",[OLD_LEAN,local_audit],local,seconds=120,env=old_env)
        actual=route.reports(local_log,"Formal020502Local")
        need(set(actual)==set(memory_rows[0]) and all(set(actual[k])==set(v["axioms"])
             for k,v in memory_rows[0].items()),"LIVE_LOCAL_AXIOMS")
        result["prior_axiom_reports"]=56
        result["resolved_byte_relation"]="PASS_PREVIOUS_CONDITIONAL_VALUE_BRIDGE"
        print("PRIOR_AXIOM_REPORTS=56/56_PASS",flush=True)
        need(sha(OLD_LEAN)==OLD_LEAN_SHA,"LOCAL_LEAN_PIN")
        common=sha(out/"SharedFP64.lean")
        need(common==sha(local/"SharedFP64.lean"),"COMMON_SOURCE_BINDING")
        result["shared_fp_source_sha256"]=common
        for mod,compiler,d,proof_env,tag in [
            ("SharedFP64",OLD_LEAN,local,old_env,"local"),
            ("LocalFP64",OLD_LEAN,local,old_env,"local"),
            ("SharedFP64",lean,out,env,"rattle"),
            ("ExactRoundRoute",lean,out,env,"rattle"),
            ("FPLaneRoute",lean,out,env,"rattle")]:
            try:
                log=r.cmd("proof-"+tag+"-"+mod,[compiler,"-o",d/(mod+".olean"),d/(mod+".lean")],
                          d,seconds=210,env=proof_env)
                need((d/(mod+".olean")).is_file(),"MISSING_OLEAN "+mod)
                if mod in MODULES:
                    ns,names=MODULES[mod]
                    rec=route.reports(log,ns)
                    need(set(rec)==names and all(set(v)<=prev.AXIOMS for v in rec.values()),
                         "NEW_AXIOM_REPORTS "+mod)
                    result["new_proofs"].update({n:dict(status="PASS",axioms=v,
                        olean_sha256=sha(d/(mod+".olean"))) for n,v in rec.items()})
                    result["theorems_passed"]=len(result["new_proofs"])
                    print(f"{mod} THEOREMS={len(names)}/{len(names)}_PASS",flush=True)
            except Exception as e:
                result["first_blocked"]=dict(module=mod,model=tag,reason=str(e))
                f=out/("proof-"+tag+"-"+mod+".log")
                if f.is_file(): print(f.read_text(errors="replace")[-6000:],flush=True)
                break
        after=prev.tree_manifest(olean.parent)
        save(out/"rattle-imports-after.json",after)
        need(before==after,"RATTLE_IMPORTS_CHANGED")
        prev.check_sources(r,paths,"after")
        need(all(sha(out/name)==digest for name,digest in copied.items()),"PRIOR_COPY_CHANGED")
        need(all(sha(local/name)==digest for name,digest in local_copies.items()),"LOCAL_COPY_CHANGED")
        need(all(sha(source_path/route.ROOT_PATH/k)==v["sha256"] for k,v in upstream.items()),"UPSTREAM_CHANGED")
        need(sha(out/"SharedFP64.lean")==common==sha(local/"SharedFP64.lean"),"COMMON_SOURCE_CHANGED")
        need(sha(OLD_LEAN)==OLD_LEAN_SHA and sha(lean)==result["rattle_lean_sha256"] and
            sha(olean)==result["rattle_root_olean_sha256"] and sha(emu)==result["sail_emulator_sha256"],
            "TOOLCHAIN_CHANGED")
        need(capture(["git","rev-parse","HEAD"],SOURCE)==commit and
             not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_CHANGED")
        result["rattle_import_tree_unchanged"]=True
        if result["theorems_passed"]==result["theorems_expected"]:
            result.update(verdict="PASS_SCOPED_FP64_EXACT_ROUND_AND_CLASS_ROUTE",
                fp64_arithmetic_route="PASS_SCOPED_INITIAL_MXCSR",
                next_action="SUPEROPT-FORMAL-02.05.04_FP64_PACK_AND_RAW_VALUE_BRIDGE")
    except Exception as e:
        result["reason"]=str(e)
        print("ABSTAIN",e,flush=True)
    save(out/"result.json",result)
    seal(out)
    print(json.dumps(result,indent=2),flush=True)
    print("FINAL_MANIFEST_VERIFICATION=PASS\nEVIDENCE="+str(out),flush=True)
    return 0 if result["verdict"].startswith("PASS_") else 2

if __name__=="__main__":
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--commit",required=True)
    sys.exit(main(ap.parse_args().commit))
