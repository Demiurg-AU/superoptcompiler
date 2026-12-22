#!/usr/bin/env python3
"""FORMAL-02.05.04: FP64 pack, quiet-NaN and raw value bridge."""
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

import fp_lane as fp
import memory as memory_stage
import route
from run import ROOT, STATE, OLD_LEAN, OLD_LEAN_SHA, Runner, need, sha, save, seal, capture

SOURCE = Path(__file__).resolve().parent
prev, stage = route.prev, route.stage
FP = ROOT / "SUPEROPT-FORMAL-02-05-03.vp3h0sc4"
FP_COMMIT = "936a99496b64c8f21e6935822bdbeb54cf14028d"
FP_RESULT = "9d0c84160b1b92f973f2ac1894ccd51ca6ef5264a4ba2911188278db1827834e"
SHARED = "de61e985626f32ddaded5196d2f5ee38c207cf60504b46ca00ba6cd39abc00a9"
PINS = {
    "LocalFP64": "09deacc7ceb336099f67d879035b92b770a62037bf98f71df40f0dd4e7adc59c",
    "ExactRoundRoute": "52826d7084adf73c9076a0956e38e8543b97559b5e3b44f06142f390c76819cf",
    "FPLaneRoute": "6e7d027c7a85dab750042a8e971fc99c8633e3423eb65dac9721e03703cfdaac",
}
MODULES = {
    "RawWordRoute": {"set_bit_projection","pack_append","pack_nat","sign_binding",
        "exponent_bound","fraction_bound","pack_reconstruct","quiet_append","quiet_raw"},
    "RawLaneBridge": {"raw_non_nan","raw_nan","lane_raw_zero","lane_raw_subnormal",
        "lane_raw_normal","lane_raw_infinity","lane_raw_nan","lane_raw_equivalence",
        "four_lane_raw_equivalence"},
}

def bind_fp(r, result, before, copied, local, local_copied):
    r.cmd("prior-fp-integrity", ["sha256sum","--strict","-c","SHA256SUMS"], FP, seconds=300)
    need(sha(FP/"result.json")==FP_RESULT, "FP_RESULT_PIN")
    p=prev.load(FP/"result.json")
    need(p["research_commit"]==FP_COMMIT and
         p["verdict"]=="PASS_SCOPED_FP64_EXACT_ROUND_AND_CLASS_ROUTE" and
         p["theorems_expected"]==p["theorems_passed"]==22 and
         p["prior_axiom_reports"]==56 and p["shared_fp_source_sha256"]==SHARED and
         p["fp64_arithmetic_route"]=="PASS_SCOPED_INITIAL_MXCSR" and
         p["rattle_import_tree_unchanged"] is True, "FP_CONTRACT")
    for k in ["preparation_binding","decoder_binding","r9_binding","route_binding",
              "local_binding","memory_binding","rattle_lean_sha256","rattle_root_olean_sha256",
              "sail_emulator_sha256","exact_elf_symbols","byte_delta_index"]:
        need(p[k]==result[k], "FP_CHAIN "+k)
    need(before==prev.load(FP/"rattle-imports-after.json"), "FP_IMPORT_TREE")
    rows=p["new_proofs"]
    need(set(rows)==set().union(*(v[1] for v in fp.MODULES.values())), "FP_THEOREM_SET")
    for mod,folder,dest,prefix,bindings in [
        ("LocalFP64",FP/"local-model",local,"local-model/",local_copied),
        ("ExactRoundRoute",FP,r.out,"",copied),
        ("FPLaneRoute",FP,r.out,"",copied)]:
        names=fp.MODULES[mod][1]
        need(sha(SOURCE/(mod+".lean"))==sha(folder/(mod+".lean")), "FP_SOURCE "+mod)
        need(sha(folder/(mod+".olean"))==PINS[mod], "FP_OLEAN "+mod)
        need(all(rows[n]["status"]=="PASS" and set(rows[n]["axioms"])<=prev.AXIOMS and
                 rows[n]["olean_sha256"]==PINS[mod] for n in names), "FP_AXIOMS "+mod)
        bindings.update(memory_stage.manifest_copy(FP,[folder/(mod+".lean"),
            *sorted(folder.glob(mod+".olean*"))],dest,prefix=prefix))
    for folder,dest,prefix,bindings in [
        (FP,r.out,"",copied),(FP/"local-model",local,"local-model/",local_copied)]:
        need(sha(folder/"SharedFP64.lean")==SHARED==sha(SOURCE/"SharedFP64.lean"),"FP_SHARED_SOURCE")
        bindings.update(memory_stage.manifest_copy(FP,[folder/"SharedFP64.lean",
            *sorted(folder.glob("SharedFP64.olean*"))],dest,prefix=prefix))
    result["fp_binding"]=dict(result_sha256=FP_RESULT, manifest_sha256=sha(FP/"SHA256SUMS"),
        theorems=22, proof_pins=PINS, shared_source_sha256=SHARED)
    shutil.copyfile(FP/"result.json",r.out/"fp-result.json")
    shutil.copyfile(FP/"SHA256SUMS",r.out/"fp-manifest.txt")
    return ({n:rows[n] for n in fp.MODULES["LocalFP64"][1]},
            {n:rows[n] for m in ["ExactRoundRoute","FPLaneRoute"] for n in fp.MODULES[m][1]})

def audit(r, name, compiler, d, env, imports, groups):
    src=d/(name+".lean")
    src.write_text("\n".join("import "+m for m in imports)+"\n"+
        "\n".join("#print axioms "+ns+"."+n for ns,rows in groups for n in sorted(rows))+"\n")
    log=r.cmd(name,[compiler,src],d,seconds=180,env=env)
    for ns,rows in groups:
        actual=route.reports(log,ns)
        need(set(actual)==set(rows) and all(set(actual[k])==set(v["axioms"]) for k,v in rows.items()),
             "LIVE_AXIOMS "+ns)

def main(commit):
    need(re.fullmatch(r"[a-f0-9]{40}",commit) and capture(["git","rev-parse","HEAD"],SOURCE)==commit,
         "RESEARCH_COMMIT")
    need(capture(["git","branch","--show-current"],SOURCE)=="research/formal-02","RESEARCH_BRANCH")
    need(not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_DIRTY")
    need(subprocess.run(["git","merge-base","--is-ancestor",FP_COMMIT,commit],
                       cwd=SOURCE).returncode==0,"FP_ANCESTRY")
    lock=(STATE/"02.05.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-05-04.",dir=ROOT))
    work=Path(tempfile.mkdtemp(prefix="raw-bridge-check-",dir=STATE))
    print("EVIDENCE="+str(out),flush=True)
    r=Runner(out,work,1)
    local=out/"local-model"
    local.mkdir()
    shutil.copyfile(__file__,out/"raw_bridge.py")
    for mod in MODULES:
        shutil.copyfile(SOURCE/(mod+".lean"),out/(mod+".lean"))
    result=dict(experiment="SUPEROPT-FORMAL-02.05.04",research_commit=commit,
        verdict="ABSTAIN_FP64_RAW_VALUE_BRIDGE_INCOMPLETE",production="HOLD",
        architecture_changed=False,system_toolchain_changed=False,
        model_rebuild=False,new_native_kernel_execution=False,
        formal_machine_code_refinement="NOT_PROVEN",external_model_refinement="NOT_PROVEN",
        full_memory_semantics="NOT_PROVEN",full_vaddpd_semantics="NOT_PROVEN",
        full_fp64_semantics="NOT_PROVEN",fp64_lane_raw_equivalence="NOT_PROVEN",
        joint_raw_value_relation="NOT_PROVEN",theorems_expected=sum(map(len,MODULES.values())),
        theorems_passed=0,new_proofs={},next_action="SUPEROPT-FORMAL-02.05.04_DIAGNOSTIC")
    try:
        lean,olean,emu,paths,bodies=prev.verify_preflight(r,result)
        before=stage.bind_previous(r,result,bodies,olean)
        old,copied=route.bind_r9(r,result,before)
        route_rows,route_copies=memory_stage.bind_route(r,result,before)
        copied.update(route_copies)
        local_copied=memory_stage.bind_local(r,result,local)
        memory_rows,mem_copies,local_mem=fp.bind_memory(r,result,before,local)
        copied.update(mem_copies)
        local_copied.update(local_mem)
        fp_local,fp_rattle=bind_fp(r,result,before,copied,local,local_copied)
        source_path=next(path for name,path,_ in paths if name=="rattle")
        upstream=route.bind_sources(r,result,source_path)
        for rel,pin in [("Base/Table.lean",fp.TABLE_BLOB),("State/Mxcsr.lean",fp.MXCSR_BLOB)]:
            src=source_path/route.ROOT_PATH/rel
            need(capture(["git","hash-object",str(src)],source_path)==pin==
                 capture(["git","rev-parse","HEAD:"+route.ROOT_PATH+rel],source_path),"UPSTREAM "+rel)
            target=out/"source-binding"/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,target)
            upstream[rel]=dict(git_blob=pin,sha256=sha(target))
        save(out/"upstream-source-binding.json",upstream)
        result["upstream_sources_bound"]=len(upstream)
        env=r.env|{"LEAN_PATH":str(out)+":"+str(olean.parent),"PATH":str(lean.parent)+":"+r.env["PATH"]}
        old_env=r.env|{"LEAN_PATH":str(local),"PATH":str(OLD_LEAN.parent)+":"+r.env["PATH"]}
        audit(r,"ReuseRawRattle",lean,out,env,["FPLaneRoute"],[
            ("Formal0204",old),("Formal020501",route_rows),("Formal020502Rattle",memory_rows[1]),
            ("Formal020503Rattle",fp_rattle)])
        audit(r,"ReuseRawLocal",OLD_LEAN,local,old_env,["LocalFP64"],[
            ("Formal020502Local",memory_rows[0]),("Formal020503Local",fp_local)])
        result["prior_axiom_reports"]=sum(map(len,[old,route_rows,*memory_rows,fp_rattle,fp_local]))
        need(result["prior_axiom_reports"]==78,"PRIOR_AXIOM_COUNT")
        print("PRIOR_AXIOM_REPORTS=78/78_PASS",flush=True)
        for mod,names in MODULES.items():
            try:
                log=r.cmd("proof-"+mod,[lean,"-o",out/(mod+".olean"),out/(mod+".lean")],
                          out,seconds=240,env=env)
                rec=route.reports(log,"Formal020504")
                need((out/(mod+".olean")).is_file() and set(rec)==names and
                    all(set(v)<=prev.AXIOMS for v in rec.values()),"NEW_AXIOM_REPORTS "+mod)
                result["new_proofs"].update({n:dict(status="PASS",axioms=v,
                    olean_sha256=sha(out/(mod+".olean"))) for n,v in rec.items()})
                result["theorems_passed"]=len(result["new_proofs"])
                print(f"{mod} THEOREMS={len(names)}/{len(names)}_PASS",flush=True)
            except Exception as e:
                result["first_blocked"]=dict(module=mod,reason=str(e))
                f=out/("proof-"+mod+".log")
                if f.is_file(): print(f.read_text(errors="replace")[-8000:],flush=True)
                break
        after=prev.tree_manifest(olean.parent)
        save(out/"rattle-imports-after.json",after)
        need(before==after,"RATTLE_IMPORTS_CHANGED")
        prev.check_sources(r,paths,"after")
        need(all(sha(out/name)==digest for name,digest in copied.items()),"PRIOR_COPY_CHANGED")
        need(all(sha(local/name)==digest for name,digest in local_copied.items()),"LOCAL_COPY_CHANGED")
        need(all(sha(source_path/route.ROOT_PATH/k)==v["sha256"] for k,v in upstream.items()),"UPSTREAM_CHANGED")
        need(sha(OLD_LEAN)==OLD_LEAN_SHA and sha(lean)==result["rattle_lean_sha256"] and
            sha(olean)==result["rattle_root_olean_sha256"] and sha(emu)==result["sail_emulator_sha256"],
            "TOOLCHAIN_CHANGED")
        need(all(sha(out/(m+".lean"))==sha(SOURCE/(m+".lean")) for m in MODULES),"NEW_SOURCE_CHANGED")
        need(capture(["git","rev-parse","HEAD"],SOURCE)==commit and
            not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_CHANGED")
        result["rattle_import_tree_unchanged"]=True
        if result["theorems_passed"]==result["theorems_expected"]:
            result.update(verdict="PASS_SCOPED_FP64_PACK_AND_RAW_VALUE_BRIDGE",
                fp64_lane_raw_equivalence="PASS_ALL_BINARY64_WORDS_INITIAL_MXCSR",
                joint_raw_value_relation="PASS_FOUR_INDEPENDENT_LANE_VALUES",
                next_action="SUPEROPT-FORMAL-02.05.05_VECTOR_TRANSITION_COMPOSITION")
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
