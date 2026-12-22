#!/usr/bin/env python3
"""FORMAL-02.05.02: a conditional read-value bridge to the Rattle model."""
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

import route
from run import ROOT, STATE, PRIOR, OLD_LEAN, OLD_LEAN_SHA, Runner, need, sha, save, seal, capture
SOURCE = Path(__file__).resolve().parent
prev, stage = route.prev, route.stage
ROUTE = ROOT/"SUPEROPT-FORMAL-02-05-01.gamwj7to"
ROUTE_COMMIT = "b84e3bab900415b69f6cb5de907b228a648a076a"
PINS = {
    "AddressRoute":"92de8c1349165eb9e3daef5b691d0413c1c677414a2e0e333718466c331f610d",
    "OperandRoute":"4fb3237f59b0200f85b14460799942da398f7c00c0c335335c9523aaf641bb0d",
    "FloatRoute":"0116b65f33e0825d86c443322fc944a95beafc86ba374d9de42f3d8a8ce6cad1",
}
OLD_PRIOR_RESULT = "4725633cb7895881508fd45a8be068c7d015346ee480f92a5336c050f8060eb5"
OLD_PRIOR_MANIFEST = "740ec1441bb00574514688e91c46ce41583b0c10743b164d1026717980b2ec05"
OLD_MODULES = ["FP64Bridge","JointRelation","IRModel","IRPrograms","Composition","Contract","MemoryContract"]
OLD_SOURCE_PIN = "bccf3ee10691624f50c295d5940b8cf4b4536fd24e188f7cbb6b86f433bb5caf"
TABLE_BLOB = "9f4ee950f5de65c057c9e12524c3397b6c826d2d"
MODULES = {
    "LocalRead": ("Formal020502Local", {"quad_model_binding","local_valid_read"}),
    "RattleRead": ("Formal020502Rattle", {"digits_cons","digits_append","digits_bound",
        "append_toNat","word_digits","block8_length","bytes32_length","quad_toNat",
        "read_value","packQuad_lanes","read_quad_relation"}),
}

def manifest_copy(directory, paths, dest, prefix=""):
    manifest={}
    for line in (directory/"SHA256SUMS").read_text().splitlines():
        m=re.fullmatch(r"([0-9a-f]{64})  \./(.+)",line)
        if m:
            need(m[2] not in manifest, "DUPLICATE_MANIFEST")
            manifest[m[2]]=m[1]
    result={}
    for f in paths:
        name=prefix+f.name
        need(f.is_file() and not f.is_symlink() and name in manifest and
             sha(f)==manifest[name],"ARTIFACT "+name)
        need(not (dest/f.name).exists(),"COPY_COLLISION "+f.name)
        shutil.copyfile(f,dest/f.name)
        result[f.name]=manifest[name]
    return result

def bind_route(r, result, before):
    r.cmd("prior-route-integrity",["sha256sum","--strict","-c","SHA256SUMS"],ROUTE,seconds=300)
    p=prev.load(ROUTE/"result.json")
    need(p["research_commit"]==ROUTE_COMMIT and
        p["verdict"]=="PASS_SCOPED_ADDRESS_OPERAND_FP64_ROUTE" and
        p["theorems_expected"]==p["theorems_passed"]==10 and
        p["prior_axiom_reports"]==33 and p["rattle_import_tree_unchanged"] is True,
        "ROUTE_CONTRACT")
    for k in ["preparation_binding","decoder_binding","r9_binding","rattle_lean_sha256",
              "rattle_root_olean_sha256","sail_emulator_sha256","exact_elf_symbols","byte_delta_index"]:
        need(p[k]==result[k],"ROUTE_CHAIN "+k)
    need(before==prev.load(ROUTE/"rattle-imports-after.json"),"ROUTE_IMPORT_TREE")
    rows=p["new_proofs"]
    need(set(rows)==set().union(*route.MODULES.values()), "ROUTE_THEOREM_SET")
    copied={}
    for mod,names in route.MODULES.items():
        need(sha(SOURCE/(mod+".lean"))==sha(ROUTE/(mod+".lean")),"ROUTE_SOURCE "+mod)
        need(sha(ROUTE/(mod+".olean"))==PINS[mod],"ROUTE_OLEAN "+mod)
        need(all(rows[n]["status"]=="PASS" and set(rows[n]["axioms"])<=prev.AXIOMS and
                 rows[n]["olean_sha256"]==PINS[mod] for n in names),"ROUTE_AXIOMS "+mod)
        copied.update(manifest_copy(ROUTE,[ROUTE/(mod+".lean"),
                    *sorted(ROUTE.glob(mod+".olean*"))],r.out))
    result["route_binding"]=dict(result_sha256=sha(ROUTE/"result.json"),
        manifest_sha256=sha(ROUTE/"SHA256SUMS"),theorems=10,proof_pins=PINS)
    shutil.copyfile(ROUTE/"result.json",r.out/"route-result.json")
    shutil.copyfile(ROUTE/"SHA256SUMS",r.out/"route-manifest.txt")
    return rows,copied

def bind_local(r, result, dest):
    need(sha(PRIOR/"result.json")==OLD_PRIOR_RESULT and
         sha(PRIOR/"SHA256SUMS")==OLD_PRIOR_MANIFEST,"LOCAL_AUDIT_PIN")
    r.cmd("local-model-integrity",["sha256sum","--strict","-c","SHA256SUMS"],PRIOR,seconds=300)
    p=prev.load(PRIOR/"result.json")
    need(p["verdict"]=="PASS_FINAL_SCOPED_FORMAL_AUDIT" and
         p["modules_replayed"]==14 and p["rebuilt_olean_bit_identical"]==14 and
         p["old_olean_imports"]==0,"LOCAL_AUDIT_CONTRACT")
    records=prev.load(PRIOR/"replay-records.json")
    copied={}
    for mod in OLD_MODULES:
        d=PRIOR/"fresh"
        rec=records[mod]
        need(sha(d/(mod+".lean"))==rec["source_sha256"] and
             sha(d/(mod+".olean"))==rec["rebuilt_olean_sha256"] and
             rec["bit_identical_olean"] is True,"LOCAL_MODULE "+mod)
        need(all(set(v)<=prev.AXIOMS for v in rec["axioms"].values()),"LOCAL_AXIOMS "+mod)
        copied.update(manifest_copy(PRIOR,[d/(mod+".lean"),*sorted(d.glob(mod+".olean*"))],
                      dest,prefix="fresh/"))
    need(sha(dest/"MemoryContract.lean")==OLD_SOURCE_PIN,"MEMORY_MODEL_SOURCE")
    result["local_binding"]=dict(result_sha256=OLD_PRIOR_RESULT,
        manifest_sha256=OLD_PRIOR_MANIFEST,modules=len(OLD_MODULES),
        memory_source_sha256=OLD_SOURCE_PIN)
    return copied

def main(commit):
    need(re.fullmatch(r"[a-f0-9]{40}",commit) and capture(["git","rev-parse","HEAD"],SOURCE)==commit,
         "RESEARCH_COMMIT")
    need(capture(["git","branch","--show-current"],SOURCE)=="research/formal-02","RESEARCH_BRANCH")
    need(not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_DIRTY")
    need(subprocess.run(["git","merge-base","--is-ancestor",ROUTE_COMMIT,commit],
                       cwd=SOURCE).returncode==0,"ROUTE_ANCESTRY")
    lock=(STATE/"02.05.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-05-02.",dir=ROOT))
    work=Path(tempfile.mkdtemp(prefix="memory-check-",dir=STATE))
    print("EVIDENCE="+str(out),flush=True)
    r=Runner(out,work,1)
    local=out/"local-model"
    local.mkdir()
    shutil.copyfile(__file__,out/"memory.py")
    for mod in ["SharedRead","RattleRead"]:
        shutil.copyfile(SOURCE/(mod+".lean"),out/(mod+".lean"))
    for mod in ["SharedRead","LocalRead"]:
        shutil.copyfile(SOURCE/(mod+".lean"),local/(mod+".lean"))
    result=dict(experiment="SUPEROPT-FORMAL-02.05.02",research_commit=commit,
        verdict="ABSTAIN_MEMORY_READ_RELATION_INCOMPLETE",production="HOLD",
        architecture_changed=False,system_toolchain_changed=False,
        model_rebuild=False,new_native_kernel_execution=False,
        formal_machine_code_refinement="NOT_PROVEN",external_model_refinement="NOT_PROVEN",
        full_memory_semantics="NOT_PROVEN",full_vaddpd_semantics="NOT_PROVEN",
        full_fp64_semantics="NOT_PROVEN",resolved_byte_relation="NOT_PROVEN",
        theorems_expected=sum(len(v[1]) for v in MODULES.values()),theorems_passed=0,
        new_proofs={},next_action="SUPEROPT-FORMAL-02.05.02_DIAGNOSTIC")
    try:
        lean,olean,emu,paths,bodies=prev.verify_preflight(r,result)
        before=stage.bind_previous(r,result,bodies,olean)
        old,copied=route.bind_r9(r,result,before)
        route_rows,route_copies=bind_route(r,result,before)
        copied.update(route_copies)
        local_copies=bind_local(r,result,local)
        source_path=next(path for name,path,_ in paths if name=="rattle")
        upstream=route.bind_sources(r,result,source_path)
        rel="Base/Table.lean"
        table=source_path/route.ROOT_PATH/rel
        need(capture(["git","hash-object",str(table)],source_path)==TABLE_BLOB==
             capture(["git","rev-parse","HEAD:"+route.ROOT_PATH+rel],source_path),"TABLE_SOURCE")
        target=out/"source-binding"/rel
        shutil.copyfile(table,target)
        upstream[rel]=dict(git_blob=TABLE_BLOB,sha256=sha(target))
        save(out/"upstream-source-binding.json",upstream)
        result["upstream_sources_bound"]=len(upstream)
        env=r.env|{"LEAN_PATH":str(out)+":"+str(olean.parent),"PATH":str(lean.parent)+":"+r.env["PATH"]}
        old_env=r.env|{"LEAN_PATH":str(local),"PATH":str(OLD_LEAN.parent)+":"+r.env["PATH"]}
        audit=out/"ReuseMemoryAudit.lean"
        audit.write_text("import FloatRoute\n"+
            "\n".join("#print axioms Formal0204."+n for n in sorted(old))+"\n"+
            "\n".join("#print axioms Formal020501."+n for n in sorted(route_rows))+"\n")
        log=r.cmd("reused-axiom-audit",[lean,audit],out,seconds=120,env=env)
        for ns,rows in [("Formal0204",old),("Formal020501",route_rows)]:
            actual=route.reports(log,ns)
            need(set(actual)==set(rows) and all(set(actual[k])==set(v["axioms"])
                 for k,v in rows.items()),"LIVE_AXIOMS "+ns)
        result["prior_axiom_reports"]=43
        print("PRIOR_AXIOM_REPORTS=43/43_PASS",flush=True)
        need(sha(OLD_LEAN)==OLD_LEAN_SHA,"LOCAL_LEAN_PIN")
        common=sha(out/"SharedRead.lean")
        need(common==sha(local/"SharedRead.lean"),"COMMON_SOURCE_BINDING")
        result["shared_read_source_sha256"]=common
        for mod,compiler,d,proof_env,tag in [
            ("SharedRead",OLD_LEAN,local,old_env,"local"),
            ("LocalRead",OLD_LEAN,local,old_env,"local"),
            ("SharedRead",lean,out,env,"rattle"),
            ("RattleRead",lean,out,env,"rattle")]:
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
        need(sha(out/"SharedRead.lean")==common==sha(local/"SharedRead.lean"),"COMMON_SOURCE_CHANGED")
        need(sha(OLD_LEAN)==OLD_LEAN_SHA and sha(lean)==result["rattle_lean_sha256"] and
            sha(olean)==result["rattle_root_olean_sha256"] and sha(emu)==result["sail_emulator_sha256"],
            "TOOLCHAIN_CHANGED")
        need(capture(["git","rev-parse","HEAD"],SOURCE)==commit and
             not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_CHANGED")
        result["rattle_import_tree_unchanged"]=True
        if result["theorems_passed"]==result["theorems_expected"]:
            result.update(verdict="PASS_SCOPED_RESOLVED_BYTE_READ_RELATION",
                resolved_byte_relation="PASS_CONDITIONAL_VALUE_BRIDGE",
                next_action="SUPEROPT-FORMAL-02.05.03_FP64_LANE_RELATION")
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
