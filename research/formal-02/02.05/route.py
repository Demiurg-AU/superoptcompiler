#!/usr/bin/env python3
"""FORMAL-02.05.01: small proof obligations against the pinned Rattle model."""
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

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0,str(SOURCE.parent))
sys.path.insert(0,str(SOURCE.parent/"02.04"))
import repair_r9 as r9
from run import ROOT, STATE, OLD_LEAN, OLD_LEAN_SHA, Runner, need, sha, save, seal, capture

stage = r9.stage
prev = stage.prev
R9 = ROOT/"SUPEROPT-FORMAL-02-04-R9.c0tv31mv"
R9_COMMIT = "3f0e9d66d700e19fbe305fde5d056cf27a46e337"
R9_RESULT = "92f6cb8021f9bb4a29c5c02c7a70eb1858191e1a9f68a970b03b4b0bcae51823"
R9_OLEAN = "9ecdb103acf5e520d60ed1f294287e301e5cb8f8dede065e698412bbb542e205"
ROOT_PATH = "x86-model/x86/lean/X86/"
BLOBS = {
    "Insn/ReadWrite.lean": "0afbd8ba5532c744d7367db378b4bfec8f6f9a42",
    "Syntax/VecShape.lean": "7efb8c17e1b3c899cee59c3cf000abbea9bae0fd",
    "Insn/Simd/VecMemory.lean": "8ed0e7c0bf83ace06cd8ea9289d0ae1b284875a7",
    "Insn/Simd/VecOperand.lean": "e2604ac205b9e3f104a4bac1cb0a9c8453b174ca",
    "Insn/Simd/FloatEnv.lean": "24b29d1485a656bda5183d398ac251bf0bb5dc12",
    "Insn/Simd/SimdFloat.lean": "f7327cd6976c81daf3ec4aa96b3990a50b26ff2d",
    "Arith/FloatArith.lean": "516fdb5fd84d62634a431a5e5c22c0f84b4ccdc7",
    "Arith/Ieee.lean": "6f648cd129cb6334dd7fe5f51cc09ef4948c94f9",
    "Sem/Access.lean": "12ee83a37d5bd49e8f07e2a42c58371c4f5154f5",
    "Base/Address.lean": "ea64671e5936ca4416d21d69febbb1d0301db3f3",
    "Base/Bits.lean": "6dafff1064c05da14ad01c01801b5d32b3b19ec0",
}
MODULES = {
    "AddressRoute": {"effective_address_route","offset_word_normalized"},
    "OperandRoute": {"add_operand_binding","add_shape_binding","add_rounding_binding",
                     "add_load_route","add_exec_route"},
    "FloatRoute": {"double_control_binding","double_add_lane_route","positive_finite_exact_sum"},
}

def reports(log, namespace):
    result = {}
    pattern = r"'" + re.escape(namespace) + r"\.(\w+)' (does not depend on any axioms|depends on axioms: \[(.*?)\])"
    for m in re.finditer(pattern,log):
        need(m[1] not in result, "DUPLICATE_AXIOM_REPORT")
        result[m[1]] = [] if m[3] is None else [x.strip() for x in m[3].split(",") if x.strip()]
    return result

def bind_r9(r, result, before):
    r.cmd("r9-integrity",["sha256sum","--strict","-c","SHA256SUMS"],R9,seconds=300)
    need(sha(R9/"result.json")==R9_RESULT,"R9_RESULT_PIN")
    p=prev.load(R9/"result.json")
    rr=p["rattle"]
    need(p["research_commit"]==R9_COMMIT and
         p["verdict"]=="PASS_SCOPED_INDEPENDENT_XOR_STATE_SEMANTICS" and
         rr["status"]=="PASS" and rr["theorems_expected"]==rr["theorems_passed"]==22 and
         rr["helpers_expected"]==rr["helpers_passed"]==11 and rr["first_blocked"] is None and
         rr["original_theorem_statements_unchanged"] is True and
         rr["proof_olean_sha256"]==R9_OLEAN,"R9_CONTRACT")
    need(p["sail"]["status"]=="PASS" and p["sail"]["reused"] is True and
         set(p["sail"]["cases"])=={"fixed","defective","xor_isolated"} and
         all(v["status"]=="PASS" for v in p["sail"]["cases"].values()),"R9_SAIL")
    for key in ["preparation_binding","decoder_binding","rattle_lean_sha256","rattle_root_olean_sha256",
                "sail_emulator_sha256","exact_elf_symbols","byte_delta_index"]:
        need(p[key]==result[key],"R9_CHAIN "+key)
    need(p["rattle_import_tree_unchanged"] is True and p["rattle_import_tree_files"]==2490 and
         before==prev.load(R9/"rattle-imports-after.json")==prev.load(R9/"rattle-imports-before.json"),
         "R9_IMPORT_CHAIN")
    original=r9.SOURCE/"StateExact.lean"
    need(sha(original)==r9.d.SOURCE_SHA==sha(R9/"StateExact.original.lean"),"R9_ORIGINAL")
    plans=r9.r2.original_plan(original.read_text())
    need(set(rr["rows"])=={n for _,n,_ in plans},"R9_THEOREM_SET")
    helpers={
        "XorReadBoundary":["xor_read_boundary"],
        "XorExpandBoundary":["xor_exec_expanded"],
        "LaneReadBoundary":["lane_read_boundary"],
        "LaneExpandBoundary":["zero_lanes_expanded"],
        "VecWriteBoundary":["vec_write_expanded","vec_zero_boundary","vec_set_zero_run"],
        **dict(r9.NEW_HELPERS),
    }
    need(set(rr["helpers"])=={n for ns in helpers.values() for n in ns},"R9_HELPER_SET")
    rows=rr["rows"]|rr["helpers"]
    need(len(rows)==33 and all(v["status"]=="PASS" and set(v["axioms"])<=prev.AXIOMS
         for v in rows.values()),"R9_AXIOMS")
    manifest={}
    for line in (R9/"SHA256SUMS").read_text().splitlines():
        # Only direct module files are needed; ignore non-module entries.
        m=re.fullmatch(r"([0-9a-f]{64})  \./([A-Za-z0-9_]+\.lean|[A-Za-z0-9_]+\.olean[^/]*)",line)
        if m:
            need(m[2] not in manifest,"DUPLICATE_MANIFEST_ENTRY")
            manifest[m[2]]=m[1]
    copied={}
    def copy_module(mod,pin):
        need(sha(R9/(mod+".olean"))==pin,"R9_OLEAN "+mod)
        files=[R9/(mod+".lean"),*sorted(R9.glob(mod+".olean*"))]
        for f in files:
            need(f.is_file() and not f.is_symlink() and f.name in manifest and sha(f)==manifest[f.name],
                 "R9_ARTIFACT "+f.name)
            need(not (r.out/f.name).exists(),"R9_COPY_COLLISION")
            shutil.copyfile(f,r.out/f.name)
            copied[f.name]=manifest[f.name]
    for i,(module,name,src) in enumerate(plans,1):
        wanted=r9.r2.repair_chunk(src) if i==8 else r9.repair_chunk(i,src)
        need((R9/(module+".lean")).read_text()==wanted,"R9_EXACT_SOURCE "+module)
        pin=rows[name]["olean_sha256"]
        if i<=len(r9.PINS): need(pin==r9.PINS[i-1],"R9_PRIOR_PROOF_PIN")
        copy_module(module,pin)
    for module,names in helpers.items():
        src=r9.SOURCE/("VecWriteBoundaryR5.lean" if module=="VecWriteBoundary" else module+".lean")
        need(sha(src)==sha(R9/(module+".lean")),"R9_EXACT_HELPER_SOURCE "+module)
        pins={rows[n]["olean_sha256"] for n in names}
        need(len(pins)==1,"R9_HELPER_OLEAN "+module)
        copy_module(module,pins.pop())
    aggregate=(R9/"StateExact.lean").read_text()
    lines=aggregate.splitlines()
    need(lines[0]=="import StateChunk22" and len(lines)==34 and
         set(lines[1:])=={"#print axioms Formal0204."+n for n in rows},"R9_AGGREGATE_SOURCE")
    copy_module("StateExact",R9_OLEAN)
    save(r.out/"r9-import-bindings.json",copied)
    shutil.copyfile(R9/"result.json",r.out/"r9-result.json")
    shutil.copyfile(R9/"SHA256SUMS",r.out/"r9-manifest.txt")
    result["r9_binding"]=dict(result_sha256=R9_RESULT,manifest_sha256=sha(R9/"SHA256SUMS"),
                              proof_olean_sha256=R9_OLEAN,original_theorems=22,helpers=11)
    result["sail_historical"]="PASS_3_REUSED_NOT_REPLAYED"
    print("R9_EXACT_ORIGINAL_AND_HELPERS=22/22+11/11; IMPORTS_BOUND",flush=True)
    return rows,copied

def bind_sources(r,result,path):
    scope=r.out/"source-binding"
    scope.mkdir()
    bindings={}
    for rel,pin in BLOBS.items():
        f=path/ROOT_PATH/rel
        blob=capture(["git","hash-object",str(f)],path)
        need(blob==pin==capture(["git","rev-parse","HEAD:"+ROOT_PATH+rel],path),"UPSTREAM_BLOB "+rel)
        target=scope/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,target)
        bindings[rel]=dict(git_blob=pin,sha256=sha(target))
    save(r.out/"upstream-source-binding.json",bindings)
    result["upstream_sources_bound"]=len(bindings)
    print(f"UPSTREAM_MODEL_SOURCE_BINDING={len(bindings)}/{len(BLOBS)}_PASS",flush=True)
    return bindings

def main(commit):
    need(re.fullmatch(r"[a-f0-9]{40}",commit) and capture(["git","rev-parse","HEAD"],SOURCE)==commit,
         "RESEARCH_COMMIT")
    need(capture(["git","branch","--show-current"],SOURCE)=="research/formal-02","RESEARCH_BRANCH")
    need(not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_DIRTY")
    need(subprocess.run(["git","merge-base","--is-ancestor",R9_COMMIT,commit],cwd=SOURCE).returncode==0,
         "R9_ANCESTRY")
    lock=(STATE/"02.05.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-05-01.",dir=ROOT))
    work=Path(tempfile.mkdtemp(prefix="route-check-",dir=STATE))
    print("EVIDENCE="+str(out),flush=True)
    r=Runner(out,work,1)
    shutil.copyfile(__file__,out/"route.py")
    for module in MODULES:
        shutil.copyfile(SOURCE/(module+".lean"),out/(module+".lean"))
    result=dict(experiment="SUPEROPT-FORMAL-02.05.01",research_commit=commit,
                verdict="ABSTAIN_ROUTE_PROOF_INCOMPLETE",production="HOLD",
                architecture_changed=False,system_toolchain_changed=False,
                model_rebuild=False,new_native_kernel_execution=False,
                formal_machine_code_refinement="NOT_PROVEN",external_model_refinement="NOT_PROVEN",
                full_vaddpd_semantics="NOT_PROVEN",full_memory_semantics="NOT_PROVEN",
                full_fp64_semantics="NOT_PROVEN",theorems_expected=sum(map(len,MODULES.values())),
                theorems_passed=0,new_proofs={},next_action="SUPEROPT-FORMAL-02.05.01_DIAGNOSTIC")
    try:
        lean,olean,emu,paths,bodies=prev.verify_preflight(r,result)
        before=stage.bind_previous(r,result,bodies,olean)
        old,copied=bind_r9(r,result,before)
        source_path=next(path for name,path,_ in paths if name=="rattle")
        upstream=bind_sources(r,result,source_path)
        env=r.env|{"LEAN_PATH":str(out)+":"+str(olean.parent),"PATH":str(lean.parent)+":"+r.env["PATH"]}
        audit=out/"ReuseRouteAudit.lean"
        audit.write_text("import StateExact\n"+"\n".join("#print axioms Formal0204."+n for n in sorted(old))+"\n")
        log=r.cmd("reused-axiom-audit",[lean,audit],out,seconds=120,env=env)
        need(reports(log,"Formal0204")=={k:v["axioms"] for k,v in old.items()},"R9_LIVE_AXIOM_REPORTS")
        print("PRIOR_AXIOM_REPORTS=33/33_PASS",flush=True)
        for mod,names in MODULES.items():
            try:
                log=r.cmd("proof-"+mod,[lean,"-o",out/(mod+".olean"),out/(mod+".lean")],
                          out,seconds=180,env=env)
                rec=reports(log,"Formal020501")
                need(set(rec)==names and all(set(v)<=prev.AXIOMS for v in rec.values()),
                     "NEW_AXIOM_REPORTS "+mod)
                need((out/(mod+".olean")).is_file(),"MISSING_OLEAN "+mod)
                result["new_proofs"].update({n:dict(status="PASS",axioms=v,
                    olean_sha256=sha(out/(mod+".olean"))) for n,v in rec.items()})
                result["theorems_passed"]=len(result["new_proofs"])
                print(f"{mod} THEOREMS={len(names)}/{len(names)}_PASS",flush=True)
            except Exception as e:
                result["first_blocked"]=dict(module=mod,reason=str(e))
                f=out/("proof-"+mod+".log")
                if f.is_file(): print(f.read_text(errors="replace")[-5000:],flush=True)
                break
        after=prev.tree_manifest(olean.parent)
        save(out/"rattle-imports-after.json",after)
        need(before==after,"RATTLE_IMPORTS_CHANGED")
        prev.check_sources(r,paths,"after")
        need(all(sha(out/name)==digest for name,digest in copied.items()),"R9_COPY_CHANGED")
        need(all(sha(source_path/ROOT_PATH/rel)==rec["sha256"] for rel,rec in upstream.items()),"UPSTREAM_CHANGED")
        need(sha(OLD_LEAN)==OLD_LEAN_SHA and sha(lean)==result["rattle_lean_sha256"] and
             sha(olean)==result["rattle_root_olean_sha256"] and sha(emu)==result["sail_emulator_sha256"],
             "TOOLCHAIN_CHANGED")
        need(capture(["git","rev-parse","HEAD"],SOURCE)==commit and
             not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_CHANGED")
        result.update(rattle_import_tree_unchanged=True,prior_axiom_reports=33)
        if result["theorems_passed"]==result["theorems_expected"]:
            result.update(verdict="PASS_SCOPED_ADDRESS_OPERAND_FP64_ROUTE",
                          next_action="SUPEROPT-FORMAL-02.05.02_MEMORY_READ_RELATION")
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
