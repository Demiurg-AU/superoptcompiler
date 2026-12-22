#!/usr/bin/env python3
"""FORMAL-02.04: exact VXORPD transition proofs and independent state probes."""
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

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent / "02.03"))
import decode as prev
from run import ROOT, STATE, OLD_LEAN, OLD_LEAN_SHA, Runner, need, sha, save, seal, capture

LAST = ROOT / "SUPEROPT-FORMAL-02-03.xfwmojiw"
LAST_COMMIT = "85b8fe03e7eacb11f219980af63ee2de892423aa"
LAST_OLEAN = "74f43b69402dd13b95cc079d106ffee0604e0793872b112bec108b723cde1cb9"
THEOREMS = set("""splice_zero_bit clear_two_lanes clear_low256 preserve_high256
clear_all512 xor_lanes_zero xor_raw_zero xor_exec_to_lanes zero_lanes_to_write
zero_write_to_post xor_exec exact_xor_exec xor_low256 xor_disabled_high
xor_enabled_high xor_other_vector xor_frame ready_guard dispatch_if_enter
ready_dispatch disabled_dispatch ts_dispatch""".split())
SENTINEL = (0x0102030405060708, 0x1122334455667788, 0xfedcba9876543210, 0xa5a5a5a5a5a5a5a5)
SEED = (0xffffffffffffffff, 0x123456789abcdef0, 0xdeadbeefcafebabe, 0x8000000000000000)

def bind_previous(r, result, bodies, olean):
    r.cmd("decoder-evidence-integrity", ["sha256sum","--strict","-c","SHA256SUMS"], LAST, seconds=300)
    p = prev.load(LAST/"result.json")
    need(p["research_commit"] == LAST_COMMIT and
         p["verdict"] == "PASS_SCOPED_INDEPENDENT_EXACT_BYTE_DECODING", "DECODER_CONTRACT")
    need(p["rattle"]["status"] == "PASS" and p["rattle"]["theorems"] == 9 and
         set(p["rattle"]["axioms"]) == prev.THEOREMS and
         all(set(v) <= prev.AXIOMS for v in p["rattle"]["axioms"].values()), "DECODER_PROOF")
    need(p["sail"]["status"] == "PASS" and set(p["sail"]["cases"]) == {"fixed","defective","noavx","ud2"}
         and all(v["status"]=="PASS" for v in p["sail"]["cases"].values()), "DECODER_CONTROLS")
    need(p["preparation_binding"] == result["preparation_binding"], "PREP_CHAIN")
    need(all(p[key] == result[key] for key in ["rattle_lean_sha256","rattle_root_olean_sha256","sail_emulator_sha256"]),
         "MODEL_CHAIN")
    before = prev.tree_manifest(olean.parent)
    need(p["rattle_import_tree_unchanged"] is True and p["rattle_import_tree_files"] == len(before) == 2490
         and before == prev.load(LAST/"rattle-imports-before.json") ==
         prev.load(LAST/"rattle-imports-after.json"), "TRANSITIVE_IMPORT_CHAIN")
    need(sha(LAST/"DecodeExact.olean") == p["rattle"]["proof_olean_sha256"] == LAST_OLEAN, "DECODER_OLEAN")
    need(prev.render_lean(bodies,(prev.SOURCE/"DecodeExact.lean").read_text()) ==
         (LAST/"DecodeExact.lean").read_text(), "EXACT_DECODER_SOURCE")
    for f in ["DecodeExact.lean","DecodeExact.olean"]:
        shutil.copyfile(LAST/f,r.out/f)
    shutil.copyfile(LAST/"result.json",r.out/"decoder-result.json")
    save(r.out/"rattle-imports-before.json",before)
    result["decoder_binding"] = dict(result_sha256=sha(LAST/"result.json"),manifest_sha256=sha(LAST/"SHA256SUMS"),
                                     proof_olean_sha256=LAST_OLEAN)
    print("PRIOR_DECODER_AND_TRANSITIVE_IMPORTS=PASS",flush=True)
    return before

def proof(r,lean,olean,result):
    path = r.out/"StateExact.lean"
    env = r.env | {"LEAN_PATH":str(r.out)+":"+str(olean.parent),"PATH":str(lean.parent)+":"+r.env["PATH"]}
    r.cmd("rattle-lean-version",[lean,"--version"],env=env)
    log = r.cmd("rattle-transition",[lean,"-o",r.out/"StateExact.olean",path],r.out,seconds=900,env=env)
    rows = {}
    for m in re.finditer(r"'Formal0204\.(\w+)' (does not depend on any axioms|depends on axioms: \[(.*?)\])",log):
        need(m[1] not in rows,"DUPLICATE_AXIOM_REPORT")
        rows[m[1]] = [] if m[3] is None else [x.strip() for x in m[3].split(",") if x.strip()]
    need(set(rows)==THEOREMS and all(set(x)<=prev.AXIOMS for x in rows.values()),"RATTLE_THEOREM_AXIOMS")
    need((r.out/"StateExact.olean").is_file(),"MISSING_OLEAN")
    result["rattle"] = dict(status="PASS",theorems=len(rows),axioms=rows,
                            proof_olean_sha256=sha(r.out/"StateExact.olean"),
                            scope="upstream Instr.exec and dispatch for exact VXORPD; not fetch/cycle or VADDPD semantics")
    print("RATTLE_STATE_THEOREMS=%d/%d_PASS"%(len(rows),len(THEOREMS)),flush=True)

def assembly(body):
    return """.text
.globl _start
.type _start,@function
_start:
    ldmxcsr mx_default(%rip)
    vmovupd seeds(%rip), %ymm0
    vmovupd sentinel(%rip), %ymm1
    lea values(%rip), %rdi
    mov %rdi, output+64(%rip)
    mov %rsp, output+80(%rip)
    cmp %rdi, %rdi
    pushfq
    popq %rax
    mov %rax, output+96(%rip)
    stmxcsr output+112(%rip)
    call pick
.globl after_call
after_call:
    vmovupd %ymm0, output(%rip)
    vmovupd %ymm1, output+32(%rip)
    mov %rdi, output+72(%rip)
    mov %rsp, output+88(%rip)
    pushfq
    popq %rax
    mov %rax, output+104(%rip)
    stmxcsr output+116(%rip)
    mov $1, %eax
    mov $1, %edi
    lea output(%rip), %rsi
    mov $120, %edx
    syscall
    cmp $120, %rax
    jne write_failed
    xor %edi, %edi
    jmp done
write_failed:
    mov $99, %edi
done:
    mov $60, %eax
    syscall
.size _start, .-_start
.globl pick
.type pick,@function
pick:
    .byte """+", ".join(f"0x{x:02x}" for x in body)+"""
.size pick, .-pick
.section .rodata
.balign 32
values:
    .double 1,2,3,4,5,6,7,8,9,10,11,12
seeds:
    .quad """+", ".join(hex(x) for x in SEED)+"""
sentinel:
    .quad """+", ".join(hex(x) for x in SENTINEL)+"""
mx_default:
    .long 0x1f80
.bss
.balign 32
output:
    .zero 120
.section .note.GNU-stack,"",@progbits
"""

def verify_state(raw, want):
    need(len(raw)==120,"STATE_RECORD_LENGTH")
    words=struct.unpack("<14Q2I",raw)
    need(raw[:32]==want,"YMM0")
    need(words[4:8]==SENTINEL,"YMM1")
    need(words[8]==words[9]!=0,"RDI")
    need(words[10]==words[11]!=0,"RSP")
    need(words[12]==words[13] and words[12]&0x40,"RFLAGS")
    need(words[14]==words[15]==0x1f80,"MXCSR")
    return dict(ymm0_hex=raw[:32].hex(),ymm1_hex=raw[32:64].hex(),
                rdi=words[8],rsp=words[10],rflags=words[12],mxcsr=words[14])

def oracle_controls(r):
    raw=struct.pack("<14Q2I",*[0]*4,*SENTINEL,0x1000,0x1000,0x2000,0x2000,0x246,0x246,0x1f80,0x1f80)
    verify_state(raw,b"\0"*32)
    rows={"valid":"PASS"}
    for i,name in [(0,"ymm0"),(32,"ymm1"),(72,"rdi"),(88,"rsp"),(104,"flags"),(116,"mxcsr")]:
        b=bytearray(raw); b[i]^=1
        try: verify_state(bytes(b),b"\0"*32)
        except RuntimeError: rows[name]="PASS_REJECTED"
        else: raise RuntimeError("ORACLE_ACCEPTED_"+name)
    save(r.out/"oracle-controls.json",rows)
    print("STATE_ORACLE_CONTROLS=7/7_PASS",flush=True)

def sail_case(r,emu,tag,body,want):
    src=r.out/(tag+".S"); src.write_text(assembly(body)); bin=r.out/(tag+".elf")
    r.cmd(tag+"-wrapper-link",["gcc","-static","-nostdlib","-no-pie","-Wl,--build-id=none","-o",bin,src],seconds=60)
    raw,rec=prev.read_pick(bin,2)
    need(raw==body,"WRAPPER_BODY_BINDING "+tag)
    addr=prev.symbols(r,bin,tag)
    need(rec["symbol_value"]==addr["pick"],"WRAPPER_ADDR")
    save(r.out/(tag+"-wrapper-binding.json"),dict(rec,sha256=sha(bin),symbols=addr,
         synthetic=(tag=="xor_isolated")))
    argv=[str(emu),"-d","-cpu","3",str(bin)]
    stdout=r.out/(tag+".stdout.bin"); stderr=r.out/(tag+".trace.log")
    started=time.monotonic(); rc=None
    try:
        with stdout.open("wb") as o, stderr.open("wb") as e:
            rc=subprocess.run(["timeout","-k","15s","120s","nice","-n","15",*argv],
                              cwd=r.out,env=r.env,stdin=subprocess.DEVNULL,stdout=o,stderr=e).returncode
    finally:
        r.commands.append(dict(name="sail-"+tag,argv=argv,cwd=str(r.out),timeout_seconds=120,
                               exit_code=rc,elapsed_seconds=round(time.monotonic()-started,3)))
        save(r.out/"commands.json",r.commands)
    need(rc==0,"SAIL_EXIT "+str(rc))
    state=verify_state(stdout.read_bytes(),want)
    trace=stderr.read_text(errors="replace")
    steps=[(int(a,16),int(b,16)) for a,b in re.findall(r"(?m)^\[\d+\] RIP=0x([0-9a-f]+).*? RSP=0x([0-9a-f]+)$",trace)]
    pick=addr["pick"]; ids=[i for i,(rip,_) in enumerate(steps) if rip==pick]
    need(len(ids)==1,"PICK_ENTRY")
    offsets=[0,4,5,6,7,8,9] if tag=="xor_isolated" else [0,4,9]
    span=steps[ids[0]:ids[0]+len(offsets)+1]
    need([a for a,_ in span]==[pick+x for x in offsets]+[addr["after_call"]],"RIP_TRACE")
    need([b for _,b in span]==[state["rsp"]-8]*len(offsets)+[state["rsp"]],"RET_STACK_TRACE")
    need("fault #" not in trace,"SAIL_FAULT")
    print("sail-"+tag,"PASS",flush=True)
    return dict(status="PASS",state=state,trace_steps=len(steps),bytes_sha256=sha(stdout),
                trace_sha256=sha(stderr),synthetic=(tag=="xor_isolated"))

def sail(r,emu,bodies,result):
    oracle_controls(r)
    cases={"fixed":(bodies["fixed"],struct.pack("<4d",7,8,9,10)),
           "defective":(bodies["defective"],struct.pack("<4d",5,6,7,8)),
           "xor_isolated":(bodies["fixed"][:4]+b"\x90"*5+bodies["fixed"][9:],b"\0"*32)}
    rows={}
    for name,(body,want) in cases.items():
        try: rows[name]=sail_case(r,emu,name,body,want)
        except Exception as e:
            rows[name]=dict(status="ABSTAIN",reason=str(e)); print(name,"ABSTAIN",e,flush=True)
    result["sail"]=dict(status="PASS" if all(v["status"]=="PASS" for v in rows.values()) else "ABSTAIN",
                        cases=rows,oracle_controls=7,
                        scope="concrete emulator YMM0/YMM1, RDI/RSP/RFLAGS/MXCSR; synthetic XOR control labelled; not universal proof")

def main(commit):
    need(re.fullmatch(r"[a-f0-9]{40}",commit),"COMMIT_SCHEMA")
    need(capture(["git","rev-parse","HEAD"],SOURCE)==commit,"RESEARCH_COMMIT")
    need(capture(["git","branch","--show-current"],SOURCE)=="research/formal-02","RESEARCH_BRANCH")
    need(not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_DIRTY")
    need(subprocess.run(["git","merge-base","--is-ancestor",LAST_COMMIT,commit],cwd=SOURCE).returncode==0,
         "DECODER_ANCESTRY")
    lock=(STATE/"02.04.lock").open("a"); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-04.",dir=ROOT))
    work=Path(tempfile.mkdtemp(prefix="state-",dir=STATE))
    print("EVIDENCE="+str(out),flush=True)
    r=Runner(out,work,1)
    for f,dst in [(Path(__file__),"state.py"),(SOURCE/"StateExact.lean","StateExact.lean"),
                  (prev.SOURCE/"decode.py","prior-decoder.py"),(SOURCE.parent/"run.py","preparation-runner.py")]:
        shutil.copyfile(f,out/dst)
    result=dict(experiment="SUPEROPT-FORMAL-02.04",research_commit=commit,
                verdict="ABSTAIN_STATE_SEMANTICS_INCOMPLETE",production="HOLD",
                architecture_changed=False,system_toolchain_changed=False,model_rebuild=False,
                new_native_kernel_execution=False,formal_machine_code_refinement="NOT_PROVEN",
                external_model_refinement="NOT_PROVEN",full_vaddpd_semantics="NOT_PROVEN",
                rattle=dict(status="NOT_RUN"),sail=dict(status="NOT_RUN"),
                next_action="SUPEROPT-FORMAL-02.04_DIAGNOSTIC")
    try:
        lean,olean,emu,paths,bodies=prev.verify_preflight(r,result)
        before=bind_previous(r,result,bodies,olean)
        for key,call in [("rattle",lambda:proof(r,lean,olean,result)),
                         ("sail",lambda:sail(r,emu,bodies,result))]:
            try: call()
            except Exception as e:
                result[key]=dict(status="ABSTAIN",reason=str(e)); print(key,"ABSTAIN",e,flush=True)
        after=prev.tree_manifest(olean.parent)
        save(out/"rattle-imports-after.json",after)
        need(before==after,"RATTLE_IMPORT_TREE_CHANGED")
        result["rattle_import_tree_unchanged"]=True
        result["rattle_import_tree_files"]=len(before)
        prev.check_sources(r,paths,"after")
        need(sha(OLD_LEAN)==OLD_LEAN_SHA and sha(lean)==result["rattle_lean_sha256"] and
             sha(olean)==result["rattle_root_olean_sha256"] and sha(emu)==result["sail_emulator_sha256"] and
             sha(out/"DecodeExact.olean")==LAST_OLEAN,"TOOLCHAIN_CHANGED")
        need(all(sha(prev.INTAKE/p)==h for p,h in prev.PINS.items()),"INPUT_CHANGED")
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
