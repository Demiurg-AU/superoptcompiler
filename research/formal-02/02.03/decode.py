#!/usr/bin/env python3
"""FORMAL-02.03: exact symbol bytes, independent decoder and emulator; no model builds."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import ROOT, STATE, OLD_LEAN, OLD_LEAN_SHA, RATTLE, SAIL_X86, Runner, need, sha, save, seal, capture

SOURCE = Path(__file__).resolve().parent
PREP = ROOT / "SUPEROPT-FORMAL-02-02.g4yd2fb3"
INTAKE = ROOT / "SUPEROPT-FORMAL-01-01.G02lfoU4"
PREP_COMMIT = "74af07e7a78888d722d6b7dda46b539674d89880"
FIXED = bytes.fromhex("c5f957c0c5fd584730c3")
DEFECTIVE = bytes.fromhex("c5f957c0c5fd584720c3")
PINS = {
    "fixed/pick.o": "0c63177ff1b2ee17b14b38c1e559d443f6b9eae624fdf9a4de4dcee7f03c3fec",
    "fixed/pick.bin": "9da41a3f5e182c2199ba48fbeac9ef3b59f86a20aa1ebc3c67181bd57f347eab",
    "defective/pick.o": "03caba94747fba6cc411d3c0f232b7a83ee4578bc4dd92a21ab73893fc97ff24",
    "defective/pick.bin": "19abb01f7ef087c39019e2098f08e255a9b33e3ab617359eb6e48051812c6374",
}
AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
THEOREMS = {"xor_exact", "fixed_add_exact", "defective_add_exact", "ret_exact",
            "offset_distinct", "truncate_rejected", "noavx_rejected", "fixed_partition", "defective_partition"}

# Reuse the exact bounded ELF extraction procedure from FORMAL-01.11.
require = need
def read_pick(path, expected_kind):
    """ELF64 little-endian symbol extraction from original bytes, not disassembly text."""
    data = path.read_bytes()
    require(len(data) >= 64 and data[:7] == b"\x7fELF\x02\x01\x01", "ELF_IDENT")
    kind, machine, ver, _, phoff, shoff, _, ehsize, phentsize, phnum, shentsize, shnum, _ = (
        struct.unpack_from("<HHIQQQIHHHHHH", data, 16))
    require(kind == expected_kind and machine == 62 and ver == 1 and ehsize == 64,
            "ELF_HEADER")
    require(shentsize == 64 and 0 < shnum < 65535 and shoff + shnum * 64 <= len(data),
            "ELF_SECTION_TABLE")
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * 64) for i in range(shnum)]

    def payload(s):
        require(s[1] != 8 and s[4] + s[5] <= len(data), "ELF_SECTION_RANGE")
        return data[s[4]:s[4] + s[5]]

    matches = []
    for s in sections:
        if s[1] != 2:
            continue
        require(s[6] < shnum and sections[s[6]][1] == 3 and s[9] == 24 and s[5] % 24 == 0,
                "ELF_SYMTAB")
        strings = payload(sections[s[6]])
        symbols = payload(s)
        for off in range(0, len(symbols), 24):
            name, info, _, sec, value, size = struct.unpack_from("<IBBHQQ", symbols, off)
            require(name < len(strings), "ELF_SYMBOL_NAME")
            end = strings.find(b"\0", name)
            require(end >= name, "ELF_STRING")
            if strings[name:end] == b"pick" and info & 15 == 2:
                matches.append((sec, value, size))
    require(len(matches) == 1, "ELF_PICK_UNIQUE")
    sec, value, size = matches[0]
    require(0 < sec < shnum and size == 10, "ELF_PICK_SIZE")
    s = sections[sec]
    require(s[1] == 1 and s[2] & 4, "ELF_EXECUTABLE_SECTION")
    rel = value if kind == 1 else value - s[3]
    blob = payload(s)
    require(0 <= rel and rel + size <= len(blob), "ELF_PICK_RANGE")
    fileoff = s[4] + rel
    raw = blob[rel:rel + size]
    for reloc in sections:
        if reloc[1] not in (4, 9):
            continue
        stride = 24 if reloc[1] == 4 else 16
        require(reloc[9] == stride and reloc[5] % stride == 0, "ELF_RELOC_TABLE")
        if kind == 1 and reloc[7] != sec:
            continue
        rb = payload(reloc)
        for off in range(0, len(rb), stride):
            site = struct.unpack_from("<Q", rb, off)[0]
            require(not value <= site < value + size, "ELF_RELOCATION_IN_PICK")
    mapped = False
    if kind == 2:
        require(phentsize == 56 and phoff + phnum * 56 <= len(data), "ELF_PROGRAM_TABLE")
        for i in range(phnum):
            typ, flags, offset, vaddr, _, filesz, memsz, _ = struct.unpack_from(
                "<IIQQQQQQ", data, phoff + i * 56)
            if typ == 1 and flags & 1 and vaddr <= value and value + size <= vaddr + filesz:
                require(filesz <= memsz and offset + filesz <= len(data), "ELF_LOAD_RANGE")
                require(offset + value - vaddr == fileoff, "ELF_SECTION_SEGMENT_MISMATCH")
                mapped = True
        require(mapped, "ELF_NO_EXECUTABLE_LOAD_MAPPING")
    return raw, {"file_offset": fileoff, "symbol_value": value, "size": size,
                 "bytes_hex": raw.hex(), "executable_segment_bound": mapped if kind == 2 else None}


def load(p):
    return json.loads(p.read_text())

def bind_artifact(rec, expected, root):
    p = Path(rec["path"])
    need(p.is_file() and p.resolve().is_relative_to(root.resolve()), "ARTIFACT_PATH " + str(p))
    need(rec["sha256"] == expected and sha(p) == expected and p.stat().st_size == rec["bytes"],
         "ARTIFACT_IDENTITY " + str(p))
    return p

def tree_manifest(root):
    # This is a new binding at 02.03 entry, not a claim that every dependency was
    # individually hashed at 02.02.
    files = sorted(p for p in root.rglob("*") if p.is_file() and ".olean" in p.name)
    need(len(files) > 1, "MISSING_TRANSITIVE_OLEAN_FILES")
    return {str(p.relative_to(root)): sha(p) for p in files}

def check_sources(runner, paths, suffix):
    for name, path, pin in paths:
        need(runner.cmd(name+"-revision-"+suffix, ["git","rev-parse","HEAD"], path)==pin, name+"_REVISION")
        runner.clean(name+"-"+suffix, path)

def verify_preflight(runner, result):
    c = load(STATE / "current.json")
    need(c.get("stage")=="02.02" and Path(c["evidence"]).resolve()==PREP.resolve(), "PREP_CURRENT_BINDING")
    for path, key in [(PREP/"SHA256SUMS","manifest_sha256"),(PREP/"result.json","result_sha256")]:
        need(sha(path)==c[key], "PREP_PIN "+key)
    runner.cmd("prep-integrity", ["sha256sum","--strict","-c","SHA256SUMS"], PREP, seconds=300)
    runner.cmd("intake-integrity", ["sha256sum","--strict","-c","SHA256SUMS"], INTAKE, seconds=300)
    p = load(PREP/"result.json")
    need(p["research_commit"]==PREP_COMMIT and p["verdict"]=="PASS_SCOPED_INDEPENDENT_MODEL_PREPARATION",
         "PREP_CONTRACT")
    need(p["rattle"]["status"]==p["sail"]["status"]=="PASS" and
         p["rattle"]["kernel_recheck"]=="PASS" and p["sail"]["upstream_avx_count"]==68, "PREP_CONTROLS")
    work=Path(p["build_root"]).resolve()
    need(work==Path(c["build_root"]).resolve() and work.is_relative_to(STATE.resolve()),"BUILD_ROOT")
    rat, sail = p["rattle"], p["sail"]
    lean=bind_artifact(rat["toolchain"]["lean"], "e8baaa71855a616dc351028f3ad2200051b0671f423a1696a100e809302d5550", work)
    olean=bind_artifact(rat["x86_olean"], "b16dd0d058c5eb6f6ef6a4e9c778ad49356fdfd3b9fd200c0b586016ba25f9db", work)
    emu=bind_artifact(sail["emulator"], "c489220164fcfcc6eb1c7db954501221789a000ed5d2f6a157f04c1521ed9a29", work)
    paths=[("rattle",Path(rat["source_path"]),RATTLE[1]),("sail",Path(sail["source_path"]),SAIL_X86[1])]
    need(all(x.resolve().is_relative_to(work) for _,x,_ in paths),"SOURCE_SCOPE")
    check_sources(runner,paths,"before")
    need(sha(OLD_LEAN)==OLD_LEAN_SHA,"WORKING_LEAN_PIN")
    records={}
    bodies={}
    for rel, digest in PINS.items():
        f=INTAKE/rel
        need(sha(f)==digest,"ELF_PIN "+rel)
        raw,rec=read_pick(f,1 if rel.endswith(".o") else 2)
        variant=rel.split("/")[0]
        need(raw==(FIXED if variant=="fixed" else DEFECTIVE),"EXACT_BODY "+rel)
        if variant in bodies: need(bodies[variant]==raw,"OBJ_EXEC_BINDING")
        bodies[variant]=raw
        records[rel]=dict(rec,sha256=digest,source=str(f))
    need([i for i,(a,b) in enumerate(zip(bodies["fixed"],bodies["defective"])) if a!=b]==[8],"BYTE_DELTA")
    save(runner.out/"exact-symbols.json",records)
    shutil.copyfile(PREP/"result.json",runner.out/"previous-result.json")
    result.update(preparation_binding=dict(result_sha256=c["result_sha256"],manifest_sha256=c["manifest_sha256"]),
                  exact_elf_symbols=4,byte_delta_index=8,model_binaries_reused=True,
                  rattle_lean_sha256=sha(lean),rattle_root_olean_sha256=sha(olean),sail_emulator_sha256=sha(emu))
    print("PREPARATION_AND_EXACT_ELF=PASS; NO_REBUILD",flush=True)
    return lean,olean,emu,paths,bodies

def render_lean(bodies, template):
    fixed, bad=bodies["fixed"],bodies["defective"]
    arrays=dict(fixedBody=fixed,defectiveBody=bad,fixedXor=fixed[:4],fixedAdd=fixed[4:9],
                defectiveAdd=bad[4:9],fixedRet=fixed[9:])
    need(fixed[:4]==bad[:4] and fixed[9:]==bad[9:],"SHARED_PARTS")
    defs="\n".join("def "+name+" : List (BitVec 8) := ["+
                   ", ".join(f"0x{v:02x}" for v in raw)+"]" for name,raw in arrays.items())
    need(template.count("-- EXACT_BYTES_INSERT")==1,"LEAN_TEMPLATE_MARKER")
    return template.replace("-- EXACT_BYTES_INSERT",defs)

def rattle_check(r,lean,olean,bodies,result):
    path=r.out/"DecodeExact.lean"
    path.write_text(render_lean(bodies,(SOURCE/"DecodeExact.lean").read_text()))
    env=r.env | {"LEAN_PATH":str(olean.parent),"PATH":str(lean.parent)+":"+r.env["PATH"]}
    r.cmd("rattle-lean-version",[lean,"--version"],env=env)
    before=tree_manifest(olean.parent)
    save(r.out/"rattle-imports-before.json",before)
    try:
        log=r.cmd("rattle-decoder",[lean,"-o",r.out/"DecodeExact.olean",path],r.out,seconds=900,env=env)
        rows={}
        for m in re.finditer(r"'Formal0203\.(\w+)' (does not depend on any axioms|depends on axioms: \[(.*?)\])",log):
            n=m[1]; need(n not in rows,"DUPLICATE_AXIOM_REPORT")
            rows[n]=[] if m[3] is None else [x.strip() for x in m[3].split(",") if x.strip()]
        need(set(rows)==THEOREMS and all(set(x)<=AXIOMS for x in rows.values()),"RATTLE_THEOREM_AXIOMS")
        need((r.out/"DecodeExact.olean").is_file(),"MISSING_OLEAN")
        result["rattle"]=dict(status="PASS",theorems=len(rows),axioms=rows,
                              proof_olean_sha256=sha(r.out/"DecodeExact.olean"),
                              scope="exact decodeBytes AST in pinned model; no ISA adequacy claim")
    finally:
        after=tree_manifest(olean.parent)
        save(r.out/"rattle-imports-after.json",after)
        need(before==after,"RATTLE_IMPORT_TREE_CHANGED")
        result["rattle_import_tree_files"]=len(before)
        result["rattle_import_tree_unchanged"]=True

def assembly(body):
    return """.text
.globl _start
.type _start,@function
_start:
    lea values(%rip), %rdi
    call pick
.globl after_call
after_call:
    vmovupd %ymm0, output(%rip)
    mov $1, %eax
    mov $1, %edi
    lea output(%rip), %rsi
    mov $32, %edx
    syscall
    cmp $32, %rax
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
.bss
.balign 32
output:
    .zero 32
.section .note.GNU-stack,"",@progbits
"""

def symbols(r,binary,tag):
    log=r.cmd(tag+"-symbols",["nm","--defined-only",binary])
    found={}
    for line in log.splitlines():
        p=line.split()
        if len(p)==3 and p[2] in {"pick","after_call"}:
            need(p[2] not in found,"DUPLICATE_WRAPPER_SYMBOL")
            found[p[2]]=int(p[0],16)
    need(set(found)=={"pick","after_call"},"WRAPPER_SYMBOLS")
    return found

def trace_run(r,emu,binary,tag,cpu,expected,addr):
    argv=[str(emu),"-d","-cpu",str(cpu),str(binary)]
    stdout=r.out/(tag+".stdout.bin"); stderr=r.out/(tag+".trace.log")
    started=time.monotonic(); rc=None
    try:
        with stdout.open("wb") as o, stderr.open("wb") as e:
            proc=subprocess.run(["timeout","-k","15s","120s","nice","-n","15",*argv],
                                cwd=r.out,env=r.env,stdin=subprocess.DEVNULL,stdout=o,stderr=e)
        rc=proc.returncode
    finally:
        r.commands.append(dict(name=tag,argv=argv,cwd=str(r.out),timeout_seconds=120,
                               exit_code=rc,elapsed_seconds=round(time.monotonic()-started,3)))
        save(r.out/"commands.json",r.commands)
    trace=stderr.read_text(errors="replace")
    steps=[(int(a,16),int(b,16)) for a,b in re.findall(r"(?m)^\[\d+\] RIP=0x([0-9a-f]+).*? RSP=0x([0-9a-f]+)$",trace)]
    pick=addr["pick"]
    ids=[i for i,(rip,_) in enumerate(steps) if rip==pick]
    need(len(ids)==1,tag+"_PICK_ENTRY")
    i=ids[0]
    if expected is not None:
        need(rc==0 and stdout.read_bytes()==struct.pack("<4d",*expected),tag+"_ORACLE")
        need([a for a,_ in steps[i:i+4]]==[pick,pick+4,pick+9,addr["after_call"]],tag+"_RIP_TRACE")
        s=[b for _,b in steps[i:i+4]]
        need(s==[s[0]]*3+[s[0]+8],tag+"_RET_STACK")
        need("fault #" not in trace,tag+"_FAULT")
    else:
        need(rc==134 and not stdout.read_bytes() and
             re.search(r"fault #6 .*? at RIP=0x"+f"{pick:x}"+r"\b",trace),tag+"_EXPECTED_UD")
    print(tag,"PASS",flush=True)
    return dict(status="PASS",cpu=cpu,exit_code=rc,expected_words=expected,
                trace_steps=len(steps),stdout_sha256=sha(stdout),trace_sha256=sha(stderr))

def sail_check(r,emu,bodies,result):
    rows={}
    variants={"fixed":bodies["fixed"],"defective":bodies["defective"],
              "ud2":bytes.fromhex("0f0b")+bodies["fixed"][2:]}
    for name, body in variants.items():
        try:
            src=r.out/(name+".S"); src.write_text(assembly(body)); bin=r.out/(name+".elf")
            r.cmd(name+"-wrapper-link",["gcc","-static","-nostdlib","-no-pie","-Wl,--build-id=none","-o",bin,src],seconds=60)
            raw,rec=read_pick(bin,2)
            need(raw==body,"WRAPPER_BODY_BINDING "+name)
            addr=symbols(r,bin,name)
            need(rec["symbol_value"]==addr["pick"],"WRAPPER_ADDR")
            save(r.out/(name+"-wrapper-binding.json"),dict(rec,sha256=sha(bin),symbols=addr))
        except Exception as e:
            rows[name]=dict(status="ABSTAIN",reason=str(e))
            if name=="fixed": rows["noavx"]=dict(status="NOT_RUN",reason="fixed wrapper unavailable")
            continue
        tests=[(name,3,[7,8,9,10] if name=="fixed" else [5,6,7,8] if name=="defective" else None)]
        if name=="fixed": tests.append(("noavx",1,None))
        for tag,cpu,want in tests:
            try: rows[tag]=trace_run(r,emu,bin,"sail-"+tag,cpu,want,addr)
            except Exception as e:
                rows[tag]=dict(status="ABSTAIN",reason=str(e)); print(tag,"ABSTAIN",e,flush=True)
    ok=set(rows)=={"fixed","defective","ud2","noavx"} and all(x["status"]=="PASS" for x in rows.values())
    result["sail"]=dict(status="PASS" if ok else "ABSTAIN",cases=rows,
                        wrapper_bodies_bound=len(list(r.out.glob("*-wrapper-binding.json"))),
                        scope="executable model trace and concrete oracle; not a formal AST proof")

def main(commit):
    need(re.fullmatch(r"[a-f0-9]{40}",commit),"COMMIT_SCHEMA")
    need(capture(["git","rev-parse","HEAD"],SOURCE)==commit,"RESEARCH_COMMIT")
    need(capture(["git","branch","--show-current"],SOURCE)=="research/formal-02","RESEARCH_BRANCH")
    need(not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_DIRTY")
    need(subprocess.run(["git","merge-base","--is-ancestor",PREP_COMMIT,commit],cwd=SOURCE).returncode==0,"PREP_ANCESTRY")
    lock=(STATE/"02.03.lock").open("a"); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-03.",dir=ROOT))
    work=Path(tempfile.mkdtemp(prefix="decode-",dir=STATE))
    print("EVIDENCE="+str(out),flush=True)
    r=Runner(out,work,1)
    shutil.copyfile(__file__,out/"decode.py")
    shutil.copyfile(SOURCE/"DecodeExact.lean",out/"template.lean")
    shutil.copyfile(SOURCE.parent/"run.py",out/"preparation-runner.py")
    result=dict(experiment="SUPEROPT-FORMAL-02.03",research_commit=commit,
                verdict="ABSTAIN_EXACT_DECODER_INCOMPLETE",production="HOLD",
                architecture_changed=False,system_toolchain_changed=False,
                model_rebuild=False,new_native_kernel_execution=False,
                formal_machine_code_refinement="NOT_PROVEN",external_model_refinement="NOT_PROVEN",
                rattle=dict(status="NOT_RUN"),sail=dict(status="NOT_RUN"),
                next_action="SUPEROPT-FORMAL-02.03_DIAGNOSTIC")
    try:
        lean,olean,emu,paths,bodies=verify_preflight(r,result)
        for key,call in [("rattle",lambda:rattle_check(r,lean,olean,bodies,result)),
                         ("sail",lambda:sail_check(r,emu,bodies,result))]:
            try: call()
            except Exception as e:
                result[key]=dict(status="ABSTAIN",reason=str(e)); print(key,"ABSTAIN",e,flush=True)
        check_sources(r,paths,"after")
        need(sha(OLD_LEAN)==OLD_LEAN_SHA and sha(lean)==result["rattle_lean_sha256"] and
             sha(olean)==result["rattle_root_olean_sha256"] and sha(emu)==result["sail_emulator_sha256"],"TOOLCHAIN_CHANGED")
        need(capture(["git","rev-parse","HEAD"],SOURCE)==commit and
             not capture(["git","status","--porcelain","--untracked-files=no"],SOURCE),"RESEARCH_CHANGED")
        if result["rattle"]["status"]==result["sail"]["status"]=="PASS":
            result.update(verdict="PASS_SCOPED_INDEPENDENT_EXACT_BYTE_DECODING",
                          next_action="SUPEROPT-FORMAL-02.04_INDEPENDENT_STATE_SEMANTICS")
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
