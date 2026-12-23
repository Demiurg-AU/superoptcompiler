#!/usr/bin/env python3
"""Isolate the 02.05.04 proof obligations in a fresh evidence directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

SOURCE = Path(__file__).resolve().parent
BASE = "8bf73fe17e6bd589506b6e49cc23aaf1adae2ea4"
ROOT = Path.home() / "workspace"
PREV = ROOT / "SUPEROPT-FORMAL-02-05-04.erd3osy6"
BUILD = ROOT / "SUPEROPT-FORMAL-02-WORK/build-tkksywfu"
LEAN = BUILD / "lean/lean-4.33.1-linux/bin/lean"
LIB = BUILD / "rattle/x86-model/x86/lean/.lake/build/lib/lean"
PINS = {
    LEAN: "e8baaa71855a616dc351028f3ad2200051b0671f423a1696a100e809302d5550",
    LIB / "X86.olean": "b16dd0d058c5eb6f6ef6a4e9c778ad49356fdfd3b9fd200c0b586016ba25f9db",
    PREV / "FPLaneRoute.olean": "6e7d027c7a85dab750042a8e971fc99c8633e3423eb65dac9721e03703cfdaac",
}
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}

def need(ok, what):
    if not ok:
        raise RuntimeError(what)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def git(*args):
    return subprocess.check_output(["git", *args], cwd=SOURCE, text=True, timeout=30).strip()

def main(commit):
    need(re.fullmatch(r"[a-f0-9]{40}", commit) and git("rev-parse","HEAD")==commit,
         "RESEARCH_COMMIT")
    need(git("branch","--show-current")=="research/formal-02","RESEARCH_BRANCH")
    need(not git("status","--porcelain","--untracked-files=no"),"RESEARCH_DIRTY")
    need(subprocess.run(["git","merge-base","--is-ancestor",BASE,commit],
                        cwd=SOURCE).returncode==0,"BASE_ANCESTRY")
    out = Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-05-04-DIAG.",dir=ROOT))
    print("EVIDENCE="+str(out),flush=True)
    rows=[]
    result = dict(experiment="SUPEROPT-FORMAL-02.05.04-DIAGNOSTIC",research_commit=commit,
                  prior_theorems=78,theorems_expected=18,production="HOLD",official_stage_closed=False,
                  rows=rows)
    try:
        with (out/"previous-integrity.log").open("w") as f:
            p=subprocess.run(["sha256sum","--strict","-c","SHA256SUMS"],cwd=PREV,
                             stdout=f,stderr=subprocess.STDOUT,timeout=300)
        need(p.returncode==0,"PREVIOUS_MANIFEST")
        previous=json.loads((PREV/"result.json").read_text())
        need(previous["research_commit"]==BASE and previous["prior_axiom_reports"]==78 and
             previous["rattle_import_tree_unchanged"] is True and previous["production"]=="HOLD",
             "PREVIOUS_CONTRACT")
        need(all(p.is_file() and sha(p)==pin for p,pin in PINS.items()),"PROOF_TOOLCHAIN_PINS")
        result["previous_manifest_sha256"]=sha(PREV/"SHA256SUMS")
        print("PREVIOUS_EVIDENCE_AND_PINNED_IMPORTS=PASS",flush=True)
        for mod in ("RawWordRoute","RawLaneBridge"):
            shutil.copyfile(SOURCE/(mod+".lean"),out/(mod+".source.lean"))
        shutil.copyfile(__file__,out/"diagnose_raw.py")
        word=(out/"RawWordRoute.source.lean").read_text()
        lane=(out/"RawLaneBridge.source.lean").read_text()
        def statements(s):
            return re.findall(r"^theorem .*? :=",s,re.M|re.S)
        for mod,s in (("RawWordRoute",word),("RawLaneBridge",lane)):
            need(len(statements(s))==9 and statements(s)==statements((PREV/(mod+".lean")).read_text()),
                 "ORIGINAL_STATEMENTS "+mod)
        result["original_theorem_statements_unchanged"]=True
        print("ORIGINAL_THEOREM_STATEMENTS=18/18_UNCHANGED",flush=True)
        env=dict(os.environ)
        env["LEAN_PATH"]=f"{out}:{PREV}:{LIB}"
        env["LEAN_NUM_THREADS"]="1"

        def run(module,names):
            started=time.monotonic()
            with (out/(module+".log")).open("w") as f:
                p=subprocess.run(["timeout","-k","15s","240s","nice","-n","10",
                                  str(LEAN),"-o",str(out/(module+".olean")),str(out/(module+".lean"))],
                                 cwd=out,env=env,stdout=f,stderr=subprocess.STDOUT)
            text=(out/(module+".log")).read_text(errors="replace")
            reports={}
            for m in re.finditer(r"'Formal020504\.(\w+)' (does not depend on any axioms|depends on axioms: \[(.*?)\])",
                                 text,re.S):
                need(m[1] not in reports,"DUPLICATE_AXIOM_REPORT")
                reports[m[1]]=[] if m[3] is None else [x.strip() for x in m[3].split(",") if x.strip()]
            ok=(p.returncode==0 and set(reports)==set(names) and
                all(set(v)<=ALLOWED for v in reports.values()) and (out/(module+".olean")).is_file())
            row=dict(module=module,theorems=names,accepted=names if ok else [],axioms=reports,
                     status="PASS" if ok else "TIMEOUT" if p.returncode==124 else "ABSTAIN",
                     exit_code=p.returncode,seconds=round(time.monotonic()-started,3))
            if ok: row["olean_sha256"]=sha(out/(module+".olean"))
            rows.append(row)
            print(json.dumps(row),flush=True)
            if not ok: print(text[-8000:],flush=True)
            return ok

        starts=list(re.finditer(r"^theorem (\w+)",word,re.M))
        need(len(starts)==9,"WORD_COUNT")
        header=word[:starts[0].start()]
        stop=word.index("#print axioms")
        for i,m in enumerate(starts):
            module=f"RawWordDiag{i+1:02d}"
            decl=word[m.start():(starts[i+1].start() if i+1<len(starts) else stop)]
            h=header if i==0 else header.replace("import FPLaneRoute",f"import RawWordDiag{i:02d}",1)
            (out/(module+".lean")).write_text(h+decl+f"\n#print axioms {m[1]}\nend Formal020504\n")
            if not run(module,[m[1]]):
                result["first_blocked"]=m[1]
                print("FIRST_BLOCKED_THEOREM="+m[1],flush=True)
                break
        word_pass=sum(len(r["accepted"]) for r in rows)
        print(f"RAW_WORD_THEOREMS={word_pass}/9_PASS",flush=True)
        if word_pass==9:
            (out/"RawWordRoute.lean").write_text("import RawWordDiag09\n")
            with (out/"aggregate.log").open("w") as f:
                p=subprocess.run(["timeout","120s",str(LEAN),"-o",str(out/"RawWordRoute.olean"),
                                  str(out/"RawWordRoute.lean")],cwd=out,env=env,
                                 stdout=f,stderr=subprocess.STDOUT)
            need(p.returncode==0 and (out/"RawWordRoute.olean").is_file(),"WORD_AGGREGATE")
            (out/"RawLaneBridge.lean").write_text(lane)
            names=re.findall(r"^theorem (\w+)",lane,re.M)
            need(len(names)==9,"LANE_COUNT")
            if not run("RawLaneBridge",names): result["first_blocked"]="RawLaneBridge"
        need(all(sha(p)==pin for p,pin in PINS.items()),"PROOF_TOOLCHAIN_CHANGED")
        need(git("rev-parse","HEAD")==commit and not git("status","--porcelain","--untracked-files=no"),
             "RESEARCH_CHANGED")
    except Exception as e:
        result["reason"]=str(e)
        print("ABSTAIN",e,flush=True)
    result["diagnostic_theorems_passed"]=sum(len(r["accepted"]) for r in rows)
    result["verdict"]="PASS_DIAGNOSTIC_ONLY" if result["diagnostic_theorems_passed"]==18 and "reason" not in result else "ABSTAIN"
    (out/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    files=sorted(p for p in out.rglob("*") if p.is_file() and p.name!="SHA256SUMS")
    (out/"SHA256SUMS").write_text("".join(f"{sha(p)}  ./{p.relative_to(out)}\n" for p in files))
    v=subprocess.run(["sha256sum","--strict","-c","SHA256SUMS"],cwd=out,capture_output=True,timeout=300)
    # Keep verification log outside the manifest.
    (out.parent/(out.name+".integrity.log")).write_bytes(v.stdout+v.stderr)
    need(v.returncode==0,"FINAL_MANIFEST")
    print(json.dumps(result,indent=2),flush=True)
    print("FINAL_MANIFEST_VERIFICATION=PASS\nEVIDENCE="+str(out),flush=True)
    return 0 if result["verdict"]=="PASS_DIAGNOSTIC_ONLY" else 2

if __name__=="__main__":
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--commit",required=True)
    raise SystemExit(main(ap.parse_args().commit))
