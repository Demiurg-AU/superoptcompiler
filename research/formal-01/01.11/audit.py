"""Fresh scoped proof replay and artifact audit. Local-only; no installs or execution of audited ELF bodies."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

ROOT = Path.home() / "workspace"
LEAN = Path.home() / ".elan/toolchains/leanprover--lean4---v4.37.1/bin/lean"
CODE = Path(__file__).resolve().parents[1]
AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
MODULES = [
    ("FP64Bridge", "Std", "AVX07R502", 4),
    ("JointRelation", "FP64Bridge", "AVX07R503", 3),
    ("IRModel", "JointRelation", "AVX07R504", 0),
    ("IRPrograms", "IRModel", "AVX07R504", 0),
    ("Composition", "IRPrograms", "AVX07R504", 19),
    ("Contract", "Composition", "Formal0103", 11),
    ("MemoryContract", "Contract", "Formal0104", 25),
    ("FPContract", "MemoryContract", "Formal0105", 25),
    ("AVXState", "FPContract", "Formal0106", 39),
    ("ByteDecoder", "AVXState", "Formal0107", 38),
    ("ArtifactBinding", "ByteDecoder", "Formal0107", 10),
    ("RetABI", "ArtifactBinding", "Formal0108", 46),
    ("EndToEnd", "RetABI", "Formal0109", 12),
    ("BoundaryAudit", "EndToEnd", "Formal0110", 22),
]
EXPECTED_BODIES = {
    "fixed_obj": bytes.fromhex("c5f957c0c5fd584730c3"),
    "fixed_bin": bytes.fromhex("c5f957c0c5fd584730c3"),
    "defective_obj": bytes.fromhex("c5f957c0c5fd584720c3"),
    "defective_bin": bytes.fromhex("c5f957c0c5fd584720c3"),
}
CLAIMS = """import BoundaryAudit

namespace Formal0111
open AVX07R502 AVX07R503 AVX07R504 Formal0103 Formal0104 Formal0105 Formal0106 Formal0107 Formal0108 Formal0109 Formal0110
set_option maxRecDepth 32768
set_option maxHeartbeats 1500000

theorem full_claim :
    EndToEnd pre sourceObs (machineObs fixed_bin_code) (post fixed_bin_code) :=
  fixed_end_to_end

theorem selected_claim :
    EndToEnd selectedPre sourceObs (machineObs fixed_bin_code) (post fixed_bin_code) :=
  selected_end_to_end

theorem defective_rejected :
    ¬ EndToEnd pre sourceObs (machineObs defective_bin_code) (post defective_bin_code) :=
  defective_not_end_to_end

theorem agreement_necessary :
    ¬ EndToEnd loosePre sourceObs (machineObs fixed_bin_code) (post fixed_bin_code) :=
  loose_pre_not_end_to_end

theorem strict_relaxation :
    selectedPre changedIR demoNative ∧ ¬ pre changedIR demoNative :=
  selected_strictly_weaker

#print axioms full_claim
#print axioms selected_claim
#print axioms defective_rejected
#print axioms agreement_necessary
#print axioms strict_relaxation
end Formal0111
"""


def require(ok, label):
    if not ok:
        raise RuntimeError(label)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def canonical(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_manifest(folder, log, expected=None, entries=None):
    if expected is not None:
        require(digest(folder / "SHA256SUMS") == expected, "MANIFEST_PIN " + folder.name)
    if entries is not None:
        require(len((folder / "SHA256SUMS").read_text().splitlines()) == entries, "MANIFEST_COUNT " + folder.name)
    with log.open("wb") as f:
        q = subprocess.run(["sha256sum", "--strict", "-c", "SHA256SUMS"], cwd=folder,
                           stdout=f, stderr=subprocess.STDOUT, timeout=300)
    require(q.returncode == 0, "MANIFEST_INTEGRITY " + folder.name)


def bound(folder, name, h):
    p = folder / name
    require(p.is_file() and not p.is_symlink() and digest(p) == h, "FILE_PIN " + name)
    rows = (folder / "SHA256SUMS").read_text().splitlines()
    require(sum(line in (f"{h}  {name}", f"{h}  ./{name}", f"{h} *{name}", f"{h} *./{name}")
                for line in rows) == 1, "UNBOUND " + name)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=CODE, text=True, timeout=30).strip()


def local_folder(name):
    require(isinstance(name, str) and Path(name).name == name and name not in ("", ".", ".."),
            "LOCAL_PATH_SCOPE")
    folder = ROOT / name
    require(folder.resolve().is_relative_to(ROOT.resolve()), "LOCAL_PATH_ESCAPE")
    return folder


def verify_avx08(local, intake, out):
    root = local_folder(local["avx08"])
    verify_manifest(root, out / "avx08.integrity.log", local["avx08_manifest_sha256"])
    bound(root, "result.json", local["avx08_result_sha256"])
    bound(intake, "provenance/avx08-result.json", local["avx08_result_sha256"])
    audit = load(root / "result.json")
    require(audit["verdict"] == "PASS_FINAL_SCOPED_AVX_EVIDENCE_AUDIT" and
            audit["production"] == "HOLD" and audit["scoped_cycle"] == "COMPLETE" and
            audit["independent_x86_rebuild"] == "PASS" and
            audit["independent_regression_records"] == 7 and
            audit["backend_count"] == 3 and audit["scenarios_per_backend"] == 75 and
            audit["elements_per_backend"] == 64307 and audit["numerical_mismatches"] == 0 and
            audit["identical_output_byte_scenarios"] == 75 and
            audit["scoped_llvm_to_lean_value_and_access_model"] == "PASS",
            "AVX08_SCOPE")
    records = audit["evidence_bindings"]
    require(len(records) == 17, "AVX08_BINDING_COUNT")
    verified = {}
    for key, rec in sorted(records.items()):
        require(re.fullmatch(r"[a-z0-9_]+", key), "AVX08_RECORD_KEY")
        p = Path(rec["path"]).resolve()
        require(p.is_relative_to(ROOT.resolve()), "AVX08_PATH_SCOPE")
        verify_manifest(p, out / ("avx08-" + key + ".log"),
                        rec["manifest_sha256"], rec["entries"])
        if "result_sha256" in rec:
            bound(p, "result.json", rec["result_sha256"])
        verified[key] = {"manifest_sha256": rec["manifest_sha256"], "entries": rec["entries"],
                         "result_sha256": rec.get("result_sha256")}
    write_json(out / "avx08-reverified.json", verified)
    print("AVX08_HISTORICAL_MANIFESTS=17/17_PASS", flush=True)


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


def verify_artifacts(intake, out, old, srcdir, local):
    files = old["elf_artifacts"]
    require(set(files) == {"fixed/pick.o", "fixed/pick.bin", "defective/pick.o", "defective/pick.bin"},
            "ELF_FILE_SET")
    for rel in ("fixed/input.ll", "defective/input.ll"):
        bound(intake, rel, local["input_ir_sha256"])
    ir = (intake / "fixed/input.ll").read_text()
    pick = re.findall(r"(?m)^define <4 x double> @pick\(ptr %src\) \{\n[\s\S]*?^\}\n", ir)
    literal = re.findall(r'^def pickText : String := (".*")$', (srcdir / "Contract.lean").read_text(), re.M)
    require(len(pick) == len(literal) == 1 and pick[0] == json.loads(literal[0]), "EXACT_IR_TEXT")
    (out / "pick.ll").write_text(pick[0])
    binding = (srcdir / "ArtifactBinding.lean").read_text()
    records = {}
    for name, wanted in EXPECTED_BODIES.items():
        variant, kind = name.split("_")
        rel = variant + ("/pick.o" if kind == "obj" else "/pick.bin")
        bound(intake, rel, files[rel])
        raw, meta = read_pick(intake / rel, 1 if kind == "obj" else 2)
        require(raw == wanted, "ELF_CODE " + name)
        literal = re.findall(rf"^def {name}_code : List Nat := (\[[^\]]+\])$", binding, re.M)
        require(len(literal) == 1 and bytes(json.loads(literal[0])) == raw, "ELF_LEAN_CONSTANT " + name)
        meta.update(artifact_sha256=files[rel], path=rel)
        records[name] = meta
    a, b = EXPECTED_BODIES["fixed_bin"], EXPECTED_BODIES["defective_bin"]
    require([i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [8], "BYTE_DELTA")
    write_json(out / "elf-extraction.json", records)
    print("EXACT_IR=PASS; ELF_REEXTRACTION=4/4_PASS; EXECUTABLE_SEGMENTS=2/2_PASS; BYTE_DELTA_INDEX=8", flush=True)


def check_reports(log, source, namespace, count):
    require("sorryAx" not in log and "uses sorry" not in log and "error:" not in log, "LEAN_DIAGNOSTIC")
    names = re.findall(r"^#print axioms (\w+)$", source, re.M)
    reports = re.findall(r"^'([\w.]+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])$", log, re.M)
    require(len(names) == count and len(set(names)) == count, "SOURCE_REPORT_COUNT")
    require([n for n, _ in reports] == [namespace + "." + n for n in names], "LEAN_REPORT_SET")
    evidence = {n: sorted({a.strip() for a in raw.split(",") if a.strip()}) for n, raw in reports}
    require(all(set(a) <= AXIOMS for a in evidence.values()), "AXIOM_ALLOWLIST")
    return evidence


def compile_module(build, module, dep, namespace, count, out, env):
    src = build / (module + ".lean")
    olean = build / (module + ".olean")
    require(not olean.exists(), "OLD_OBJECT_PRESENT " + module)
    source = src.read_text()
    require(re.findall(r"^import (\w+)$", source, re.M) == [dep], "IMPORT_GRAPH " + module)
    log = out / (module + ".log")
    with log.open("wb") as f:
        q = subprocess.run(["timeout", "-k", "10s", "600s", "nice", "-n", "10",
                            str(LEAN), "-o", olean.name, src.name],
                           cwd=build, env=env, stdout=f, stderr=subprocess.STDOUT)
    if q.returncode != 0:
        print(log.read_text()[-5000:], flush=True)
    require(q.returncode == 0 and olean.is_file(), "LEAN_REPLAY " + module + " EXIT=" + str(q.returncode))
    reports = check_reports(log.read_text(), source, namespace, count)
    print(module + " FRESH_BUILD=PASS; AXIOM_REPORTS=" + str(count), flush=True)
    return {"source_sha256": digest(src), "rebuilt_olean_sha256": digest(olean), "axioms": reports}


def run_audit(state, expected_commit):
    os.umask(0o077)
    require(git("rev-parse", "HEAD") == expected_commit, "RESEARCH_COMMIT_PIN")
    require(git("branch", "--show-current") == "research/formal-01" and
            not git("status", "--porcelain", "--untracked-files=no"), "RESEARCH_WORKTREE")
    out = Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-01-11.", dir=ROOT))
    print("EVIDENCE=" + str(out), flush=True)
    build = out / "fresh"
    build.mkdir()
    shutil.copyfile(__file__, out / "audit.py")
    (out / "research-commit.txt").write_text(expected_commit + "\n")
    result = dict(experiment="SUPEROPT-FORMAL-01.11", research_commit=expected_commit,
                  verdict="ABSTAIN_FINAL_AUDIT_INCOMPLETE", production="HOLD",
                  architecture_changed=False, system_toolchain_changed=False,
                  new_native_execution=False, compiler_rebuilt=False,
                  formal_machine_code_refinement="NOT_PROVEN",
                  full_llvm_semantics_formalization="NOT_PROVEN",
                  native_alive2_full_success=False, global_defect_absence="NOT_PROVEN",
                  proof_scope="EXACT_PICK_FUNCTION_SCOPED_MODEL",
                  modules_expected=14, modules_replayed=0, axiom_reports_expected=254,
                  axiom_reports_replayed=0, final_claims_passed=0,
                  scoped_end_to_end="NOT_REVALIDATED")
    try:
        local = load(state / "bindings/01.11.json")
        keys = {"predecessor", "lean_sha256", "intake", "input_ir_sha256",
                "previous_canonical_sha256", "avx08", "avx08_result_sha256", "avx08_manifest_sha256"}
        require(set(local) == keys, "LOCAL_BINDING_SCHEMA")
        for k in keys - {"predecessor", "intake", "avx08"}:
            require(re.fullmatch(r"[0-9a-f]{64}", local[k]), "LOCAL_HASH " + k)
        write_json(out / "local-binding.json", local)
        prior, intake = local_folder(local["predecessor"]), local_folder(local["intake"])
        verify_manifest(prior, out / "prior.integrity.log")
        verify_manifest(intake, out / "intake.integrity.log")
        old = load(prior / "result.json")
        require(canonical(old) == local["previous_canonical_sha256"], "PRIOR_CANONICAL_PIN")
        bound(prior, "result.json", digest(prior / "result.json"))
        current = load(state / "current.json")
        if current["stage"] == "01.10":
            require(Path(current["evidence"]).resolve() == prior.resolve() and
                    current["result_sha256"] == digest(prior / "result.json") and
                    current["manifest_sha256"] == digest(prior / "SHA256SUMS"), "CHECKPOINT_BINDING")
        else:
            require(current["stage"] == "01.11", "CHECKPOINT_STAGE")
        require(old["verdict"] == "PASS_SCOPED_BOUNDARY_AUDIT" and old["lean_exit"] == 0 and
                old["theorems_expected"] == old["theorems_passed"] == 22 and
                old["scoped_end_to_end"] == "PASS_MODEL" and
                old["negative_control"] == "PASS_MODEL_COUNTEREXAMPLE" and
                old["production"] == "HOLD", "PRIOR_SCOPE")
        require(digest(LEAN) == local["lean_sha256"], "LEAN_BINARY_PIN")
        write_json(out / "historical-inputs.json", {"prior_manifest_sha256": digest(prior / "SHA256SUMS"),
                   "prior_result_sha256": digest(prior / "result.json"),
                   "intake_manifest_sha256": digest(intake / "SHA256SUMS"),
                   "lean_sha256": digest(LEAN)})
        pins = old["module_hashes"]
        require(set(pins) == {m + ext for m, _, _, _ in MODULES for ext in (".lean", ".olean")},
                "MODULE_PIN_SET")
        for name, h in sorted(pins.items()):
            bound(prior, name, h)
            if name.endswith(".lean"):
                shutil.copyfile(prior / name, build / name)
                require(digest(build / name) == h, "SOURCE_COPY_PIN " + name)
        require(not list(build.glob("*.olean")), "OLD_OBJECT_IMPORT")
        print("PINNED_SOURCES=14/14_PASS; OLD_OLEAN_FILES_COPIED=0", flush=True)
        verify_artifacts(intake, out, old, build, local)
        result["elf_reextracted"] = 4
        result["exact_ir_binding"] = "PASS"
        verify_avx08(local, intake, out)
        result["historical_avx08_manifests_reverified"] = 17
        env = {k: v for k, v in os.environ.items() if not k.startswith("LEAN_")}
        env["LEAN_PATH"] = str(build)
        (out / "lean-version.txt").write_text(subprocess.check_output([str(LEAN), "--version"], env=env, text=True, timeout=30))
        records = {}
        for module, dep, namespace, count in MODULES:
            rec = compile_module(build, module, dep, namespace, count, out, env)
            require(rec["source_sha256"] == pins[module + ".lean"], "REPLAY_SOURCE_MUTATED")
            rec["historical_olean_sha256"] = pins[module + ".olean"]
            rec["bit_identical_olean"] = rec["rebuilt_olean_sha256"] == rec["historical_olean_sha256"]
            records[module] = rec
            result["modules_replayed"] += 1
            result["axiom_reports_replayed"] += count
            write_json(out / "replay-records.json", records)
        require(result["modules_replayed"] == 14 and result["axiom_reports_replayed"] == 254,
                "REPLAY_COUNTS")
        require({n: {"status": "PASS", "axioms": a} for n, a in
                 ((k.split(".")[-1], v) for k, v in records["BoundaryAudit"]["axioms"].items())}
                == old["theorems"], "BOUNDARY_AXIOMS_CHANGED")
        (build / "FinalClaims.lean").write_text(CLAIMS)
        final = compile_module(build, "FinalClaims", "BoundaryAudit", "Formal0111", 5, out, env)
        write_json(out / "final-claims.json", final)
        result.update(verdict="PASS_FINAL_SCOPED_FORMAL_AUDIT", scoped_cycle="COMPLETE",
                      scoped_end_to_end="PASS_MODEL_FRESH_REPLAY",
                      final_claims_passed=5, negative_control="PASS_MODEL_COUNTEREXAMPLE",
                      selected_agreement="SUFFICIENT_STRICTLY_WEAKER_IN_MODEL",
                      old_olean_imports=0, rebuilt_olean_bit_identical=sum(
                          rec["bit_identical_olean"] for rec in records.values()),
                      next_action="CLOSE_SCOPED_FORMAL_01_RECORD_RESIDUAL_RESEARCH_SEPARATELY")
    except Exception as exc:
        result.update(reason=str(exc), next_action="SUPEROPT-FORMAL-01.11_DIAGNOSTIC")
    write_json(out / "result.json", result)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{digest(p)}  ./{p.relative_to(out)}\n" for p in files))
    verify_manifest(out, out.parent / (out.name + ".integrity.log"))
    if result["verdict"] == "PASS_FINAL_SCOPED_FORMAL_AUDIT":
        with tempfile.NamedTemporaryFile(mode="w", dir=state, prefix=".current-", delete=False) as f:
            json.dump(dict(stage="01.11", evidence=str(out), result_sha256=digest(out / "result.json"),
                           manifest_sha256=digest(out / "SHA256SUMS")), f, indent=2)
            f.write("\n")
            tmp = Path(f.name)
        os.replace(tmp, state / "current.json")
    print(json.dumps(result, indent=2))
    print("FINAL_MANIFEST_VERIFICATION=PASS\nEVIDENCE=" + str(out))
    return 0 if result["verdict"] == "PASS_FINAL_SCOPED_FORMAL_AUDIT" else 2
