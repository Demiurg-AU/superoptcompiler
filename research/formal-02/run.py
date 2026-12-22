#!/usr/bin/env python3
"""FORMAL-02.02: isolated, evidence-sealed preparation; no production writes."""
import argparse
import hashlib
import fcntl
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import zipfile

HOME = Path.home()
ROOT = HOME / "workspace"
STATE = ROOT / "SUPEROPT-FORMAL-02-WORK"
PRIOR = ROOT / "SUPEROPT-FORMAL-01-11.1q6mbvae"
OLD_LEAN = HOME / ".elan/toolchains/leanprover--lean4---v4.37.1/bin/lean"
OLD_LEAN_SHA = "d42bdbe506509e88ecadfef183c0df6f55ddb4dd0c7a9933cb224000c0688490"
BASE = "b2d325eb7514dff3ec5a946555fe0106c3037143"
RATTLE = ("https://github.com/anthropics/rattle.git", "3237c1496bb7566637d2bacf51c67d8c984d4e56")
SAIL_X86 = ("https://github.com/shina-lab/sail-x86.git", "124f885b4f71f077a7bf3f07cdb3bd060995b7ef")
OPAM_REPO = ("https://github.com/ocaml/opam-repository.git", "b828b52af69279577ae571d477e5f875661f4193")
LEAN_RELEASE = ("https://github.com/leanprover/lean4/releases/download/v4.33.1/lean-4.33.1-linux.tar.zst", "890afd185370f85666025b883914ab4f4b339136f8c96167b69cfb62aecaf235")
OPAM_RELEASE = ("https://github.com/ocaml/opam/releases/download/2.4.1/opam-2.4.1-x86_64-linux", "30da8eb20c8f4cfd3818db867d85f26df1ca5ca27cb25910c0235c5a02e12d3b")
Z3_RELEASE = ("https://github.com/Z3Prover/z3/releases/download/z3-4.15.4/z3-4.15.4-x64-glibc-2.39.zip", "a41b690e89c343931471506cdc6d957b6044a200fd2d240cc017432afdff7d3e")
SAIL_RELEASE_SHA = "0b223ed83f521ad87eaacd88186390fbaf0b944f63c6a04a3ebdf96a1ff5a60c"
SAIL_RELEASE_URL = "https://github.com/rems-project/sail/releases/download/0.20.3/sail-0.20.3.tbz"
OCAML_VERSION = "5.4.1"

class Blocked(RuntimeError):
    pass

def need(ok, reason):
    if not ok:
        raise Blocked(reason)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")

def capture(args, cwd):
    return subprocess.check_output(args, cwd=cwd, text=True, timeout=30).strip()

def seal(out):
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{sha(p)}  ./{p.relative_to(out)}\n" for p in files))
    v = subprocess.run(["sha256sum", "--strict", "-c", "SHA256SUMS"], cwd=out, capture_output=True, timeout=300)
    # Verification output never participates in the manifest it verifies.
    (out.parent / (out.name + ".integrity.log")).write_bytes(v.stdout + v.stderr)
    need(v.returncode == 0, "FINAL_MANIFEST")

class Runner:
    def __init__(self, out, work, jobs):
        self.out, self.work, self.jobs = out, work, jobs
        self.commands = []
        # No ambient GitHub tokens, toolchain overrides, or user startup hooks.
        self.env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C"}
        home = work / "home"
        home.mkdir()
        (work / "tmp").mkdir()
        self.env.update(HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"),
                        XDG_CACHE_HOME=str(home / ".cache"), TMPDIR=str(work / "tmp"),
                        GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1",
                        GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1",
                        LC_ALL="C", LEAN_NUM_THREADS=str(jobs), CMAKE_BUILD_PARALLEL_LEVEL=str(jobs))
        self.env["PATH"] = "/usr/local/bin:/usr/bin:/bin"
        self.downloads = work / "downloads"
        self.downloads.mkdir()

    def cmd(self, name, args, cwd=None, seconds=1800, env=None, expect=0):
        cwd = Path(cwd or self.work)
        log = self.out / (name + ".log")
        argv = [str(x) for x in args]
        need(not log.exists(), "DUPLICATE_LOG " + name)
        print("START", name, flush=True)
        started = time.monotonic()
        rc = None
        try:
            with log.open("wb") as file:
                q = subprocess.run(["timeout", "-k", "30s", str(seconds), "nice", "-n", "15", *argv],
                                   cwd=cwd, env=env or self.env, stdin=subprocess.DEVNULL,
                                   stdout=file, stderr=subprocess.STDOUT)
            rc = q.returncode
        finally:
            self.commands.append(dict(name=name, argv=argv, cwd=str(cwd), timeout_seconds=seconds,
                                      exit_code=rc, elapsed_seconds=round(time.monotonic()-started, 3)))
            save(self.out / "commands.json", self.commands)
        need(rc == expect, f"{name}:exit={rc}; see {log}")
        print("PASS", name, flush=True)
        return log.read_text(errors="replace").strip()

    def fetch(self, name, pin):
        path = self.work / name
        path.mkdir()
        self.cmd(name + "-init", ["git", "init", "-q"], path)
        self.cmd(name + "-fetch", ["git", "-c", "protocol.file.allow=never", "fetch",
                                  "--depth=1", "--no-tags", pin[0], pin[1]], path, seconds=1800)
        self.cmd(name + "-checkout", ["git", "checkout", "--detach", "FETCH_HEAD"], path)
        actual = self.cmd(name + "-revision", ["git", "rev-parse", "HEAD"], path)
        need(actual == pin[1], name + "_SOURCE_COMMIT")
        self.clean(name + "-before", path)
        self.cmd(name + "-tree", ["git", "ls-files", "-s"], path)
        return path

    def clean(self, name, path):
        self.cmd(name + "-tracked", ["git", "diff", "--exit-code", "HEAD", "--"], path)

    def download(self, name, release):
        url, digest = release
        target = self.downloads / url.rsplit("/", 1)[-1]
        self.cmd(name + "-download", ["curl", "--fail", "--location", "--silent", "--show-error",
                  "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "20",
                  "--max-time", "1800", "--retry", "2", "--output", target, url], seconds=5500)
        actual = sha(target)
        save(self.out / (name + "-artifact.json"), dict(url=url, expected_sha256=digest, actual_sha256=actual,
                                                        size=target.stat().st_size, path=str(target)))
        need(actual == digest, name + "_DOWNLOAD_SHA256")
        return target

    def tool_hash(self, path):
        p = Path(path)
        need(p.is_file(), "ARTIFACT_MISSING " + str(p))
        return dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size)

    def rattle(self, result):
        path = self.fetch("rattle", RATTLE)
        leanproj = path / "x86-model/x86/lean"
        need((leanproj / "lean-toolchain").read_text().strip() == "leanprover/lean4:v4.33.1", "RATTLE_LEAN_PIN")
        need(json.loads((leanproj / "lake-manifest.json").read_text())["packages"] == [], "UNEXPECTED_LAKE_DEPENDENCIES")
        need(shutil.which("zstd", path=self.env["PATH"]), "MISSING_SYSTEM_PREREQUISITE zstd")
        archive = self.download("lean", LEAN_RELEASE)
        dest = self.work / "lean"
        dest.mkdir()
        self.cmd("lean-extract", ["tar", "--zstd", "-xf", archive, "-C", dest], seconds=600)
        bins = dest / "lean-4.33.1-linux/bin"
        lean = bins / "lean"
        lake = bins / "lake"
        e = self.env | {"PATH": str(bins) + ":" + self.env["PATH"]}
        version = self.cmd("rattle-lean-version", [lean, "--version"], leanproj, env=e)
        need(re.search(r"\bversion 4\.33\.1\b", version), "RATTLE_LEAN_VERSION")
        result["toolchain"] = {"lean": self.tool_hash(lean), "lake": self.tool_hash(lake), "version": version}
        self.cmd("rattle-lake-build", [lake, "build", "--wfail"], leanproj, seconds=14400, env=e)
        result["build"] = "PASS"
        self.cmd("rattle-leanchecker", [lake, "env", "leanchecker", "X86"], leanproj, seconds=7200, env=e)
        result["kernel_recheck"] = "PASS"
        smoke = self.work / "RattleImport.lean"
        smoke.write_text("import X86\nexample : (2 : Nat) + 2 = 4 := by decide\n")
        self.cmd("rattle-import", [lake, "env", "lean", smoke], leanproj, seconds=120, env=e)
        self.clean("rattle-after", path)
        result.update(status="PASS", import_smoke="PASS", source_revision=RATTLE[1],
                      source_path=str(path), x86_olean=self.tool_hash(leanproj / ".lake/build/lib/lean/X86.olean"))

    def sail(self, result):
        path = self.fetch("sail-x86", SAIL_X86)
        need("set(SAIL_REQUIRED_VER 0.20.3)" in (path / "CMakeLists.txt").read_text(), "SAIL_REQUIRED_VERSION_PIN")
        for tool in ("gcc", "g++", "cmake", "make", "pkg-config", "bwrap", "rsync"):
            need(shutil.which(tool, path=self.env["PATH"]), "MISSING_SYSTEM_PREREQUISITE " + tool)
        for tool, args in (("gcc", ["--version"]), ("g++", ["--version"]), ("cmake", ["--version"]),
                           ("gmp", ["--modversion", "gmp"]), ("bwrap", ["--version"])):
            exe = "pkg-config" if tool == "gmp" else tool
            self.cmd("sail-prereq-" + tool, [exe, *args])
        # Do not use any existing global opam switch or Z3 installation.
        opam = self.download("opam", OPAM_RELEASE)
        opam.chmod(0o700)
        z3_archive = self.download("z3", Z3_RELEASE)
        z3_dest = self.work / "z3"
        z3_dest.mkdir()
        with zipfile.ZipFile(z3_archive) as z:
            for n in z.namelist():
                p = Path(n)
                need(not p.is_absolute() and ".." not in p.parts, "Z3_ARCHIVE_PATH")
            z.extractall(z3_dest)
        z3 = z3_dest / "z3-4.15.4-x64-glibc-2.39/bin/z3"
        z3.chmod(0o700)
        e = self.env | {"PATH": str(z3.parent)+":"+self.env["PATH"], "OPAMROOT": str(self.work / "opam-root"),
                        "OPAMJOBS": str(self.jobs), "OPAMYES": "1", "OPAMNODEPEXTS": "true"}
        ver = self.cmd("z3-version", [z3, "-version"], env=e)
        need("4.15.4" in ver, "Z3_VERSION")
        ver = self.cmd("opam-version", [opam, "--version"], env=e)
        need(ver == "2.4.1", "OPAM_VERSION")
        repo = self.fetch("opam-repository", OPAM_REPO)
        meta = repo / "packages/sail/sail.0.20.3/opam"
        m = meta.read_text()
        need(SAIL_RELEASE_SHA in m and SAIL_RELEASE_URL in m, "SAIL_OPAM_SOURCE_PIN")
        shutil.copyfile(meta, self.out / "sail-package.opam")
        # A local repository snapshot and local home avoid global opam updates.
        self.cmd("opam-init", [opam, "init", "--bare", "--no-setup", "--no-opamrc", "--kind=local", "--yes", "default", repo], env=e, seconds=1800)
        self.cmd("opam-switch", [opam, "switch", "create", "formal02", "ocaml-base-compiler." + OCAML_VERSION,
                                 "--yes", "--jobs", str(self.jobs), "--no-depexts", "--require-checksums"], env=e, seconds=14400)
        e["OPAMSWITCH"] = "formal02"
        self.cmd("opam-install-sail", [opam, "install", "--yes", "--no-depexts", "--require-checksums", "--jobs",
                                       str(self.jobs), "sail.0.20.3"], env=e, seconds=21600)
        self.cmd("opam-installed", [opam, "list", "--installed", "--columns=name,version", "--short"], env=e)
        self.cmd("opam-export", [opam, "switch", "export", self.out / "opam-switch.export"], env=e)
        binpath = self.cmd("opam-bin", [opam, "var", "bin"], env=e)
        sail = Path(binpath) / "sail"
        need(sail.resolve().is_relative_to((self.work / "opam-root").resolve()), "SAIL_NOT_ISOLATED")
        e["PATH"] = str(sail.parent) + ":" + e["PATH"]
        version = self.cmd("sail-version", [sail, "--version"], env=e)
        need(re.search(r"(?<![0-9])0\.20\.3(?![0-9])", version), "SAIL_VERSION")
        result["toolchain"] = dict(sail=self.tool_hash(sail), z3=self.tool_hash(z3), opam=self.tool_hash(opam),
                                  version=version, opam_repository_revision=OPAM_REPO[1], ocaml=OCAML_VERSION)
        self.cmd("sail-dir", [sail, "--dir"], env=e)
        b = self.work / "sail-build"
        self.cmd("sail-configure", [ "cmake", "-S", path, "-B", b, "-DCMAKE_BUILD_TYPE=Release",
                                    "-DSAIL_BIN=" + str(sail)], env=e, seconds=1800)
        self.cmd("sail-codegen-and-build", ["cmake", "--build", b, "--target", "sail-x86-user",
                                            "--parallel", str(self.jobs)], env=e, seconds=14400)
        emulator = b / "usermode-emu/sail-x86-user"
        result.update(build="PASS", emulator=self.tool_hash(emulator))
        test = self.work / "avx-test"
        self.cmd("sail-avx-test-compile", ["gcc", "-static", "-nostdlib", "-mavx", "-mf16c", "-o",
                                           test, path / "test/avx-test.c"], env=e, seconds=180)
        log = self.cmd("sail-avx-test-run", [emulator, test], env=e, seconds=600)
        matches = re.findall(r"(?m)^(\d+) tests, (\d+) failures\s*$", log)
        need(len(matches) == 1 and int(matches[0][0]) > 0 and int(matches[0][1]) == 0, "SAIL_AVX_ORACLE")
        self.clean("sail-after", path)
        self.clean("opam-repository-after", repo)
        result.update(status="PASS", upstream_avx_test="PASS", upstream_avx_count=int(matches[0][0]),
                      source_revision=SAIL_X86[1], source_path=str(path), avx_binary=self.tool_hash(test))

def prior_contract():
    p = json.loads((PRIOR / "result.json").read_text())
    need(p["experiment"] == "SUPEROPT-FORMAL-01.11" and p["verdict"] == "PASS_FINAL_SCOPED_FORMAL_AUDIT",
         "PRIOR_VERDICT")
    counts = {"modules_replayed":14, "axiom_reports_replayed":254, "final_claims_passed":5,
              "rebuilt_olean_bit_identical":14, "old_olean_imports":0, "elf_reextracted":4,
              "historical_avx08_manifests_reverified":17}
    need(all(p.get(k) == v for k,v in counts.items()), "PRIOR_COUNTS")
    need(p.get("production") == "HOLD" and p.get("scoped_cycle") == "COMPLETE", "PRIOR_SCOPE")
    return dict(result_sha256=sha(PRIOR/"result.json"), manifest_sha256=sha(PRIOR/"SHA256SUMS"), **counts)

def main(expected, jobs):
    code = Path(__file__).resolve().parent
    checkout = Path(capture(["git", "rev-parse", "--show-toplevel"], code)).resolve()
    need(re.fullmatch(r"[a-f0-9]{40}", expected), "RESEARCH_COMMIT_SCHEMA")
    need(capture(["git", "rev-parse", "HEAD"], code) == expected, "RESEARCH_COMMIT_PIN")
    need(capture(["git", "branch", "--show-current"], code) == "research/formal-02", "RESEARCH_BRANCH")
    need(not capture(["git", "status", "--porcelain", "--untracked-files=no"], code), "RESEARCH_TRACKED_DIRTY")
    need(subprocess.run(["git","merge-base","--is-ancestor",BASE,expected],cwd=checkout).returncode == 0, "FORMAL01_BASE")
    need(not ROOT.resolve().is_relative_to(checkout), "EVIDENCE_INSIDE_CHECKOUT")
    need(not STATE.is_symlink() and not STATE.resolve().is_relative_to(checkout), "STATE_SCOPE")
    STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / "02.02.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise Blocked("ALREADY_RUNNING")
    out = Path(tempfile.mkdtemp(prefix="SUPEROPT-FORMAL-02-02.", dir=ROOT))
    work = Path(tempfile.mkdtemp(prefix="build-", dir=STATE))
    print("EVIDENCE="+str(out), "\nBUILD_ROOT="+str(work), flush=True)
    shutil.copyfile(__file__, out / "run.py")
    result = dict(experiment="SUPEROPT-FORMAL-02.02", verdict="ABSTAIN_LOCAL_PREPARATION_INCOMPLETE",
                  research_commit=expected, production="HOLD", architecture_changed=False,
                  system_toolchain_changed=False, production_execution="NOT_RUN",
                  formal_machine_code_refinement="NOT_PROVEN", external_model_refinement="NOT_PROVEN",
                  exact_pick_execution="NOT_RUN", build_root=str(work),
                  rattle={"status":"NOT_RUN"}, sail={"status":"NOT_RUN"})
    try:
        runner = Runner(out, work, jobs)
        need(platform.machine() == "x86_64" and platform.system()=="Linux", "UNSUPPORTED_PLATFORM")
        need(shutil.disk_usage(work).free >= 20*1024**3, "DISK_SPACE_LT_20GiB")
        save(out/"environment.json", dict(platform=platform.platform(), jobs=jobs, disk_free=shutil.disk_usage(work).free,
                                         wsl="microsoft" in platform.release().lower(), build_home=str(work/"home")))
        runner.cmd("prior-manifest", ["sha256sum","--strict","-c","SHA256SUMS"], PRIOR, seconds=300)
        result["prior"] = prior_contract()
        need(sha(OLD_LEAN) == OLD_LEAN_SHA, "WORKING_LEAN_PIN")
        result["old_lean_before"] = sha(OLD_LEAN)
        for name, routine in (("rattle", runner.rattle), ("sail", runner.sail)):
            try:
                routine(result[name])
            except Exception as e:
                result[name].update(status="ABSTAIN", reason=str(e))
                print(name.upper()+" ABSTAIN: "+str(e), flush=True)
        result["old_lean_after"] = sha(OLD_LEAN)
        need(result["old_lean_after"] == result["old_lean_before"], "WORKING_LEAN_CHANGED")
        need(capture(["git","rev-parse","HEAD"],code)==expected and
             not capture(["git","status","--porcelain","--untracked-files=no"],code), "RESEARCH_CHANGED")
        if all(result[n]["status"] == "PASS" for n in ("rattle","sail")):
            result.update(verdict="PASS_SCOPED_INDEPENDENT_MODEL_PREPARATION",next_action="SUPEROPT-FORMAL-02.03_EXACT_BYTE_DECODING")
        else:
            result["next_action"]="SUPEROPT-FORMAL-02.02_DIAGNOSTIC"
    except Exception as e:
        result.update(reason=str(e), next_action="SUPEROPT-FORMAL-02.02_DIAGNOSTIC")
    save(out/"result.json",result)
    seal(out)
    if result["verdict"] == "PASS_SCOPED_INDEPENDENT_MODEL_PREPARATION":
        with tempfile.NamedTemporaryFile(mode="w", dir=STATE, prefix=".current-", delete=False) as f:
            json.dump(dict(stage="02.02", evidence=str(out), result_sha256=sha(out/"result.json"),
                           manifest_sha256=sha(out/"SHA256SUMS"), build_root=str(work)),f,indent=2)
            f.write("\n")
        os.replace(f.name, STATE/"current.json")
    print(json.dumps(result, indent=2), flush=True)
    print("FINAL_MANIFEST_VERIFICATION=PASS\nEVIDENCE="+str(out),flush=True)
    return 0 if result["verdict"].startswith("PASS_") else 2

if __name__ == "__main__":
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["02.02"])
    ap.add_argument("--commit",required=True)
    ap.add_argument("--jobs",type=int,choices=[1,2],default=2)
    a=ap.parse_args()
    sys.exit(main(a.commit,a.jobs))
