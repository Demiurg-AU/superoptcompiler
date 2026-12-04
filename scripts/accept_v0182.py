"""A04/A05 acceptance: reject the pinned noncanonical legacy archive,
normalize only its known redundant alias, install the normalized fixture,
and exercise CLI canaries. No legacy upgrade or new release package.
"""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import xml.etree.ElementTree as ET

from runtime.cpu_contract import require_cpu

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ["EVIDENCE"]).resolve()
ARCHIVE = Path(os.environ["LEGACY_ARCHIVE"]).resolve()
INSTALL_TEST = Path(os.environ["INSTALL_TEST"]).resolve()
INSTALLER = ROOT/"packaging/install-superoptc.sh"
EXPECTED_ARCHIVE = "c4ff2887f2a4f951763e13e202aa8c90564ca0c5192fb908d431726b8ee4899a"

report = {
    "version":"0.18.2", "A04_A05":"HOLD", "verdict":"HOLD",
    "legacy_archive_sha256":None, "legacy_installation":"NOT_RUN",
    "normalized_installation":"NOT_RUN", "normalized_archive_is_new_release":False, "canaries":[],
    "original_installation":"NOT_TARGETED", "new_distribution":"NOT_BUILT",
    "global_target_110":"NOT_PROVEN", "production_release":"HOLD",
    "source_rebuild":"NOT_PERFORMED", "full_memory_formal_proof":"NOT_IMPLEMENTED",
}


def save():
    (OUT/"report.json").write_text(json.dumps(report, indent=2)+"\n")


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def run_installer(archive, dest):
    result = subprocess.run(["bash", str(INSTALLER), str(archive), str(dest)],
                            cwd=ROOT, capture_output=True, text=True, timeout=600)
    return {"exit_code":result.returncode, "stdout":result.stdout, "stderr":result.stderr}


def check_regression():
    xml = ET.parse(OUT/"regression.xml").getroot()
    cases = xml.findall(".//testcase")
    unit = [x for x in cases if "test_installer_cpu_v0182" in x.get("classname", "")]
    routes = [x for x in cases if "test_cpu_routes_v0182" in x.get("classname", "")]
    migration = [x for x in cases if "test_legacy_archive_v0182" in x.get("classname", "")]
    nonpassing = [x for x in cases if any(x.find(k) is not None for k in ("failure","error","skipped"))]
    report["regression"] = {"total":len(cases), "installer_cpu_tests":len(unit),
                            "route_tests":len(routes), "migration_tests":len(migration),
                            "nonpassing":len(nonpassing)}
    require(len(cases)==295 and len(unit)==64 and len(routes)==12 and len(migration)==6
            and not nonpassing, "REGRESSION_COUNT_OR_VERDICT_MISMATCH")


def main():
    report["cpu_contract"] = require_cpu()
    check_regression()
    with ARCHIVE.open("rb") as stream:
        report["legacy_archive_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    require(report["legacy_archive_sha256"] == EXPECTED_ARCHIVE, "LEGACY_ARCHIVE_HASH_MISMATCH")
    # The original archive is preserved and must still fail the strict allowlist.
    old_dest = INSTALL_TEST/"legacy-must-reject"
    result = run_installer(ARCHIVE, old_dest)
    (OUT/"legacy-installation.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result["stdout"], end="", flush=True)
    print(result["stderr"], end="", flush=True)
    require(result["exit_code"]==3 and "UNSAFE_SYMLINK" in result["stderr"]
            and not os.path.lexists(old_dest)
            and not list(INSTALL_TEST.glob(".superopt-install-*")),
            "ORIGINAL_ARCHIVE_NEGATIVE_GATE_FAILED")
    report["legacy_installation"] = "REJECTED_EXPECTED_UNSAFE_SYMLINK"
    print("ORIGINAL_ARCHIVE_REJECTED_EXPECTED: PASS", flush=True)
    save()

    normalize = runpy.run_path(str(ROOT/"scripts/normalize_legacy_archive.py"))["normalize_legacy_archive"]
    normalized = INSTALL_TEST/"SuperOptCompiler-0.17.1-normalized-acceptance.tar.gz"
    binding = normalize(ARCHIVE, normalized)
    (OUT/"normalized-archive-binding.json").write_text(json.dumps(binding,indent=2)+"\n")
    report["normalization"] = binding
    print("ARCHIVE_NORMALIZATION:", json.dumps(binding), flush=True)
    save()

    # The new positive fixture has the same file bytes, metadata and link graph
    # except for the one removed, previously rejected alias.
    dest = INSTALL_TEST/"normalized-package"
    result = run_installer(normalized, dest)
    (OUT/"normalized-installation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["stdout"],end="",flush=True)
    if result["stderr"]:
        print(result["stderr"],end="",flush=True)
    require(result["exit_code"]==0 and "INSTALLATION: PASS" in result["stdout"]
            and "PREPUBLICATION_SMOKE: PASS" in result["stdout"]
            and "POSTPUBLICATION_SMOKE: PASS" in result["stdout"]
            and (dest/"superoptc").is_file()
            and not os.path.lexists(dest/binding["removed_path"])
            and not list(INSTALL_TEST.glob(".superopt-install-*")),
            "NORMALIZED_INSTALLATION_FAILED")
    report["normalized_installation"] = "PASS"
    report["normalized_installation_directory"] = str(dest)
    save()

    fixtures = runpy.run_path(str(ROOT/"tests/test_installer_cpu_v0182.py"))
    make_archive, sidecar, member = (fixtures[name] for name in ("make_archive","sidecar","member"))
    base_files = fixtures["base_files"]
    tarfile = fixtures["tarfile"]
    test_root = OUT/"cli-canaries"
    test_root.mkdir()

    def reject(name, archive, dest, marker, existing=False):
        result = run_installer(archive, dest)
        matched = result["exit_code"]==3 and marker in result["stderr"]
        matched = matched and (os.path.lexists(dest) if existing else not os.path.lexists(dest))
        require(not list(dest.parent.glob(".superopt-install-*")), "TEMPORARY_INSTALLATION_LEAK")
        item = {"name":name, "expected":marker, "matched":matched, "result":result}
        report["canaries"].append(item)
        save()
        print(name, "PASS" if matched else "FAIL", flush=True)
        require(matched, "CLI_CANARY_FAILED:"+name)

    bad = make_archive(test_root/"wrong-target.tar.gz")
    other = test_root/"other.txt"
    other.write_bytes(b"valid unrelated file")
    sidecar(bad, name=other.name, value=hashlib.sha256(other.read_bytes()).hexdigest())
    reject("manifest_wrong_target", bad, test_root/"must-not-install-1", "ARCHIVE_MANIFEST_TARGET_MISMATCH")

    bad = make_archive(test_root/"wrong-digest.tar.gz")
    sidecar(bad, value="0"*64)
    reject("wrong_archive_digest", bad, test_root/"must-not-install-2", "ARCHIVE_CHECKSUM_FAILED")

    bad = make_archive(test_root/"escape.tar.gz", extras=[member("../escape",payload=b"no")])
    reject("archive_path_escape", bad, test_root/"must-not-install-3", "UNSAFE_ARCHIVE_PATH")
    require(not (test_root/"escape").exists(), "ARCHIVE_ESCAPE_OCCURRED")

    bad = make_archive(test_root/"link.tar.gz", extras=[member("unsafe-link",tarfile.SYMTYPE,"/tmp")])
    reject("archive_external_symlink", bad, test_root/"must-not-install-4", "UNSAFE_SYMLINK")

    existing = test_root/"existing"
    existing.mkdir()
    sentinel = existing/"keep"
    sentinel.write_text("preserve")
    reject("existing_destination", ARCHIVE, existing, "INSTALL_DESTINATION_ALREADY_EXISTS", existing=True)
    require(sentinel.read_text()=="preserve", "EXISTING_DESTINATION_CHANGED")

    bad = make_archive(test_root/"smoke-failure.tar.gz", base_files() | {"superoptc":b"#!/bin/sh\nexit 9\n"})
    reject("failed_staging_smoke", bad, test_root/"must-not-install-6", "INSTALL_SMOKE_FAILED")

    files = base_files()
    files["superoptc"] = files["superoptc"].replace(b"#!/bin/sh\n", b'#!/bin/sh\ncase "$0" in */fail-after-relocation/superoptc) exit 9;; esac\n',1)
    bad = make_archive(test_root/"relocation-failure.tar.gz", files)
    reject("failed_relocation_rollback", bad, test_root/"fail-after-relocation", "POSTPUBLICATION_SMOKE_FAILED_ROLLED_BACK")
    require(len(report["canaries"])==7 and all(x["matched"] for x in report["canaries"]), "CLI_CANARY_GATE_FAILED")
    for path, digest in ((ARCHIVE, EXPECTED_ARCHIVE), (normalized, binding["normalized_sha256"])):
        with path.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest()==digest,
                    "ACCEPTANCE_ARCHIVE_CHANGED")
    report["A04_A05"] = "PASS"
    report["verdict"] = "PASS_CORE_V0182_A04_A05"


try:
    main()
except Exception as exc:
    report["error"] = repr(exc)
    report["verdict"] = "HOLD"
finally:
    save()
    print(json.dumps({key:value for key,value in report.items() if key != "canaries"},indent=2),flush=True)

raise SystemExit(0 if report["verdict"]=="PASS_CORE_V0182_A04_A05" else 3)
