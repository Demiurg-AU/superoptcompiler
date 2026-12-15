"""A04/A05 canaries; no native code or toolchain needed for these unit tests."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import types

import pytest
from runtime import cpu_contract as cpu

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "packaging/install-superoptc.sh"


def load_installer():
    body = INSTALLER.read_text().split("<<'SUPEROPT_INSTALLER_PY'\n", 1)[1]
    body = body.rsplit("\nSUPEROPT_INSTALLER_PY\n", 1)[0]
    module = types.ModuleType("superopt_installer_test")
    exec(compile(body, str(INSTALLER), "exec"), module.__dict__)
    return module


@pytest.fixture
def installer():
    return load_installer()


def cpuinfo(index=0, vendor="GenuineIntel", family="6", model="141", flags=None):
    flags = cpu.REQUIRED_FLAGS if flags is None else flags
    return (f"processor : {index}\nvendor_id : {vendor}\ncpu family : {family}\n"
            f"model : {model}\nflags : {' '.join(sorted(flags))}\n")


def check(text, **kwargs):
    return cpu.check_cpuinfo(text, **({"machine": "x86_64", "system": "Linux"} | kwargs))


def test_shared_cpu_policy():
    body = INSTALLER.read_text().split("<<'SUPEROPT_INSTALLER_PY'\n", 1)[1]
    assert body.startswith((ROOT/"runtime/cpu_contract.py").read_text())


def test_cpu_supported():
    result = check(cpuinfo() + "\n" + cpuinfo(1), affinity={0, 1})
    assert result["verdict"] == "PASS" and result["logical_cpus_checked"] == 2


@pytest.mark.parametrize("kwargs", [{"machine":"aarch64"}, {"system":"Windows"}])
def test_cpu_platform(kwargs):
    with pytest.raises(RuntimeError, match="UNSUPPORTED_PLATFORM"):
        check(cpuinfo(), **kwargs)


@pytest.mark.parametrize("kwargs", [{"vendor":"AuthenticAMD"}, {"family":"7"}, {"model":"142"}])
def test_cpu_wrong_model(kwargs):
    with pytest.raises(RuntimeError, match="UNSUPPORTED_CPU_MODEL"):
        check(cpuinfo(**kwargs))


@pytest.mark.parametrize("flag", ["avx", "avx2", "avx512f", "avx512_vnni"])
def test_cpu_missing_isa(flag):
    with pytest.raises(RuntimeError, match="MISSING_ISA"):
        check(cpuinfo(flags=cpu.REQUIRED_FLAGS - {flag}))


def test_cpu_one_bad_core():
    with pytest.raises(RuntimeError, match="MISSING_ISA:1"):
        check(cpuinfo() + "\n" + cpuinfo(1, flags=cpu.REQUIRED_FLAGS-{"avx2"}), affinity={0})


@pytest.mark.parametrize("text,marker", [("", "CPUINFO_EMPTY"), ("flags : avx2", "PROCESSOR_ID_MISSING"),
    ("processor: 0\nprocessor: 1", "MALFORMED_CPUINFO"),
    pytest.param(cpuinfo()+"\n"+cpuinfo(), "PROCESSOR_ID_INVALID", id="text3-PROCESSOR_ID_INVALID")])  # C-01 F14-b
def test_cpuinfo_reject(text, marker):
    with pytest.raises(RuntimeError, match=marker):
        check(text)


def test_cpu_affinity():
    with pytest.raises(RuntimeError, match="AFFINITY_CPUINFO_MISMATCH"):
        check(cpuinfo(), affinity={0,1})


def test_cpuinfo_unavailable(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("injected")
    monkeypatch.setattr(cpu.Path, "read_text", fail)
    with pytest.raises(RuntimeError, match="CPUINFO_UNAVAILABLE"):
        cpu.require_cpu()


def digest(data):
    return hashlib.sha256(data).hexdigest()


COMMIT = "a" * 40


def base_files():
    status = json.dumps({"project":"SuperOptCompiler", "architecture":"standalone", "version":"0.17",
                         "production_release":"HOLD", "commit":COMMIT})
    cli = ("#!/bin/sh\ncase \"$1\" in\n--version) echo 'SuperOptCompiler 0.17';;\n"
           "status) echo '"+status+"';;\n*) exit 7;;\nesac\n").encode()
    return {
        "DISTRIBUTION.json": json.dumps({"source_commit":COMMIT}).encode(),
        "superoptc":cli,
        "scripts/environment.sh":b"#!/bin/sh\n",
        "toolchain/alive-tv":b"#!/bin/sh\nexit 0\n",
        ".venv/bin/python":b"#!/bin/sh\nexit 0\n",
    }


def member(name, kind=tarfile.REGTYPE, target="", payload=b""):
    info = tarfile.TarInfo(name)
    info.type, info.linkname, info.size = kind, target, len(payload)
    info.mode = 0o755
    return info, payload


def make_archive(path, files=None, extras=(), manifest=None, fmt=tarfile.GNU_FORMAT):
    files = base_files() if files is None else files
    if manifest is None:
        manifest = "".join(f"{digest(data)}  ./{name}\n" for name,data in sorted(files.items())).encode()
    all_files = dict(files)
    all_files["PACKAGE_SHA256SUMS"] = manifest
    with tarfile.open(path, "w:gz", format=fmt) as tar:
        info, payload = member("./", tarfile.DIRTYPE)
        tar.addfile(info)
        for name, data in all_files.items():
            info, payload = member("./"+name, payload=data)
            tar.addfile(info, io.BytesIO(payload))
        for info, payload in extras:
            tar.addfile(info, io.BytesIO(payload) if info.isreg() else None)
    sidecar(path)
    return path


def sidecar(path, name=None, value=None):
    Path(str(path)+".sha256").write_text(f"{value or digest(path.read_bytes())}  {name or path.name}\n")


def extract(installer, archive, tmp_path):
    root = tmp_path/"payload"
    root.mkdir()
    digests, links = installer.extract_verified(archive, root)
    installer.verify_extracted_tree(root, digests, links)
    return root


def test_gnu_long_name_and_valid_venv_links(installer, tmp_path):
    files = base_files()
    del files[".venv/bin/python"]
    longname = "data/" + "x"*180
    files[longname] = b"long GNU name"
    archive = make_archive(tmp_path/"valid.tar.gz", files, extras=[
        member("./.venv/lib/", tarfile.DIRTYPE),
        member("./.venv/lib64", tarfile.SYMTYPE, "lib"),
        member("./.venv/bin/python", tarfile.SYMTYPE, "/usr/bin/python3"),
        member("./.venv/bin/python3", tarfile.SYMTYPE, "python"),
        member("./.venv/bin/python3.14", tarfile.SYMTYPE, "python"),
    ])
    root = extract(installer, archive, tmp_path)
    assert (root/longname).read_bytes() == b"long GNU name"
    assert (root/".venv/lib64").readlink() == Path("lib")
    assert (root/".venv/bin/python3.14").resolve() == Path("/usr/bin/python3").resolve()


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/../escape", "a//b", "a\\b", "a\nb"])
def test_archive_bad_paths(installer, tmp_path, name):
    archive = make_archive(tmp_path/"bad.tar.gz", extras=[member(name, payload=b"no")])
    with pytest.raises(installer.InstallError, match="UNSAFE_ARCHIVE_PATH"):
        extract(installer, archive, tmp_path)
    assert not (tmp_path/"escape").exists()


def test_duplicate_normalized_path(installer, tmp_path):
    archive = make_archive(tmp_path/"bad.tar.gz", extras=[member("superoptc", payload=b"no")])
    with pytest.raises(installer.InstallError, match="DUPLICATE_ARCHIVE_PATH"):
        extract(installer, archive, tmp_path)


@pytest.mark.parametrize("kind", [tarfile.LNKTYPE, tarfile.FIFOTYPE, tarfile.CHRTYPE, tarfile.BLKTYPE, tarfile.GNUTYPE_SPARSE])
def test_forbidden_member_type(installer, tmp_path, kind):
    archive = make_archive(tmp_path/"bad.tar.gz", extras=[member("bad-member", kind, "superoptc")])
    with pytest.raises(installer.InstallError):
        extract(installer, archive, tmp_path)


@pytest.mark.parametrize("name,target", [("unsafe-link", "/tmp"), (".venv/lib64", "../../tmp"),
    (".venv/bin/python3", "../../toolchain/alive-tv"), (".venv/bin/python3", "/usr/bin/sh")])
def test_forbidden_symlink(installer, tmp_path, name, target):
    archive = make_archive(tmp_path/"bad.tar.gz", extras=[member(name, tarfile.SYMTYPE, target)])
    with pytest.raises(installer.InstallError, match="UNSAFE_SYMLINK"):
        extract(installer, archive, tmp_path)


def test_symlink_parent_rejected(installer, tmp_path):
    archive = make_archive(tmp_path/"bad.tar.gz", extras=[
        member(".venv/bin/python3", tarfile.SYMTYPE, "python"),
        member(".venv/bin/python3/child", payload=b"bad"),
    ])
    with pytest.raises(installer.InstallError, match="NON_DIRECTORY_ARCHIVE_PARENT"):
        extract(installer, archive, tmp_path)


def test_symlink_cycle(installer, tmp_path):
    archive = make_archive(tmp_path/"bad.tar.gz", extras=[
        member(".venv/bin/python3", tarfile.SYMTYPE, "python3.14"),
        member(".venv/bin/python3.14", tarfile.SYMTYPE, "python3"),
    ])
    with pytest.raises(installer.InstallError, match="VENV_SYMLINK_CYCLE"):
        extract(installer, archive, tmp_path)


def test_symlink_missing_target(installer, tmp_path):
    archive = make_archive(tmp_path/"bad.tar.gz", extras=[
        member(".venv/bin/python3", tarfile.SYMTYPE, "python3.14"),
    ])
    with pytest.raises(installer.InstallError, match="VENV_PYTHON_TARGET_MISSING"):
        extract(installer, archive, tmp_path)


def test_pax_rejected(installer, tmp_path):
    files = base_files() | {"data/" + "x"*180: b"pax"}
    archive = make_archive(tmp_path/"pax.tar.gz", files, fmt=tarfile.PAX_FORMAT)
    with pytest.raises(installer.InstallError, match="UNSUPPORTED_ARCHIVE_MEMBER_TYPE"):
        extract(installer, archive, tmp_path)


@pytest.mark.parametrize("manifest", [b"", b"0"*64+b"  ./superoptc\n",
                                      pytest.param(b"0"*64+b"  ./superoptc\n"+b"0"*64+b"  superoptc\n", id="manifest2")])  # C-01 F14-b
def test_bad_internal_manifest(installer, tmp_path, manifest):
    archive = make_archive(tmp_path/"bad.tar.gz", manifest=manifest)
    with pytest.raises(installer.InstallError, match="PACKAGE_MANIFEST_"):
        extract(installer, archive, tmp_path)


def test_missing_internal_manifest(installer, tmp_path):
    archive = tmp_path/"bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info, payload = member("test", payload=b"x")
        tar.addfile(info, io.BytesIO(payload))
    with pytest.raises(installer.InstallError, match="PACKAGE_MANIFEST_MISSING"):
        extract(installer, archive, tmp_path)


@pytest.mark.parametrize("limit,value,marker", [("MAX_FILE_BYTES", 2, "ARCHIVE_FILE_SIZE_LIMIT"),
    ("MAX_MEMBERS", 2, "ARCHIVE_MEMBER_LIMIT"), ("MAX_TAR_BYTES", 1024, "TAR_EXPANSION_LIMIT"),
    ("MAX_MANIFEST", 2, "PACKAGE_MANIFEST_TOO_LARGE")])
def test_archive_limits(installer, tmp_path, monkeypatch, limit, value, marker):
    archive = make_archive(tmp_path/"bad.tar.gz")
    monkeypatch.setattr(installer, limit, value)
    with pytest.raises(installer.InstallError, match=marker):
        extract(installer, archive, tmp_path)


def test_truncated_archive(installer, tmp_path):
    archive = make_archive(tmp_path/"bad.tar.gz")
    archive.write_bytes(archive.read_bytes()[:-12])
    with pytest.raises((installer.InstallError, EOFError, OSError)):
        extract(installer, archive, tmp_path)


def test_wrong_manifest_target(installer, tmp_path):
    archive = make_archive(tmp_path/"bad.tar.gz")
    other = tmp_path/"other.txt"
    other.write_bytes(b"valid other file")
    sidecar(archive, name=other.name, value=digest(other.read_bytes()))
    with pytest.raises(installer.InstallError, match="ARCHIVE_MANIFEST_TARGET_MISMATCH"):
        installer.snapshot_verified_archive(archive, tmp_path/"snapshot")


def test_multiple_manifest_records(installer, tmp_path):
    archive = make_archive(tmp_path/"bad.tar.gz")
    manifest = Path(str(archive)+".sha256")
    manifest.write_text(manifest.read_text()*2)
    with pytest.raises(installer.InstallError, match="INVALID_CHECKSUM_RECORD"):
        installer.snapshot_verified_archive(archive, tmp_path/"snapshot")


def test_wrong_archive_checksum(installer, tmp_path):
    archive = make_archive(tmp_path/"bad.tar.gz")
    sidecar(archive, value="0"*64)
    with pytest.raises(installer.InstallError, match="ARCHIVE_CHECKSUM_FAILED"):
        installer.snapshot_verified_archive(archive, tmp_path/"snapshot")


def test_archive_symlink_rejected(installer, tmp_path):
    archive = make_archive(tmp_path/"good.tar.gz")
    link = tmp_path/"link.tar.gz"
    link.symlink_to(archive)
    sidecar(link)
    with pytest.raises(OSError):
        installer.snapshot_verified_archive(link, tmp_path/"snapshot")


def test_snapshot_is_the_verified_bytes(installer, tmp_path):
    archive = make_archive(tmp_path/"good.tar.gz")
    snapshot = tmp_path/"snapshot"
    expected = digest(archive.read_bytes())
    assert installer.snapshot_verified_archive(archive, snapshot) == expected
    archive.write_bytes(b"replaced")
    assert digest(snapshot.read_bytes()) == expected
    root = extract(installer, snapshot, tmp_path)
    assert (root/"superoptc").is_file()


def test_compressed_size_limit(installer, tmp_path, monkeypatch):
    archive = make_archive(tmp_path/"bad.tar.gz")
    monkeypatch.setattr(installer, "MAX_ARCHIVE", 1)
    with pytest.raises(installer.InstallError, match="INPUT_NOT_REGULAR_OR_TOO_LARGE"):
        installer.snapshot_verified_archive(archive, tmp_path/"snapshot")


def test_valid_install(installer, tmp_path, monkeypatch):
    archive = make_archive(tmp_path/"good.tar.gz")
    monkeypatch.setattr(installer, "install_preflight", lambda: None)
    dest = tmp_path/"installed"
    installer.install(archive, dest)
    assert (dest/"superoptc").is_file()
    assert not list(tmp_path.glob(".superopt-install-*"))


def test_existing_destination(installer, tmp_path):
    dest = tmp_path/"existing"
    dest.mkdir()
    sentinel = dest/"keep"
    sentinel.write_text("preserve")
    with pytest.raises(installer.InstallError, match="INSTALL_DESTINATION_ALREADY_EXISTS"):
        installer.install(tmp_path/"missing", dest)
    assert sentinel.read_text() == "preserve"


def test_dangling_destination_symlink(installer, tmp_path):
    dest = tmp_path/"existing"
    dest.symlink_to(tmp_path/"absent")
    with pytest.raises(installer.InstallError, match="INSTALL_DESTINATION_ALREADY_EXISTS"):
        installer.install(tmp_path/"missing", dest)
    assert dest.is_symlink()


def test_smoke_failure_not_published(installer, tmp_path, monkeypatch):
    files = base_files() | {"superoptc":b"#!/bin/sh\nexit 9\n"}
    archive = make_archive(tmp_path/"bad.tar.gz", files)
    dest = tmp_path/"installed"
    monkeypatch.setattr(installer, "install_preflight", lambda: None)
    with pytest.raises(installer.InstallError, match="INSTALL_SMOKE_FAILED"):
        installer.install(archive, dest)
    assert not dest.exists() and not list(tmp_path.glob(".superopt-install-*"))


def test_smoke_content_mutation_not_published(installer, tmp_path, monkeypatch):
    archive = make_archive(tmp_path/"good.tar.gz")
    dest = tmp_path/"installed"
    monkeypatch.setattr(installer, "install_preflight", lambda: None)
    def mutate(root, home):
        (root/"superoptc").write_text("changed")
    monkeypatch.setattr(installer, "smoke_test", mutate)
    with pytest.raises(installer.InstallError, match="EXTRACTED_TREE_CHANGED"):
        installer.install(archive, dest)
    assert not dest.exists()


def test_publish_race_no_overwrite(installer, tmp_path, monkeypatch):
    archive = make_archive(tmp_path/"good.tar.gz")
    dest = tmp_path/"installed"
    monkeypatch.setattr(installer, "install_preflight", lambda: None)
    def race(root, home):
        dest.mkdir()
        (dest/"keep").write_text("preserve")
    monkeypatch.setattr(installer, "smoke_test", race)
    with pytest.raises(installer.InstallError, match="INSTALL_DESTINATION_ALREADY_EXISTS"):
        installer.install(archive, dest)
    assert (dest/"keep").read_text() == "preserve"
    assert not list(tmp_path.glob(".superopt-install-*"))


def test_cpu_failure_precedes_extraction(installer, tmp_path, monkeypatch):
    def fail():
        raise RuntimeError("CPU_COMPATIBILITY_HOLD:MISSING_ISA")
    monkeypatch.setattr(installer, "require_cpu", fail)
    # Call with a simulated supported Python minor version only in this test.
    monkeypatch.setattr(installer.sys, "version_info", (3,14,0))
    with pytest.raises(RuntimeError, match="CPU_COMPATIBILITY_HOLD"):
        installer.install(tmp_path/"nonexistent", tmp_path/"installed")
    assert not list(tmp_path.glob(".superopt-install-*"))


def test_implicit_tree_limit(installer, tmp_path, monkeypatch):
    archive = make_archive(tmp_path/"bad.tar.gz", extras=[member("a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/file", payload=b"x")])
    monkeypatch.setattr(installer, "MAX_TREE_PATHS", 20)
    with pytest.raises(installer.InstallError, match="ARCHIVE_TREE_LIMIT"):
        extract(installer, archive, tmp_path)


def test_postpublication_failure_rolls_back(installer, tmp_path, monkeypatch):
    archive = make_archive(tmp_path/"good.tar.gz")
    dest = tmp_path/"installed"
    monkeypatch.setattr(installer, "install_preflight", lambda: None)
    smoke = installer.smoke_test
    def fail_after_relocation(root, home):
        if root == dest:
            raise installer.InstallError("INJECTED_RELOCATION_FAILURE")
        smoke(root, home)
    monkeypatch.setattr(installer, "smoke_test", fail_after_relocation)
    with pytest.raises(installer.InstallError, match="POSTPUBLICATION_SMOKE_FAILED_ROLLED_BACK"):
        installer.install(archive, dest)
    assert not dest.exists() and not list(tmp_path.glob(".superopt-install-*"))


def test_gnu_tar_command_compatible(installer, tmp_path):
    import subprocess
    import shutil
    source = tmp_path/"gnu-source"
    source.mkdir()
    files = base_files() | {"data/" + "x"*180 + " name":b"long path with space"}
    for name, data in files.items():
        path = source/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(0o755)
    (source/".venv/lib").mkdir()
    (source/".venv/lib64").symlink_to("lib")
    (source/".venv/bin/python3").symlink_to("python")
    (source/"PACKAGE_SHA256SUMS").write_text("".join(f"{digest(data)}  ./{name}\n" for name,data in sorted(files.items())))
    archive = tmp_path/"gnu.tar.gz"
    with archive.open("wb") as dst:
        subprocess.run(["tar", "--format=gnu", "--sort=name", "--owner=0", "--group=0", "--numeric-owner", "-czf", "-", "-C", str(source), "."], stdout=dst, check=True)
    root = extract(installer, archive, tmp_path)
    assert (root/".venv/lib64").is_symlink()
    assert (root/"data"/("x"*180+" name")).read_bytes() == b"long path with space"
