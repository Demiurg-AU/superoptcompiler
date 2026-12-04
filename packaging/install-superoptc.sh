#!/usr/bin/env bash
set -euo pipefail
# Standalone installer for a locally trusted package. SHA-256 is not a signature.
exec /usr/bin/python3 -I - "$@" <<'SUPEROPT_INSTALLER_PY'
"""Fail-closed CPU profile for the tested Tiger Lake native artifacts.

This is a deliberately narrow Linux/x86-64 deployment contract, not a proof of
arbitrary ELF compatibility. The host/VM must keep the reported CPU features
stable while native code is running. No environment-variable bypass exists.
"""
import os
import platform
from pathlib import Path

CPU_PROFILE = "linux-x86_64-intel-family6-model141-tigerlake"
# Linux flag spellings, selected from the recorded i7-11800H profile. Require
# vector state exposed by the kernel, including the AVX-512 feature families.
REQUIRED_FLAGS = frozenset("""
fpu cmov cx8 cx16 mmx fxsr sse sse2 pni ssse3 sse4_1 sse4_2
pclmulqdq popcnt movbe aes xsave avx fma f16c rdrand abm bmi1 avx2 bmi2
avx512f avx512dq avx512cd avx512bw avx512vl avx512ifma avx512vbmi
avx512_vbmi2 avx512_vnni avx512_bitalg avx512_vpopcntdq avx512_vp2intersect
rdseed adx sha_ni gfni vaes vpclmulqdq clflushopt clwb xsaveopt xsavec
xsaves fsgsbase rdpid movdiri movdir64b
""".split())


def _cpu_hold(reason):
    raise RuntimeError("CPU_COMPATIBILITY_HOLD:" + reason)


def check_cpuinfo(text, *, machine, system, affinity=None):
    if system != "Linux" or machine != "x86_64":
        _cpu_hold("UNSUPPORTED_PLATFORM")
    records = []
    for block in text.strip().split("\n\n"):
        fields = {}
        for line in block.splitlines():
            if not line.strip():
                continue
            key, sep, value = line.partition(":")
            if not sep or key.strip() in fields:
                _cpu_hold("MALFORMED_CPUINFO")
            fields[key.strip()] = value.strip()
        if fields:
            records.append(fields)
    if not records:
        _cpu_hold("CPUINFO_EMPTY")
    seen = set()
    for fields in records:
        try:
            index = int(fields["processor"])
        except (KeyError, ValueError):
            _cpu_hold("PROCESSOR_ID_MISSING")
        if index < 0 or index in seen:
            _cpu_hold("PROCESSOR_ID_INVALID")
        seen.add(index)
        if (fields.get("vendor_id"), fields.get("cpu family"), fields.get("model")) != (
            "GenuineIntel", "6", "141"
        ):
            _cpu_hold(f"UNSUPPORTED_CPU_MODEL:{index}")
        missing = REQUIRED_FLAGS - set(fields.get("flags", "").split())
        if missing:
            _cpu_hold(f"MISSING_ISA:{index}:" + ",".join(sorted(missing)))
    if affinity is not None and (not affinity or not set(affinity) <= seen):
        _cpu_hold("AFFINITY_CPUINFO_MISMATCH")
    return {"verdict": "PASS", "profile": CPU_PROFILE,
            "logical_cpus_checked": len(seen), "required_flags": sorted(REQUIRED_FLAGS)}


def require_cpu():
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        affinity = os.sched_getaffinity(0)
    except (OSError, UnicodeError, AttributeError) as exc:
        _cpu_hold("CPUINFO_UNAVAILABLE:" + type(exc).__name__)
    return check_cpuinfo(text, machine=platform.machine(), system=platform.system(),
                         affinity=affinity)

# Installer implementation. CPU policy above is identical to runtime/cpu_contract.py.
import ctypes
import errno
import gzip
import hashlib
import json
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from contextlib import contextmanager

MAX_ARCHIVE = 1024**3
MAX_TAR_BYTES = 2 * 1024**3
MAX_FILE_BYTES = 512 * 1024**2
MAX_MEMBERS = 200_000
MAX_TREE_PATHS = 250_000
MAX_MANIFEST = 32 * 1024**2
CHUNK = 1024**2
BLOCK = 512
MANIFEST = "PACKAGE_SHA256SUMS"
PYTHON_NAMES = frozenset(("python", "python3", "python3.14"))
PYTHON_LINKS = frozenset(".venv/bin/" + name for name in PYTHON_NAMES)


class InstallError(RuntimeError):
    pass


def reject(reason):
    raise InstallError(reason)


@contextmanager
def regular_input(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            reject("INPUT_NOT_REGULAR_OR_TOO_LARGE")
        yield stream


def manifest_entry(line):
    match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
    if not match:
        reject("INVALID_CHECKSUM_RECORD")
    return match.group(1), match.group(2)


def snapshot_verified_archive(archive, snapshot):
    # The verified byte stream is copied into a private directory; extraction
    # never reopens the original path. A sidecar is not an authenticity proof.
    sidecar = Path(str(archive) + ".sha256")
    with regular_input(sidecar, 4096) as stream:
        data = stream.read(4097)
    if len(data) > 4096:
        reject("ARCHIVE_MANIFEST_TOO_LARGE")
    try:
        line = data.decode("utf-8").removesuffix("\n")
    except UnicodeError:
        reject("INVALID_ARCHIVE_MANIFEST")
    digest, filename = manifest_entry(line)
    if filename != archive.name or "\r" in filename or "\n" in filename:
        reject("ARCHIVE_MANIFEST_TARGET_MISMATCH")
    h = hashlib.sha256()
    total = 0
    with regular_input(archive, MAX_ARCHIVE) as src, snapshot.open("xb") as dst:
        while block := src.read(CHUNK):
            total += len(block)
            if total > MAX_ARCHIVE:
                reject("ARCHIVE_SIZE_LIMIT")
            h.update(block)
            dst.write(block)
    if h.hexdigest() != digest:
        reject("ARCHIVE_CHECKSUM_FAILED")
    return digest


def clean_name(name, directory=False):
    if directory:
        name = name.removesuffix("/")
    if name == "." and directory:
        return "."
    if name.startswith("./"):
        name = name[2:]
    if (not name or name.startswith("/") or "\\" in name
            or any(ord(c) < 32 or ord(c) == 127 for c in name)):
        reject("UNSAFE_ARCHIVE_PATH")
    parts = name.split("/")
    if (any(p in ("", ".", "..") for p in parts)
            or len(parts) > 128 or len(name.encode("utf-8")) > 4096
            or any(len(p.encode("utf-8")) > 255 for p in parts)):
        reject("UNSAFE_ARCHIVE_PATH")
    return name


class BoundedTarStream:
    def __init__(self, stream):
        self.stream = stream
        self.total = 0

    def read(self, size, exact=True):
        if size < 0 or size > CHUNK or self.total + size > MAX_TAR_BYTES:
            reject("TAR_EXPANSION_LIMIT")
        block = self.stream.read(size)
        self.total += len(block)
        if exact and len(block) != size:
            reject("TRUNCATED_TAR")
        return block

    def padding(self, size):
        remaining = (-size) % BLOCK
        if remaining and any(self.read(remaining)):
            reject("NONZERO_TAR_PADDING")


def validate_link(name, target):
    if name == ".venv/lib64" and target == "lib":
        return
    if name not in PYTHON_LINKS:
        reject("UNSAFE_SYMLINK")
    if target in PYTHON_NAMES:
        return
    # Only the system interpreter may be referenced by an absolute link.
    # Its ABI is checked by install_preflight; arbitrary external paths fail.
    if target in ("/usr/bin/python3", "/usr/bin/python3.14"):
        try:
            if Path(target).resolve(strict=True) == Path("/usr/bin/python3").resolve(strict=True):
                return
        except OSError:
            pass
    reject("UNSAFE_SYMLINK_TARGET")


def verify_link_graph(root, links, entries):
    for name in links:
        if name == ".venv/lib64":
            if not (root / ".venv/lib").is_dir():
                reject("VENV_LIB_TARGET_MISSING")
            continue
        seen = set()
        current = name
        while current in links:
            if current in seen:
                reject("VENV_SYMLINK_CYCLE")
            seen.add(current)
            target = links[current]
            if target.startswith("/"):
                break  # already validated against the system interpreter
            current = ".venv/bin/" + target
        else:
            if entries.get(current) != "file" or not os.access(root/current, os.X_OK):
                reject("VENV_PYTHON_TARGET_MISSING")


def verify_content_manifest(root, digests):
    if MANIFEST not in digests:
        reject("PACKAGE_MANIFEST_MISSING")
    manifest = root / MANIFEST
    if manifest.stat().st_size > MAX_MANIFEST:
        reject("PACKAGE_MANIFEST_TOO_LARGE")
    expected = {}
    with manifest.open(encoding="utf-8", newline="") as stream:
        for line in stream:
            digest, name = manifest_entry(line.removesuffix("\n"))
            name = clean_name(name)
            if name == MANIFEST or name in expected:
                reject("PACKAGE_MANIFEST_DUPLICATE_OR_SELF_REFERENCE")
            expected[name] = digest
            if len(expected) > MAX_MEMBERS:
                reject("PACKAGE_MANIFEST_RECORD_LIMIT")
    actual = {name: digest for name, digest in digests.items() if name != MANIFEST}
    if expected != actual:
        reject("PACKAGE_MANIFEST_CONTENT_MISMATCH")


def extract_verified(snapshot, root):
    """Strict GNU/ustar subset; no generic tar extraction or link following."""
    entries, digests, links = {}, {}, {}
    implicit_dirs = set()
    extensions = {}
    count = 0
    with gzip.open(snapshot, "rb") as compressed:
        stream = BoundedTarStream(compressed)
        while True:
            header = stream.read(BLOCK)
            if not any(header):
                if extensions or any(stream.read(BLOCK)):
                    reject("INVALID_TAR_END")
                # Consume the gzip trailer, validate CRC and reject appended data.
                while tail := stream.read(CHUNK, exact=False):
                    if any(tail):
                        reject("TRAILING_TAR_DATA")
                break
            count += 1
            if count > MAX_MEMBERS:
                reject("ARCHIVE_MEMBER_LIMIT")
            try:
                info = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
            except (tarfile.HeaderError, UnicodeError, ValueError) as exc:
                raise InstallError("INVALID_TAR_HEADER") from exc
            size = info.size
            if size < 0 or size > MAX_FILE_BYTES:
                reject("ARCHIVE_FILE_SIZE_LIMIT")
            if info.type in (tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK):
                if info.type in extensions or not 1 <= size <= 4097:
                    reject("INVALID_GNU_EXTENSION")
                payload = stream.read(size)
                stream.padding(size)
                if not payload.endswith(b"\0") or b"\0" in payload[:-1]:
                    reject("INVALID_GNU_EXTENSION")
                extensions[info.type] = payload[:-1].decode("utf-8", "strict")
                continue
            if info.type not in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE, tarfile.SYMTYPE):
                reject("UNSUPPORTED_ARCHIVE_MEMBER_TYPE")
            name = clean_name(extensions.pop(tarfile.GNUTYPE_LONGNAME, info.name), info.isdir())
            target = extensions.pop(tarfile.GNUTYPE_LONGLINK, info.linkname)
            if extensions:
                reject("UNEXPECTED_GNU_EXTENSION")
            if name in entries:
                reject("DUPLICATE_ARCHIVE_PATH")
            if name == ".":
                if not info.isdir() or size:
                    reject("INVALID_ARCHIVE_ROOT")
                entries[name] = "dir"
                continue
            parts = name.split("/")
            parents = ["/".join(parts[:i]) for i in range(1, len(parts))]
            if any(parent in entries and entries[parent] != "dir" for parent in parents):
                reject("NON_DIRECTORY_ARCHIVE_PARENT")
            implicit_dirs.update(parents)
            if len(implicit_dirs) + len(entries) + 1 > MAX_TREE_PATHS:
                reject("ARCHIVE_TREE_LIMIT")
            if name in implicit_dirs and not info.isdir():
                reject("ARCHIVE_PARENT_TYPE_CONFLICT")
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if info.isdir():
                if size:
                    reject("DIRECTORY_WITH_PAYLOAD")
                dest.mkdir(exist_ok=True, mode=0o700)
                entries[name] = "dir"
            elif info.issym():
                if size or dest.exists():
                    reject("INVALID_SYMLINK_MEMBER")
                validate_link(name, target)
                links[name] = target
                entries[name] = "link"
            else:
                if name == MANIFEST and size > MAX_MANIFEST:
                    reject("PACKAGE_MANIFEST_TOO_LARGE")
                h = hashlib.sha256()
                remaining = size
                with dest.open("xb") as dst:
                    while remaining:
                        block = stream.read(min(CHUNK, remaining))
                        dst.write(block)
                        h.update(block)
                        remaining -= len(block)
                dest.chmod(0o700 if info.mode & 0o111 else 0o600)
                stream.padding(size)
                entries[name] = "file"
                digests[name] = h.hexdigest()
    # Validate all names and contents before creating any symbolic link.
    verify_content_manifest(root, digests)
    verify_link_graph(root, links, entries)
    for name, target in links.items():
        (root/name).symlink_to(target)
    return digests, links


def verify_extracted_tree(root, digests, links):
    observed_files, observed_links = {}, {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        base = Path(directory)
        for name in dirs + files:
            path = base/name
            relative = path.relative_to(root).as_posix()
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                observed_links[relative] = os.readlink(path)
                if name in dirs:
                    dirs.remove(name)
            elif stat.S_ISREG(mode):
                with path.open("rb") as stream:
                    observed_files[relative] = hashlib.file_digest(stream, "sha256").hexdigest()
            elif not stat.S_ISDIR(mode):
                reject("UNEXPECTED_SPECIAL_FILE")
    if observed_files != digests or observed_links != links:
        reject("EXTRACTED_TREE_CHANGED")


def install_preflight():
    if sys.version_info[:2] != (3, 14):
        reject("PYTHON_3_14_REQUIRED")
    witness = require_cpu()
    for tool in ("clang-22", "opt-22", "llc-22", "llvm-mca-22", "llvm-objdump-22",
                 "mlir-opt-22", "mlir-translate-22", "z3"):
        if shutil.which(tool, path="/usr/bin:/bin") is None:
            reject("MISSING_DEPENDENCY:" + tool)
    print("CPU_COMPATIBILITY: PASS", witness["profile"], flush=True)


def smoke_test(root, home):
    for relative in ("DISTRIBUTION.json", "superoptc", "scripts/environment.sh"):
        if not (root/relative).is_file() or (root/relative).is_symlink():
            reject("REQUIRED_PACKAGE_FILE_MISSING:" + relative)
    for relative in ("superoptc", ".venv/bin/python", "toolchain/alive-tv"):
        if not os.access(root/relative, os.X_OK):
            reject("REQUIRED_EXECUTABLE_MISSING:" + relative)
    provenance = json.loads((root/"DISTRIBUTION.json").read_text(encoding="utf-8"))
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "LANG": "C.UTF-8",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
    def run(option):
        result = subprocess.run([str(root/"superoptc"), option], cwd=home, env=env,
                                capture_output=True, text=True, timeout=60)
        if result.returncode:
            reject("INSTALL_SMOKE_FAILED:" + option + ":" + result.stderr[-2048:])
        return result.stdout.strip()
    version = run("--version")
    status = json.loads(run("status"))
    if (status.get("project") != "SuperOptCompiler" or status.get("architecture") != "standalone"
            or status.get("production_release") != "HOLD"
            or not re.fullmatch(r"[0-9a-f]{40}", str(provenance.get("source_commit")))
            or status.get("commit") != provenance.get("source_commit")
            or version != "SuperOptCompiler " + str(status.get("version"))):
        reject("INSTALL_SMOKE_PROVENANCE_MISMATCH")
    print(version, flush=True)
    print(json.dumps(status, sort_keys=True), flush=True)


def publish_no_replace(source, destination):
    # Linux atomic rename with RENAME_NOREPLACE; no check-then-overwrite fallback.
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        reject("ATOMIC_NOREPLACE_UNAVAILABLE")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        error = ctypes.get_errno()
        if error == errno.EEXIST:
            reject("INSTALL_DESTINATION_ALREADY_EXISTS")
        raise OSError(error, os.strerror(error))


def install(archive, destination):
    archive = Path(os.path.abspath(archive))
    destination = Path(os.path.abspath(destination))
    if os.path.lexists(destination):
        reject("INSTALL_DESTINATION_ALREADY_EXISTS")
    install_preflight()
    destination.parent.mkdir(parents=True, exist_ok=True)
    parent = destination.parent.resolve(strict=True)
    destination = parent / destination.name
    with tempfile.TemporaryDirectory(prefix=".superopt-install-", dir=parent) as work:
        work = Path(work)
        snapshot = work/"archive.tar.gz"
        stage = work/"payload"
        home = work/"smoke-home"
        stage.mkdir(mode=0o700)
        home.mkdir(mode=0o700)
        digest = snapshot_verified_archive(archive, snapshot)
        print("ARCHIVE_INTEGRITY: PASS", digest, flush=True)
        digests, links = extract_verified(snapshot, stage)
        verify_extracted_tree(stage, digests, links)
        print("PACKAGE_CONTENT_INTEGRITY: PASS", flush=True)
        smoke_test(stage, home)
        verify_extracted_tree(stage, digests, links)
        print("PREPUBLICATION_SMOKE: PASS", flush=True)
        identity = stage.stat()
        publish_no_replace(stage, destination)
        try:
            # A package can pass staging smoke but fail after relocation.
            smoke_test(destination, home)
            verify_extracted_tree(destination, digests, links)
            print("POSTPUBLICATION_SMOKE: PASS", flush=True)
        except BaseException as exc:
            try:
                current = destination.lstat()
                if (current.st_dev, current.st_ino) != (identity.st_dev, identity.st_ino):
                    reject("POSTPUBLICATION_ROLLBACK_REFUSED_IDENTITY_CHANGED")
                publish_no_replace(destination, stage)
            except BaseException as rollback:
                raise InstallError("POSTPUBLICATION_ROLLBACK_FAILED:" + str(rollback)) from exc
            raise InstallError("POSTPUBLICATION_SMOKE_FAILED_ROLLED_BACK:" + str(exc)) from exc
    print("INSTALLATION: PASS", flush=True)
    print("INSTALLED_AT:", destination, flush=True)


def main():
    if len(sys.argv) != 3:
        print("Usage: install-superoptc.sh ARCHIVE INSTALL_DIRECTORY", file=sys.stderr)
        return 2
    try:
        install(sys.argv[1], sys.argv[2])
    except Exception as exc:
        print("INSTALLATION: HOLD", str(exc), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
SUPEROPT_INSTALLER_PY
