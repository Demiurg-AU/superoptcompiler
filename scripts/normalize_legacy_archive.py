"""One-time migration of the known v0.17.1 archive, not a generic tar sanitizer.

The original remains a negative fixture for the hardened installer. This tool
only removes the exact Python alias from a byte-pinned trusted input. It never
extracts or executes the archive and never changes the installer allowlist.
"""
import hashlib
import os
from pathlib import Path
import stat
import tarfile
import tempfile

LEGACY_SHA256 = "c4ff2887f2a4f951763e13e202aa8c90564ca0c5192fb908d431726b8ee4899a"
ALIAS = ".venv/bin/\U0001d70bthon"
EXPECTED_LINKS = {
    ".venv/bin/python": "python3.14",
    ".venv/bin/python3": "python3.14",
    ".venv/bin/python3.14": "/usr/bin/python3.14",
    ".venv/lib64": "lib",
    ALIAS: "python3.14",
}
LIMIT = 1024**3
BLOCK = 1024**2


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(path):
    records = {}
    with tarfile.open(path, "r|gz", encoding="utf-8", errors="strict") as tar:
        for member in tar:
            name = member.name.removeprefix("./").removesuffix("/")
            require(name not in records, "DUPLICATE_ARCHIVE_ENTRY:" + name)
            require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE,
                    tarfile.DIRTYPE, tarfile.SYMTYPE), "UNSUPPORTED_ARCHIVE_ENTRY:" + name)
            record = {
                "type": member.type.hex(), "size": member.size,
                "mode": member.mode, "uid": member.uid, "gid": member.gid,
                "uname": member.uname, "gname": member.gname,
                "mtime": member.mtime, "link": member.linkname,
            }
            if member.isreg():
                h = hashlib.sha256()
                total = 0
                with tar.extractfile(member) as stream:
                    while block := stream.read(BLOCK):
                        h.update(block)
                        total += len(block)
                require(total == member.size, "TRUNCATED_MEMBER:" + name)
                record["sha256"] = h.hexdigest()
            records[name] = record
    return records


def _normalize(source, destination, expected_sha256):
    """Private implementation; only the public pinned entry point is used in acceptance."""
    source, destination = Path(source), Path(destination)
    sidecar = Path(str(destination) + ".sha256")
    require(not os.path.lexists(destination) and not os.path.lexists(sidecar),
            "NORMALIZED_DESTINATION_EXISTS")
    with tempfile.TemporaryDirectory(prefix=".normalize-v0171-", dir=destination.parent) as temp:
        work = Path(temp)
        snapshot, rewritten = work/"original.tar.gz", work/"normalized.tar.gz"
        h = hashlib.sha256()
        total = 0
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as src, snapshot.open("xb") as dst:
            info = os.fstat(src.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_size <= LIMIT,
                    "LEGACY_INPUT_NOT_REGULAR_OR_TOO_LARGE")
            while block := src.read(BLOCK):
                total += len(block)
                require(total <= LIMIT, "LEGACY_ARCHIVE_SIZE_LIMIT")
                h.update(block)
                dst.write(block)
        require(h.hexdigest() == expected_sha256, "LEGACY_ARCHIVE_HASH_MISMATCH")
        before = inventory(snapshot)
        links = {name: entry["link"] for name, entry in before.items()
                 if entry["type"] == tarfile.SYMTYPE.hex()}
        require(links == EXPECTED_LINKS, "LEGACY_LINK_INVENTORY_MISMATCH")
        require(before[ALIAS]["size"] == 0, "ALIAS_HAS_PAYLOAD")
        require(not any(name.startswith(ALIAS + "/") for name in before), "ALIAS_HAS_DESCENDANTS")
        require("PACKAGE_SHA256SUMS" in before and "sha256" in before["PACKAGE_SHA256SUMS"],
                "PACKAGE_MANIFEST_MISSING")
        removed = 0
        with tarfile.open(snapshot, "r|gz", encoding="utf-8", errors="strict") as src:
            with tarfile.open(rewritten, "x:gz", format=tarfile.GNU_FORMAT,
                              encoding="utf-8", errors="strict") as dst:
                for member in src:
                    name = member.name.removeprefix("./").removesuffix("/")
                    if name == ALIAS:
                        require(member.issym() and member.linkname == "python3.14" and member.size == 0,
                                "ALIAS_CONTRACT_MISMATCH")
                        removed += 1
                        continue
                    if member.isreg():
                        with src.extractfile(member) as stream:
                            dst.addfile(member, stream)
                    else:
                        dst.addfile(member)
        require(removed == 1, "ALIAS_REMOVAL_COUNT_MISMATCH")
        after = inventory(rewritten)
        expected = dict(before)
        del expected[ALIAS]
        require(after == expected, "NORMALIZED_INVENTORY_MISMATCH")
        new_sha = digest(rewritten)
        require(digest(source) == expected_sha256, "ORIGINAL_ARCHIVE_CHANGED")
        # No overwrite; publish only after verifying all remaining records.
        os.link(rewritten, destination)
        try:
            with sidecar.open("x", encoding="utf-8") as stream:
                stream.write(f"{new_sha}  {destination.name}\n")
        except BaseException:
            destination.unlink()
            raise
    return {
        "original_archive": str(source), "original_sha256": expected_sha256,
        "normalized_archive": str(destination), "normalized_sha256": new_sha,
        "removed_path": ALIAS, "removed_target": EXPECTED_LINKS[ALIAS],
        "members_before": len(before), "members_after": len(after),
        "regular_files_unchanged": sum("sha256" in entry for entry in after.values()),
        "internal_manifest_sha256": after["PACKAGE_SHA256SUMS"]["sha256"],
        "remaining_links": {name: entry["link"] for name, entry in after.items()
                            if entry["type"] == tarfile.SYMTYPE.hex()},
        "inventory_equivalence_except_removed_alias": "PASS",
        "original_archive_preserved": True,
    }


def normalize_legacy_archive(source, destination):
    return _normalize(source, destination, LEGACY_SHA256)
