"""Load exactly the verified bytes, not a subsequently reopened pathname."""
import ctypes
import fcntl
import hashlib
import hmac
import os
import re
import threading

# dlopen may retain mappings after the Python wrapper is collected. Never
# recycle successful snapshot descriptor names during the process lifetime.
_snapshots = {}
_lock = threading.Lock()
# Linux UAPI values; some Python builds omit these names.
F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
REQUIRED_SEALS = (getattr(fcntl, "F_SEAL_SEAL", 1) |
                  getattr(fcntl, "F_SEAL_SHRINK", 2) |
                  getattr(fcntl, "F_SEAL_GROW", 4) |
                  getattr(fcntl, "F_SEAL_WRITE", 8))

def _sha256_stream(stream) -> str:
    """hashlib.file_digest exists from Python 3.11; the CI also runs 3.10 (ubuntu-22.04)."""
    if hasattr(hashlib, "file_digest"):
        return hashlib.file_digest(stream, "sha256").hexdigest()
    h = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        h.update(chunk)
    return h.hexdigest()


def load_verified(path, expected_sha256):
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise RuntimeError("INVALID_NATIVE_DIGEST")
    # Snapshot precedes hashing. Seals prevent writes, truncation and growth,
    # even through another descriptor. No fallback to the original pathname.
    fd = os.memfd_create("superopt-native", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        with open(path, "rb") as source, os.fdopen(os.dup(fd), "wb") as dest:
            while chunk := source.read(1024 * 1024):
                dest.write(chunk)
        fcntl.fcntl(fd, F_ADD_SEALS, REQUIRED_SEALS)
        os.lseek(fd, 0, os.SEEK_SET)
        with os.fdopen(os.dup(fd), "rb") as stream:
            actual = _sha256_stream(stream)
        if not hmac.compare_digest(actual, expected_sha256):
            raise RuntimeError("BACKEND_INTEGRITY_FAILURE")
        with _lock:
            if actual in _snapshots:
                return _snapshots[actual][1]
            library = ctypes.CDLL(f"/proc/self/fd/{fd}")
            # Keep a unique pathname alive for the dynamic loader caching.
            _snapshots[actual] = (fd, library)
            fd = -1
            return library
    finally:
        if fd != -1:
            os.close(fd)
