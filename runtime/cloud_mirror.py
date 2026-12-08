"""Phase 4: Local-First Content-Addressed Cloud Mirror & Remote Cache with Fail-Safe fallback."""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess

DEFAULT_LOCAL_STORE = pathlib.Path("/home/adminwslconfig/SUPEROPT_SAVED_WORK/LATEST/self_learning_experience.jsonl")
DEFAULT_MIRROR_ROOT = pathlib.Path("/home/adminwslconfig/SUPEROPT_CLOUD_MIRROR")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_experience_entry(entry: dict) -> bool:
    recorded_hash = entry.get("entry_sha256")
    if not recorded_hash or entry.get("z3_verdict") != "PASS":
        return False
    clean = {k: v for k, v in entry.items() if k != "entry_sha256"}
    expected = hashlib.sha256(json.dumps(clean, sort_keys=True).encode("utf-8")).hexdigest()
    return recorded_hash == expected


class CloudMirrorClient:
    """Content-addressed mirror supporting local/mounted directories and optional rclone remotes."""

    def __init__(self, target: str | pathlib.Path | None = None):
        raw = target or os.environ.get("SUPEROPT_MIRROR") or str(DEFAULT_MIRROR_ROOT)
        self.raw_target = str(raw)
        self.is_rclone = ":" in self.raw_target and not self.raw_target.startswith("/")
        self.mirror_dir = None if self.is_rclone else pathlib.Path(self.raw_target)

    def _rclone_available(self) -> bool:
        return shutil.which("rclone") is not None

    def put_artifact(self, local_file: str | pathlib.Path, kind: str = "kernel") -> dict:
        src = pathlib.Path(local_file)
        if not src.is_file():
            return {"status": "ERROR", "reason": "SOURCE_NOT_FOUND"}
        digest = sha256_file(src)
        rel_key = f"objects/{kind}/{digest[:2]}/{digest}{src.suffix}"
        try:
            if self.is_rclone:
                if not self._rclone_available():
                    return {"status": "LOCAL_ONLY_FALLBACK", "reason": "RCLONE_NOT_INSTALLED", "sha256": digest}
                subprocess.run(
                    ["rclone", "copyto", str(src), f"{self.raw_target.rstrip('/')}/{rel_key}"],
                    check=True, capture_output=True, text=True, timeout=30,
                )
            else:
                dst = self.mirror_dir / rel_key
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists() or sha256_file(dst) != digest:
                    shutil.copy2(src, dst)
            return {"status": "SYNCED", "sha256": digest, "mirror_key": rel_key}
        except Exception as exc:
            return {"status": "LOCAL_ONLY_FALLBACK", "reason": str(exc), "sha256": digest}

    def fetch_artifact(self, digest: str, dest_file: str | pathlib.Path, kind: str = "kernel", suffix: str = ".so") -> dict:
        dst = pathlib.Path(dest_file)
        rel_key = f"objects/{kind}/{digest[:2]}/{digest}{suffix}"
        try:
            if self.is_rclone:
                if not self._rclone_available():
                    return {"status": "LOCAL_ONLY_FALLBACK", "reason": "RCLONE_NOT_INSTALLED"}
                dst.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["rclone", "copyto", f"{self.raw_target.rstrip('/')}/{rel_key}", str(dst)],
                    check=True, capture_output=True, text=True, timeout=30,
                )
            else:
                src = self.mirror_dir / rel_key
                if not src.is_file():
                    return {"status": "MISS", "reason": "NOT_IN_MIRROR"}
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            actual = sha256_file(dst)
            if actual != digest:
                dst.unlink(missing_ok=True)
                return {"status": "REJECTED", "reason": "SHA256_MISMATCH"}
            return {"status": "HIT", "sha256": actual, "path": str(dst)}
        except Exception as exc:
            return {"status": "LOCAL_ONLY_FALLBACK", "reason": str(exc)}

    def sync_experience(self, local_store: str | pathlib.Path = DEFAULT_LOCAL_STORE) -> dict:
        """Bidirectional content-addressed merge of Z3-verified self-learning JSONL records."""
        local_path = pathlib.Path(local_store)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        merged: dict[str, dict] = {}

        if local_path.is_file():
            for line in local_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if verify_experience_entry(rec):
                        merged[rec["entry_sha256"]] = rec

        try:
            remote_lines: list[str] = []
            if self.is_rclone:
                if not self._rclone_available():
                    return {"status": "LOCAL_ONLY_FALLBACK", "reason": "RCLONE_NOT_INSTALLED", "total_verified_records": len(merged)}
                res = subprocess.run(
                    ["rclone", "cat", f"{self.raw_target.rstrip('/')}/ledger/self_learning_experience.jsonl"],
                    capture_output=True, text=True, timeout=30,
                )
                if res.returncode == 0:
                    remote_lines = res.stdout.splitlines()
            else:
                remote_file = self.mirror_dir / "ledger" / "self_learning_experience.jsonl"
                if remote_file.is_file():
                    remote_lines = remote_file.read_text(encoding="utf-8").splitlines()

            pulled = 0
            for line in remote_lines:
                if line.strip():
                    rec = json.loads(line)
                    if verify_experience_entry(rec) and rec["entry_sha256"] not in merged:
                        merged[rec["entry_sha256"]] = rec
                        pulled += 1

            sorted_records = [merged[k] for k in sorted(merged.keys())]
            serialized = "".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted_records)
            local_path.write_text(serialized, encoding="utf-8")

            if self.is_rclone:
                subprocess.run(
                    ["rclone", "copyto", str(local_path), f"{self.raw_target.rstrip('/')}/ledger/self_learning_experience.jsonl"],
                    check=True, capture_output=True, text=True, timeout=30,
                )
            else:
                remote_file = self.mirror_dir / "ledger" / "self_learning_experience.jsonl"
                remote_file.parent.mkdir(parents=True, exist_ok=True)
                remote_file.write_text(serialized, encoding="utf-8")

            return {
                "status": "SYNCED",
                "mirror": self.raw_target,
                "pulled_verified": pulled,
                "total_verified_records": len(sorted_records),
            }
        except Exception as exc:
            return {
                "status": "LOCAL_ONLY_FALLBACK",
                "reason": str(exc),
                "total_verified_records": len(merged),
            }
