"""Canaries for the one-time trusted-archive migration."""
import io
from pathlib import Path
import runpy
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
M = runpy.run_path(str(ROOT/"scripts/normalize_legacy_archive.py"))
F = runpy.run_path(str(ROOT/"tests/test_installer_cpu_v0182.py"))
ALIAS, LINKS = M["ALIAS"], M["EXPECTED_LINKS"]


def fixture_archive(path, changed_links=None):
    files = F["base_files"]()
    del files[".venv/bin/python"]
    files["data/"+"x"*180+" file"] = b"preserve all content"
    links = LINKS if changed_links is None else changed_links
    extras = [F["member"]("./.venv/lib/", tarfile.DIRTYPE)]
    extras.extend(F["member"]("./"+name, tarfile.SYMTYPE, target)
                  for name,target in links.items())
    return F["make_archive"](path, files, extras=extras)


def test_exact_alias_only_and_manifest_preserved(tmp_path):
    source = fixture_archive(tmp_path/"original.tar.gz")
    destination = tmp_path/"normalized.tar.gz"
    old_hash = M["digest"](source)
    result = M["_normalize"](source, destination, old_hash)
    assert M["digest"](source) == old_hash
    assert result["members_before"] == result["members_after"] + 1
    assert result["remaining_links"] == {k:v for k,v in LINKS.items() if k != ALIAS}
    assert M["inventory"](destination) == {k:v for k,v in M["inventory"](source).items() if k != ALIAS}
    assert Path(str(destination)+".sha256").read_text() == f'{result["normalized_sha256"]}  {destination.name}\n'


def test_unpinned_input_rejected(tmp_path):
    source = fixture_archive(tmp_path/"original.tar.gz")
    destination = tmp_path/"normalized.tar.gz"
    with pytest.raises(RuntimeError, match="LEGACY_ARCHIVE_HASH_MISMATCH"):
        M["normalize_legacy_archive"](source, destination)
    assert not destination.exists()


@pytest.mark.parametrize("links", [
    {k:v for k,v in LINKS.items() if k != ALIAS},
    LINKS | {ALIAS: "../unexpected"},
    LINKS | {".venv/bin/unexpected": "python3.14"},
])
def test_changed_link_contract_rejected(tmp_path, links):
    source = fixture_archive(tmp_path/"original.tar.gz", links)
    destination = tmp_path/"normalized.tar.gz"
    with pytest.raises(RuntimeError, match="LEGACY_LINK_INVENTORY_MISMATCH"):
        M["_normalize"](source, destination, M["digest"](source))
    assert not destination.exists()


def test_no_overwrite(tmp_path):
    source = fixture_archive(tmp_path/"original.tar.gz")
    destination = tmp_path/"normalized.tar.gz"
    destination.write_bytes(b"keep")
    with pytest.raises(RuntimeError, match="NORMALIZED_DESTINATION_EXISTS"):
        M["_normalize"](source, destination, M["digest"](source))
    assert destination.read_bytes() == b"keep"
