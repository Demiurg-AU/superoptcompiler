"""Normalize generated venv launchers and seal the exact package contents."""
import base64
import csv
import hashlib
import io
import pathlib
import shutil
import sys
from runtime.build_info import digest, verify_assets

root = pathlib.Path.cwd()
venv = root/'.venv'
binpath = venv/'bin'
# Python 3.14 may create an optional Unicode interpreter alias. It is not part
# of the public interface and the installer deliberately rejects it.
alias = binpath/'\U0001d70bthon'
if alias.is_symlink():
    # Delete only this optional alias, never follow or execute its target.
    # The strict installer still validates every remaining symlink.
    print('OPTIONAL_PYTHON_ALIAS_REMOVED:', repr(str(alias.readlink())))
    alias.unlink()
elif alias.exists():
    raise RuntimeError('UNEXPECTED_UNICODE_ALIAS')
# Activation is not used by superoptc. Remove generated scripts with absolute
# build paths, and use relative executable wrappers for Python entry points.
for name in ('activate','activate.csh','activate.fish','Activate.ps1','activate.nu','activate_this.py'):
    p = binpath/name
    if p.is_file() and not p.is_symlink(): p.unlink()
for p in sorted(binpath.iterdir()):
    if p.is_symlink() or not p.is_file(): continue
    raw = p.read_bytes()
    if raw.startswith(b'#!'+str(binpath/'python').encode()):
        _, _, body = raw.partition(b'\n')
    elif raw.startswith(b'#!/bin/sh\n') and str(binpath/'python').encode() in raw[:4096]:
        # distlib's long-shebang form consists of three lines.
        lines = raw.splitlines(keepends=True)
        assert lines[2].strip() == b"' '''", p
        body = b''.join(lines[3:])
    else:
        continue
    header = b'''#!/bin/sh\n''' + b"'''exec' \"$(dirname \"$0\")/python\" \"$0\" \"$@\"\n' '''\n"
    p.write_bytes(header+body)
# Remove build directory from pyvenv.cfg, retaining the actual system interpreter.
cfg = venv/'pyvenv.cfg'
cfg.write_text('\n'.join(line for line in cfg.read_text().splitlines() if not line.startswith('command = '))+'\n')
# Repair wheel RECORD hashes for relocated console scripts. RECORD itself is unhashed.
for record in venv.glob('lib/python*/site-packages/*.dist-info/RECORD'):
    rows = list(csv.reader(record.read_text().splitlines()))
    for row in rows:
        if len(row) != 3: raise RuntimeError('INVALID_RECORD')
        target = (record.parent.parent/row[0]).resolve()
        if target.is_relative_to(binpath.resolve()) and target.is_file() and row[1]:
            data = target.read_bytes()
            row[1] = 'sha256='+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
            row[2] = str(len(data))
    buf = io.StringIO(newline='')
    csv.writer(buf, lineterminator='\n').writerows(rows)
    record.write_text(buf.getvalue())
# Bytecode, caches and test artifacts are not release inputs.
for p in sorted(root.rglob('__pycache__'), reverse=True):
    if p.is_dir() and not p.is_symlink(): shutil.rmtree(p)
for p in (root/'.pytest_cache', root/'.hypothesis'):
    if p.is_dir() and not p.is_symlink(): shutil.rmtree(p)
for p in root.rglob('*.pyc'):
    if p.is_file() and not p.is_symlink(): p.unlink()
verify_assets(root)
manifest = root/'PACKAGE_SHA256SUMS'
assert not manifest.exists()
with manifest.open('w') as stream:
    for p in sorted(root.rglob('*')):
        if p == manifest: continue
        if p.is_symlink(): continue
        if p.is_file():
            rel = './'+p.relative_to(root).as_posix()
            assert '\n' not in rel and '\\' not in rel
            stream.write(digest(p)+'  '+rel+'\n')
print('PACKAGE_CONTENT_SEALED: PASS')
