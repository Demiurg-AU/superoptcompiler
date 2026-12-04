import os
import pathlib
import re
import json

from verifier.alive_gate import verify_alive

root = pathlib.Path(os.environ["EVIDENCE"])

old = pathlib.Path(
    "evidence/core-v091-0HiGbkMp"
)

case = old / "case-00/forward"

source = (case/"source.ll").read_text()
target = (case/"target.ll").read_text()

def strip_triple(ir):
    return re.sub(
        r'(?m)^target triple\s*=\s*"[^"\n]+"\s*$',
        "",
        ir,
    ).strip() + "\n"

def explicit_triple(ir):
    return (
        'target triple = "x86_64-pc-linux-gnu"\n\n'
        + strip_triple(ir)
    )

strategies = {
    "explicit": explicit_triple,
    "default": strip_triple,
}

selected = None

for name, normalize in strategies.items():

    a = normalize(source)
    b = normalize(target)

    forward = verify_alive(
        a, b,
        root/"diagnostic"/name/"forward"
    )

    reverse = verify_alive(
        b, a,
        root/"diagnostic"/name/"reverse"
    )

    print(json.dumps({
        "strategy": name,
        "forward": forward,
        "reverse": reverse,
    }, indent=2))

    if (
        forward["verdict"] == "PASS"
        and reverse["verdict"] == "PASS"
    ):
        selected = name
        break

if selected is None:

    for log in sorted(
        (root/"diagnostic").rglob("alive-tv.log")
    ):
        print(log)
        print(log.read_text())

    raise SystemExit(
        "ABSTAIN_ROOT_CAUSE_UNRESOLVED"
    )

print("SELECTED_STRATEGY:", selected)

original = pathlib.Path(
    "scripts/accept_v09.py"
).read_text()

anchor = (
    "    result = verify_alive(\n"
    "        source, target, root / name\n"
    "    )"
)

if original.count(anchor) != 1:
    raise SystemExit(
        "PATCH_ANCHOR_MISMATCH"
    )

replacement = '''
    original_dir = root / name
    original_dir.mkdir(
        parents=True, exist_ok=True
    )

    (original_dir/"original-source.ll").write_text(source)
    (original_dir/"original-target.ll").write_text(target)

    result = verify_alive(
        normalize_ir(source),
        normalize_ir(target),
        original_dir,
    )'''.lstrip("\n")

normalizer = r'''
def normalize_ir(ir):
    import re

    body = re.sub(
        r'(?m)^target triple\s*=\s*"[^"\n]+"\s*$',
        "",
        ir,
    ).strip() + "\n"

'''

if selected == "explicit":
    normalizer += (
        '    return \'target triple = '
        '"x86_64-pc-linux-gnu"\\n\\n\' + body\n\n'
    )
else:
    normalizer += "    return body\n\n"

text = original.replace(
    anchor, replacement
)

text = text.replace(
    "def check(source, target, name, expected):",
    normalizer
    + "def check(source, target, name, expected):",
    1,
)

text = text.replace(
    '"version": "0.9"',
    '"version": "0.9.3"',
    1,
)

path = pathlib.Path(
    "scripts/accept_v093.py"
)

compile(text, str(path), "exec")

path.write_text(text)

print("IR_METADATA_REPAIR: PASS")
