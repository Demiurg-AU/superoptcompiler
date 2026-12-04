import os
import pathlib
import json
import re
import shutil
import hashlib

from verifier.alive_gate import verify_alive

root = pathlib.Path(os.environ["EVIDENCE"])
old = pathlib.Path(os.environ["OLD"])

case = old / "case-00/forward"

source = (case / "source.ll").read_text()
target = (case / "target.ll").read_text()

original_log = (
    case / "alive-tv.log"
).read_text()

(root / "original-error.log").write_text(
    original_log
)

TRIPLE = 'target triple = "x86_64-pc-linux-gnu"'

def remove_triple(ir):

    return re.sub(
        r'(?m)^target triple\s*=\s*"[^"\n]+"\s*$',
        "",
        ir,
    ).strip() + "\n"

def add_triple(ir):

    return (
        TRIPLE + "\n\n"
        + remove_triple(ir)
    )

strategies = [
    (
        "BOTH_EXPLICIT_TRIPLE",
        add_triple(source),
        add_triple(target),
    ),
    (
        "BOTH_DEFAULT_TRIPLE",
        remove_triple(source),
        remove_triple(target),
    ),
]

results = []

selected = None

for name, a, b in strategies:

    forward = verify_alive(
        a, b,
        root / "diagnostic" / name / "forward",
    )

    reverse = verify_alive(
        b, a,
        root / "diagnostic" / name / "reverse",
    )

    item = {
        "strategy": name,
        "forward": forward,
        "reverse": reverse,
    }

    results.append(item)

    print(
        json.dumps(item, indent=2),
        flush=True,
    )

    if (
        forward["verdict"] == "PASS"
        and reverse["verdict"] == "PASS"
    ):
        selected = name
        break

report = {
    "original_error": original_log,
    "strategies": results,
    "selected": selected,
}

(root / "diagnostic.json").write_text(
    json.dumps(report, indent=2)
)

if selected is None:

    print("VERDICT: ABSTAIN_ROOT_CAUSE_UNRESOLVED")

    for path in sorted(
        (root / "diagnostic").rglob("alive-tv.log")
    ):
        print(path)
        print(path.read_text())

    raise SystemExit(3)

# Preserve the original acceptance script.
original = pathlib.Path("scripts/accept_v09.py")

shutil.copy2(
    original,
    root / "accept_v09-original.py",
)

text = original.read_text()

marker = (
    "    result = verify_alive(\n"
    "        source, target, root / name\n"
    "    )"
)

if text.count(marker) != 1:
    raise RuntimeError(
        "ACCEPTANCE_PATCH_ANCHOR_MISMATCH"
    )

replacement = (
    "    original_dir = root / name\n"
    "    original_dir.mkdir("
    "parents=True, exist_ok=True)\n"
    '    (original_dir / "original-source.ll")'
    ".write_text(source)\n"
    '    (original_dir / "original-target.ll")'
    ".write_text(target)\n"
    "    result = verify_alive(\n"
    "        normalize_target(source),\n"
    "        normalize_target(target),\n"
    "        original_dir,\n"
    "    )"
)

text = text.replace(marker, replacement)

anchor = "def check(source, target, name, expected):"

if text.count(anchor) != 1:
    raise RuntimeError(
        "FUNCTION_ANCHOR_MISMATCH"
    )

normalizer = '''
def normalize_target(ir):

    import re

    body = re.sub(
        r'(?m)^target triple\\s*=\\s*"[^"\\n]+"\\s*$',
        "",
        ir,
    ).strip() + "\\n"

'''

if selected == "BOTH_EXPLICIT_TRIPLE":

    normalizer += (
        '    return \'target triple = '
        '"x86_64-pc-linux-gnu"\\n\\n\' + body\n\n'
    )

else:
    normalizer += "    return body\n\n"

text = text.replace(
    anchor,
    normalizer + anchor,
)

text = text.replace(
    '"version": "0.9"',
    '"version": "0.9.2"',
    1,
)

destination = pathlib.Path(
    "scripts/accept_v092.py"
)

destination.write_text(text)

print("TARGET_METADATA_STRATEGY:", selected)
print("BIDIRECTIONAL_DIAGNOSTIC: PASS")
print("ACCEPTANCE_SCRIPT:", destination)

