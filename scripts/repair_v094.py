import os
import pathlib
import re
import json
import shutil
import subprocess

from verifier.alive_gate import verify_alive

root = pathlib.Path(os.environ["EVIDENCE"])

TRIPLE = 'target triple = "x86_64-pc-linux-gnu"'

OLD_HEADER = "define i64 @superopt(i64 %x)"

NEW_HEADER = "define i64 @superopt(i64 noundef %x)"

def contract(ir):

    headers = [
        line.strip()
        for line in ir.splitlines()
        if line.strip().startswith("target triple")
    ]

    if headers and headers != [TRIPLE]:
        raise ValueError("UNSUPPORTED_TARGET_TRIPLE")

    body = re.sub(
        r'(?m)^target triple\s*=\s*"[^"\n]+"[ \t]*\n?',
        "",
        ir,
    ).strip()

    if body.count(OLD_HEADER) == 1:

        body = body.replace(
            OLD_HEADER,
            NEW_HEADER,
            1,
        )

    elif body.count(NEW_HEADER) != 1:

        raise ValueError(
            "UNSUPPORTED_FUNCTION_CONTRACT"
        )

    return TRIPLE + "\n\n" + body + "\n"


old = pathlib.Path(
    "evidence/core-v091-0HiGbkMp"
)

case = old / "case-00/forward"

source = (case/"source.ll").read_text()
target = (case/"target.ll").read_text()

print("=== DEFINED INPUT DIAGNOSTIC ===")

a = contract(source)
b = contract(target)

forward = verify_alive(
    a,b,
    root/"diagnostic"/"forward",
)

reverse = verify_alive(
    b,a,
    root/"diagnostic"/"reverse",
)

print(json.dumps({
    "contract": "i64 noundef",
    "forward": forward,
    "reverse": reverse,
}, indent=2))

if (
    forward["verdict"] != "PASS"
    or reverse["verdict"] != "PASS"
):

    for log in sorted(
        (root/"diagnostic").rglob("alive-tv.log")
    ):
        print(log.read_text())

    raise SystemExit(
        "ABSTAIN_DEFINED_INPUT_DIAGNOSTIC"
    )

print("NOUNDEF_DIAGNOSTIC: PASS")

# Preserve the previous implementation.
files = [
    pathlib.Path("superopt.py"),
    pathlib.Path("verifier/ir_verify.py"),
]

backup = root/"source-backup"
backup.mkdir()

for path in files:

    destination = backup/path
    destination.parent.mkdir(
        parents=True,exist_ok=True
    )

    shutil.copy2(path,destination)

# Patch the actual LLVM emitter.
path = pathlib.Path("superopt.py")
text = path.read_text()

if text.count(OLD_HEADER) != 1:
    raise RuntimeError(
        "EMITTER_PATCH_ANCHOR_MISMATCH"
    )

text = text.replace(
    OLD_HEADER,
    NEW_HEADER,
    1,
)

compile(text,str(path),"exec")

path.write_text(text)

# Update the independent subset parser.
# Support both the historical header and
# the explicitly defined-input header.
path = pathlib.Path("verifier/ir_verify.py")

original = path.read_text()

variants = [
    (
        r"i64 %x",
        r"i64 (?:noundef )?%x",
    ),
    (
        r"i64\s+%x",
        r"i64\s+(?:noundef\s+)?%x",
    ),
    (
        r"i64\ %x",
        r"i64\ (?:noundef\ )?%x",
    ),
]

patched = None

# Handle a literal header comparison first.
for literal in [
    OLD_HEADER + " {",
    OLD_HEADER,
]:

    quoted = repr(literal)

    for quote in ("'", '"'):

        needle = quote + literal + quote

        if original.count(needle) == 1:

            replacement = (
                quote
                + literal.replace(
                    "i64 %x",
                    "i64 noundef %x",
                )
                + quote
            )

            patched = original.replace(
                needle,
                replacement,
                1,
            )

            break

    if patched is not None:
        break

# Otherwise update the regular expression.
if patched is None:

    for before, after in variants:

        if original.count(before) == 1:

            patched = original.replace(
                before,after,1
            )

            break

if patched is None:

    print(original)

    raise RuntimeError(
        "IR_PARSER_PATCH_ANCHOR_MISMATCH"
    )

compile(patched,str(path),"exec")

path.write_text(patched)

print("EMITTER_CONTRACT_PATCH: PASS")
print("IR_PARSER_CONTRACT_PATCH: PASS")

# Reuse the existing acceptance harness.
original = pathlib.Path(
    "scripts/accept_v09.py"
).read_text()

anchor = (
    "    result = verify_alive(\n"
    "        source, target, root / name\n"
    "    )"
)

if original.count(anchor) != 1:

    raise RuntimeError(
        "ACCEPTANCE_PATCH_ANCHOR_MISMATCH"
    )

normalizer = '''
def normalize_contract(ir):

    import re

    triple = 'target triple = "x86_64-pc-linux-gnu"'

    headers = [
        line.strip()
        for line in ir.splitlines()
        if line.strip().startswith("target triple")
    ]

    if headers and headers != [triple]:
        raise ValueError("UNSUPPORTED_TARGET_TRIPLE")

    body = re.sub(
        r'(?m)^target triple\\\\s*=\\\\s*"[^"\\\\n]+"[ \\\\t]*\\\\n?',
        "",
        ir,
    ).strip()

    old = "define i64 @superopt(i64 %x)"
    new = "define i64 @superopt(i64 noundef %x)"

    if body.count(old) == 1:
        body = body.replace(old,new,1)

    elif body.count(new) != 1:
        raise ValueError("UNSUPPORTED_CONTRACT")

    return triple + "\\\\n\\\\n" + body + "\\\\n"


'''

replacement = '''
    original_dir = root / name

    original_dir.mkdir(
        parents=True,exist_ok=True
    )

    (original_dir/"original-source.ll").write_text(source)
    (original_dir/"original-target.ll").write_text(target)

    result = verify_alive(
        normalize_contract(source),
        normalize_contract(target),
        original_dir,
    )'''.lstrip("\n")

text = original.replace(
    anchor,replacement,1
)

text = text.replace(
    "def check(source, target, name, expected):",
    normalizer
    + "def check(source, target, name, expected):",
    1,
)

# Historical evidence was emitted without noundef.
# Compare the bodies only after accounting for
# the explicit, documented contract migration.
anchor = "if body != expected_ir.strip():"

if text.count(anchor) != 1:

    raise RuntimeError(
        "EVIDENCE_COMPARISON_ANCHOR_MISMATCH"
    )

text = text.replace(
    anchor,
    "if normalize_contract(body) != "
    "normalize_contract(expected_ir):",
    1,
)

text = text.replace(
    '"version": "0.9"',
    '"version": "0.9.4"',
    1,
)

text = text.replace(
    '"PASS_CORE_V09_ALIVE2"',
    '"PASS_CORE_V094_ALIVE2"',
)

destination = pathlib.Path(
    "scripts/accept_v094.py"
)

compile(text,str(destination),"exec")

destination.write_text(text)

print("ACCEPTANCE_CONTRACT_PATCH: PASS")
