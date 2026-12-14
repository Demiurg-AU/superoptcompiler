import functools
import os
import re
import shutil
import subprocess

MASK = (1 << 64) - 1

OPS = {
    "add": "bvadd",
    "sub": "bvsub",
    "mul": "bvmul",
    "and": "bvand",
    "or": "bvor",
    "xor": "bvxor",
}

REGISTER = r"%[A-Za-z0-9_]+"
OPERAND = rf"(?:{REGISTER}|-?[0-9]+)"

def translate_ir(ir):
    lines = [
        line.strip()
        for line in ir.splitlines()
        if line.strip()
    ]

    if lines[:2] != [
        "define i64 @superopt(i64 noundef %x) {",
        "entry:",
    ] or lines[-1:] != ["}"]:
        raise ValueError("Unsupported LLVM function")

    values = {"%x": "input_x"}
    definitions = []

    def operand(token):
        if token.startswith("%"):
            if token not in values:
                raise ValueError("Undefined register")
            return values[token]

        value = int(token) & MASK
        return f"(_ bv{value} 64)"

    for index, line in enumerate(lines[2:-1]):
        ret = re.fullmatch(
            rf"ret i64 ({OPERAND})", line
        )

        if ret:
            if index != len(lines[2:-1]) - 1:
                raise ValueError("Unexpected instruction after return")

            expression = operand(ret.group(1))

            for name, body in reversed(definitions):
                expression = (
                    f"(let (({name} {body})) {expression})"
                )

            return expression

        match = re.fullmatch(
            rf"({REGISTER}) = "
            rf"(add|sub|mul|and|or|xor) "
            rf"i64 ({OPERAND}), ({OPERAND})",
            line,
        )

        if not match:
            raise ValueError(
                f"Unsupported instruction: {line}"
            )

        reg, op, a, b = match.groups()

        if reg in values:
            raise ValueError("Duplicate register")

        body = (
            f"({OPS[op]} "
            f"{operand(a)} {operand(b)})"
        )

        name = f"v{len(definitions)}"
        definitions.append((name, body))
        values[reg] = name

    raise ValueError("Missing return")


# --- PORT-02c: Z3 CLI resolver -------------------------------------------------------
# Replaces the hard-coded "/usr/bin/z3". The CLI execution and the interpretation of its
# answer are unchanged; only *which* executable is used is resolved and validated.
# Order: SUPEROPT_Z3 (explicit; if set but invalid -> ABSTAIN, never silently replaced)
#        -> first "z3" on PATH -> legacy /usr/bin/z3.
# A candidate is accepted only if it is executable, reports "Z3 version x.y.z", and
# answers a known-UNSAT and a known-SAT SMT-LIB2 query correctly (a solver that always
# answers "unsat" would otherwise turn every equivalence check into a false PASS).
LEGACY_Z3 = "/usr/bin/z3"
_SELFTEST_UNSAT = "(set-logic QF_BV)(declare-fun x () (_ BitVec 8))(assert (not (= (bvadd x x) (bvmul x #x02))))(check-sat)\n"
_SELFTEST_SAT = "(set-logic QF_BV)(declare-fun x () (_ BitVec 8))(assert (= (bvadd x #x01) #x00))(check-sat)\n"


@functools.lru_cache(maxsize=16)
def _validate_z3(path, mtime_ns):
    """Returns (ok, version_or_reason). Cached per (path, mtime)."""
    try:
        v = subprocess.run([path, "-version"], capture_output=True, text=True, timeout=10)
        m = re.search(r"Z3 version (\d+\.\d+\.\d+)", v.stdout)
        if v.returncode != 0 or not m:
            return False, "Z3_INVALID_VERSION_OUTPUT"
        for query, want in ((_SELFTEST_UNSAT, "unsat"), (_SELFTEST_SAT, "sat")):
            r = subprocess.run([path, "-in", "-T:10"], input=query, capture_output=True, text=True, timeout=15)
            if r.returncode != 0 or r.stdout.strip() != want:
                return False, f"Z3_SELFTEST_FAILED:expected_{want}"
        return True, m.group(1)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"Z3_UNUSABLE:{type(exc).__name__}"


def resolve_z3():
    """{"ok", "path", "version" | "reason", "source"}."""
    explicit = os.environ.get("SUPEROPT_Z3")
    if explicit:
        candidates = [(explicit, "SUPEROPT_Z3")]
    else:
        candidates = []
        found = shutil.which("z3")
        if found:
            candidates.append((found, "PATH"))
        if os.path.exists(LEGACY_Z3) and (not found or os.path.realpath(found) != os.path.realpath(LEGACY_Z3)):
            candidates.append((LEGACY_Z3, "LEGACY_PATH"))
    if not candidates:
        return {"ok": False, "reason": "Z3_NOT_FOUND", "source": None, "path": None}
    last = None
    for path, source in candidates:
        try:
            st = os.stat(path)
        except OSError:
            last = {"ok": False, "reason": "Z3_NOT_FOUND", "source": source, "path": path}
            continue
        if not os.access(path, os.X_OK):
            last = {"ok": False, "reason": "Z3_NOT_EXECUTABLE", "source": source, "path": path}
            continue
        ok, info = _validate_z3(os.path.realpath(path), st.st_mtime_ns)
        if ok:
            return {"ok": True, "path": path, "version": info, "source": source}
        last = {"ok": False, "reason": info, "source": source, "path": path}
    return last


def verify_ir(source, target):
    try:
        a = translate_ir(source)
        b = translate_ir(target)
    except ValueError as exc:
        return {
            "verdict": "ABSTAIN",
            "reason": str(exc),
        }

    smt = (
        "(set-logic QF_BV)\n"
        "(declare-fun input_x () (_ BitVec 64))\n"
        f"(assert (not (= {a} {b})))\n"
        "(check-sat)\n"
    )

    solver = resolve_z3()
    if not solver["ok"]:
        return {
            "verdict": "ABSTAIN",
            "reason": solver["reason"],
            "solver": solver,
        }

    try:
        result = subprocess.run(
            [solver["path"], "-in", "-T:10"],
            input=smt,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "verdict": "ABSTAIN",
            "reason": str(exc),
        }

    answer = result.stdout.strip()

    verdict = "ABSTAIN"

    if result.returncode == 0:
        if answer == "unsat":
            verdict = "PASS"
        elif answer == "sat":
            verdict = "FAIL"

    return {
        "verdict": verdict,
        "solver_output": answer,
        "solver_exit_code": result.returncode,
        "smtlib": smt,
        "solver": solver,
    }
