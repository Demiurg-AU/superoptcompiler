"""C-04: run every universal-kernel op under AddressSanitizer + UndefinedBehaviorSanitizer.

Each kernel is called from a standalone C driver whose buffers are malloc'ed with EXACTLY the element count the
kernel may touch (no slack), so any out-of-bounds read or write is reported. Usage:
  python3 scripts/portability/sanitize_kernels.py OUT.json"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime.hw.contracts import Contract  # noqa: E402
from runtime.universal_kernel import ComputeKernelSpec, emit_portable_c_kernel  # noqa: E402

SIZES = (0, 1, 7, 8, 9, 63, 64, 65, 130)
SAN = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-g", "-O2"]
SIG = {  # op -> (input buffers with their element counts as C expressions, out count, call args)
    "elementwise_add": (["a:n", "b:n"], "n", "a, b, out, n"),
    "elementwise_mul": (["a:n", "b:n"], "n", "a, b, out, n"),
    "fma": (["a:n", "b:n", "c:n"], "n", "a, b, c, out, n"),
    "dot_product": (["a:n", "b:n"], "1", "a, b, out, n"),
    "silu": (["a:n"], "n", "a, out, n"),
    "fused_swiglu": (["a:n", "b:n"], "n", "a, b, out, n"),
    "rmsnorm": (["a:n", "b:n"], "n", "a, b, out, n"),
    "rope": (["a:n", "b:n/2", "c:n/2"], "n", "a, b, c, out, n"),
    "softmax": (["a:n"], "n", "a, out, n"),
}


def driver(op: str, ct: str, n: int, sym: str) -> str:
    ins, outc, call = SIG[op]
    lines = ["#include <stdlib.h>", "#include <stddef.h>", "#include <stdint.h>",
             f"void {sym}();", "int main(void){", f"  size_t n = {n};"]
    for spec in ins:
        name, cnt = spec.split(":")
        lines.append(f"  {ct} *{name} = malloc(sizeof({ct}) * ({cnt}));")
        lines.append(f"  for (size_t i = 0; i < ({cnt}); ++i) {name}[i] = ({ct})((i % 7) + 1) / ({ct})4;")
    lines.append(f"  {ct} *out = malloc(sizeof({ct}) * ({outc}));")
    lines.append(f"  {sym}({call});")
    lines.append("  " + " ".join(f"free({x.split(':')[0]});" for x in ins) + " free(out); return 0; }")
    return "\n".join(lines) + "\n"


def matmul_driver(ct: str, m: int, n: int, k: int, sym: str) -> str:
    return (f"#include <stdlib.h>\n#include <stddef.h>\nvoid {sym}();\nint main(void){{\n"
            f"  {ct} *a = malloc(sizeof({ct})*{m*k}), *b = malloc(sizeof({ct})*{k*n}), *o = malloc(sizeof({ct})*{m*n});\n"
            f"  for (int i = 0; i < {m*k}; ++i) a[i] = 1; for (int i = 0; i < {k*n}; ++i) b[i] = 1;\n"
            f"  {sym}(a, b, o, (size_t){m}, (size_t){n}, (size_t){k}); free(a); free(b); free(o); return 0; }}\n")


def run_one(src_kernel: str, src_driver: str, td: Path, cc: str) -> dict:
    (td / "k.c").write_text(src_kernel)
    (td / "d.c").write_text(src_driver)
    b = subprocess.run([cc, *SAN, "-w", str(td / "k.c"), str(td / "d.c"), "-lm", "-o", str(td / "x")], capture_output=True, text=True)
    if b.returncode != 0:
        return {"status": "BUILD_FAILED", "detail": b.stderr[-300:]}
    r = subprocess.run([str(td / "x")], capture_output=True, text=True, timeout=60)
    bad = r.returncode != 0 or "ERROR: AddressSanitizer" in r.stderr or "runtime error" in r.stderr
    return {"status": "SANITIZER_REPORT" if bad else "CLEAN", "rc": r.returncode,
            "report": (r.stderr[-600:] if bad else "")}


def _sanitizer_compiler() -> str | None:
    """First compiler that can link a sanitized program (clang without compiler-rt cannot; gcc usually can)."""
    with tempfile.TemporaryDirectory() as tdn:
        src = Path(tdn) / "m.c"
        src.write_text("int main(void){ return 0; }\n")
        for c in ("clang", "gcc", "clang-18"):
            p = shutil.which(c)
            if p and subprocess.run([p, *SAN, str(src), "-o", str(Path(tdn) / "m")], capture_output=True).returncode == 0:
                return p
    return None


def main(out: Path) -> int:
    cc = _sanitizer_compiler()
    if cc is None:
        out.write_text(json.dumps({"verdict": "ABSTAIN", "reason": "ENV_MISSING:NO_COMPILER_WITH_ASAN_UBSAN_RUNTIME"}))
        print('{"verdict": "ABSTAIN"}')
        return 2
    rows = []
    with tempfile.TemporaryDirectory(prefix="superopt-san-") as tdn:
        td = Path(tdn)
        for op in SIG:
            for dt, ct in (("float32", "float"), ("float64", "double"), ("uint64", "uint64_t")):
                if dt == "uint64" and op not in ("elementwise_add", "elementwise_mul", "fma", "dot_product"):
                    continue
                for n in SIZES:
                    if op == "rope" and n % 2:
                        continue                                       # the spec rejects odd rope dims
                    spec = ComputeKernelSpec(name="s", op=op, dtype=dt, shape=(n,), contract=Contract("UNVERIFIED"))
                    sym = f"san_{op}"
                    res = run_one(emit_portable_c_kernel(spec, sym), driver(op, ct, n, sym), td, cc)
                    rows.append({"op": op, "dtype": dt, "n": n, **res})
        for dt, ct in (("float32", "float"), ("float64", "double")):
            for m, n, k in ((0, 3, 4), (1, 1, 1), (3, 5, 7), (9, 17, 33)):
                spec = ComputeKernelSpec(name="s", op="matmul_2d", dtype=dt, shape=(m, n, k), contract=Contract("UNVERIFIED"))
                res = run_one(emit_portable_c_kernel(spec, "san_mm"), matmul_driver(ct, m, n, k, "san_mm"), td, cc)
                rows.append({"op": "matmul_2d", "dtype": dt, "shape": [m, n, k], **res})
        # negative control: an off-by-one kernel must be reported
        bad_k = "#include <stddef.h>\nvoid san_bad(const float *a, float *out, size_t n){ for (size_t i = 0; i <= n; ++i) out[i % (n ? n : 1)] = a[i]; }\n"
        neg = run_one(bad_k, driver("silu", "float", 8, "san_bad"), td, cc)
    rep = {"compiler": cc, "flags": SAN, "cases": len(rows), "clean": sum(r["status"] == "CLEAN" for r in rows),
           "reports": [r for r in rows if r["status"] != "CLEAN"], "negative_control": neg,
           "verdict": "PASS" if all(r["status"] == "CLEAN" for r in rows) and neg["status"] == "SANITIZER_REPORT" else "FAIL",
           "rows": rows}
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("cases", "clean", "verdict")} | {"neg": neg["status"], "reports": len(rep["reports"])}))
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
