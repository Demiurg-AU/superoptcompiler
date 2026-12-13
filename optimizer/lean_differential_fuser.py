"""Executable Python fuser + differential bridge to Lean 4.36.0 `#eval SuperOpt.fuseOps`."""
from dataclasses import dataclass
import pathlib
import random
import shutil
import subprocess
import tempfile

@dataclass(frozen=True)
class PyHighExpr:
    kind: str  # "var" | "matmul" | "silu" | "rmsnorm" | "add" | "fused_matmul_silu" | "fused_rmsnorm_matmul"
    var_id: int | None = None
    args: tuple["PyHighExpr", ...] = ()

    def to_lean(self) -> str:
        if self.kind == "var":
            return f"(SuperOpt.HighExpr.var {self.var_id})"
        sub = " ".join(a.to_lean() for a in self.args)
        return f"(SuperOpt.HighExpr.{self.kind} {sub})"

def py_fuse_ops(e: PyHighExpr) -> PyHighExpr:
    """Python implementation of `SuperOpt.fuseOps` matching `lean/SuperOpt/TensorLower.lean`."""
    if e.kind == "var":
        return e
    fargs = tuple(py_fuse_ops(a) for a in e.args)
    if e.kind == "matmul":
        fa, fb = fargs
        if fa.kind == "rmsnorm":
            return PyHighExpr("fused_rmsnorm_matmul", args=(fa.args[0], fa.args[1], fb))
        return PyHighExpr("matmul", args=(fa, fb))
    if e.kind == "silu":
        fx = fargs[0]
        if fx.kind == "matmul":
            return PyHighExpr("fused_matmul_silu", args=(fx.args[0], fx.args[1]))
        return PyHighExpr("silu", args=(fx,))
    return PyHighExpr(e.kind, args=fargs)

def gen_random_expr(rng: random.Random, depth: int = 3) -> PyHighExpr:
    if depth <= 0 or rng.random() < 0.25:
        return PyHighExpr("var", var_id=rng.randint(0, 7))
    choice = rng.choice(["matmul", "silu", "rmsnorm", "add", "fuse_cand_silu", "fuse_cand_rms"])
    if choice == "fuse_cand_silu":
        mm = PyHighExpr("matmul", args=(gen_random_expr(rng, depth - 1), gen_random_expr(rng, depth - 1)))
        return PyHighExpr("silu", args=(mm,))
    if choice == "fuse_cand_rms":
        rn = PyHighExpr("rmsnorm", args=(gen_random_expr(rng, depth - 1), gen_random_expr(rng, depth - 1)))
        return PyHighExpr("matmul", args=(rn, gen_random_expr(rng, depth - 1)))
    if choice == "silu":
        return PyHighExpr("silu", args=(gen_random_expr(rng, depth - 1),))
    return PyHighExpr(choice, args=(gen_random_expr(rng, depth - 1), gen_random_expr(rng, depth - 1)))

def differential_check_against_lean(num_samples: int = 25, seed: int = 42) -> dict:
    """Differential test: checks that `py_fuse_ops(e).to_lean()` matches Lean 4.36.0's
    verified `SuperOpt.fuseOps` via `#eval` across random ASTs. Fails closed (`ABSTAIN`) if `lean` is absent.
    """
    lean_bin = shutil.which("lean")
    tensor_lean = pathlib.Path("lean/SuperOpt/TensorLower.lean").resolve()
    if not lean_bin or not tensor_lean.exists():
        return {"verdict": "ABSTAIN", "reason": "LEAN4_BINARY_OR_MODEL_UNAVAILABLE"}

    rng = random.Random(seed)
    samples = [gen_random_expr(rng, depth=3) for _ in range(num_samples)]
    base_src = tensor_lean.read_text(encoding="utf-8")

    eval_lines = [base_src, "\n-- Differential bridge evaluation"]
    for idx, expr in enumerate(samples):
        expected_lean = py_fuse_ops(expr).to_lean()
        eval_lines.append(
            f'#eval if SuperOpt.fuseOps {expr.to_lean()} == {expected_lean} then "DIFF_OK_{idx}" else "DIFF_MISMATCH_{idx}"'
        )

    with tempfile.TemporaryDirectory(prefix="superopt-lean-diff-") as td:
        diff_file = pathlib.Path(td) / "DiffCheck.lean"
        diff_file.write_text("\n".join(eval_lines) + "\n", encoding="utf-8")
        proc = subprocess.run([lean_bin, str(diff_file)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"LEAN_DIFF_EXEC_FAILED: {proc.stderr}")
        out_lines = set(proc.stdout.splitlines())
        for idx in range(num_samples):
            if f'"DIFF_OK_{idx}"' not in out_lines or f'"DIFF_MISMATCH_{idx}"' in out_lines:
                raise AssertionError(f"DIFFERENTIAL_MISMATCH_ON_SAMPLE_{idx}: {proc.stdout}")

    return {"verdict": "PASS", "samples_verified": num_samples, "seed": seed}
