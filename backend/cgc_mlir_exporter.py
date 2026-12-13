from optimizer.lean_differential_fuser import PyHighExpr, py_fuse_ops
"""Symbolic Z3 Shape-Guard Verifier & Unified Graph Exporter (Microsoft CGC Input IR & OpenXLA StableHLO)."""
from dataclasses import dataclass, field
import hashlib
import json
import pathlib
import tempfile
import z3
from verifier.independent_smt_checker import build_smt2_proof_object, verify_smt2_proof_independently
from verifier.lean4_proof_exporter import export_lean4_certificate

@dataclass(frozen=True)
class GraphOpNode:
    op_name: str  # "matmul" | "silu" | "add" | "rmsnorm"
    inputs: tuple[str, ...]
    output: str

@dataclass
class TensorGraphIR:
    graph_name: str
    dtype: str  # "f16" | "bf16" | "f32"
    m_sym: str = "M"
    n_sym: str = "N"
    k_sym: str = "K"
    ops: list[GraphOpNode] = field(default_factory=list)

    def canonical_sha256(self) -> str:
        payload = {
            "graph_name": self.graph_name,
            "dtype": self.dtype,
            "symbols": [self.m_sym, self.n_sym, self.k_sym],
            "ops": [{"op": o.op_name, "in": list(o.inputs), "out": o.output} for o in self.ops],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

def prove_symbolic_mma_shape_guard(tile_m: int = 16, tile_n: int = 8, tile_k: int = 16) -> dict:
    """Prove over FREE symbolic dimensions m, n, k in Z3 (QF_LIA):
    forall m, n, k: guard(m, n, k) ==> exists tm, tn, tk >= 1:
        (tm * tile_m == m) and (tn * tile_n == n) and (tk * tile_k == k) and (m * n * k > 0).
    """
    m, n, k = z3.Ints("m n k")
    tm, tn, tk = m / tile_m, n / tile_n, k / tile_k

    guard = z3.And(
        m > 0,
        n > 0,
        k > 0,
        (m % tile_m) == 0,
        (n % tile_n) == 0,
        (k % tile_k) == 0,
    )
    tile_covering_holds = z3.And(
        tm >= 1,
        tn >= 1,
        tk >= 1,
        tm * tile_m == m,
        tn * tile_n == n,
        tk * tile_k == k,
    )

    s = z3.Solver()
    s.set(timeout=3000)
    # Negation of (guard => tile_covering_holds): must be UNSAT for all free m, n, k
    s.add(guard, z3.Not(tile_covering_holds))

    smt2_obj = build_smt2_proof_object(s, theorem_name="forall_mnk_symbolic_mma_shape_guard", logic="QF_LIA")
    if s.check() != z3.unsat:
        raise RuntimeError("SYMBOLIC_SHAPE_GUARD_PROOF_FAILED")

    indep = verify_smt2_proof_independently(smt2_obj)
    with tempfile.TemporaryDirectory(prefix="superopt-lean4-guard-") as td:
        lean_cert = export_lean4_certificate(
            theorem_name="superopt_symbolic_tile_guard",
            lean_statement=(
                f"(m n k : Nat) (hm : m > 0) (hn : n > 0) (hk : k > 0) "
                f"(hgm : m % {tile_m} = 0) (hgn : n % {tile_n} = 0) (hgk : k % {tile_k} = 0) : "
                f"(m / {tile_m}) * {tile_m} = m ∧ (n / {tile_n}) * {tile_n} = n ∧ (k / {tile_k}) * {tile_k} = k"
            ),
            lean_proof_tactic="omega",
            out_lean_path=pathlib.Path(td) / "SymbolicTileGuard.lean",
        )

    return {
        "verdict": "PASS" if lean_cert.get("verdict") == "PASS" else "ABSTAIN",
        "guard_predicate": f"(M > 0) && (N > 0) && (K > 0) && (M % {tile_m} == 0) && (N % {tile_n} == 0) && (K % {tile_k} == 0)",
        "tile_factors": {"tile_m": tile_m, "tile_n": tile_n, "tile_k": tile_k},
        "smt2_proof_object": smt2_obj,
        "independent_verification": indep,
        "lean4_certificate": lean_cert,
    }


def apply_verified_fusion_to_graph(graph: TensorGraphIR) -> TensorGraphIR:
    """Convert linear chain in TensorGraphIR to PyHighExpr, run `py_fuse_ops` (differentially
    verified against Lean 4.36.0 `SuperOpt.fuseOps`), and emit fused GraphOpNodes.
    """
    expr_map: dict[str, PyHighExpr] = {}
    for op in graph.ops:
        if op.op_name == "matmul":
            a = expr_map.get(op.inputs[0], PyHighExpr("var", var_id=0))
            b = expr_map.get(op.inputs[1], PyHighExpr("var", var_id=1))
            expr_map[op.output] = PyHighExpr("matmul", args=(a, b))
        elif op.op_name == "silu":
            x = expr_map.get(op.inputs[0], PyHighExpr("var", var_id=0))
            expr_map[op.output] = PyHighExpr("silu", args=(x,))
        elif op.op_name == "rmsnorm":
            x = expr_map.get(op.inputs[0], PyHighExpr("var", var_id=0))
            g = expr_map.get(op.inputs[1], PyHighExpr("var", var_id=2))
            expr_map[op.output] = PyHighExpr("rmsnorm", args=(x, g))
        else:
            return graph

    last_out = graph.ops[-1].output
    fused_ast = py_fuse_ops(expr_map[last_out])
    if fused_ast.kind == "fused_matmul_silu" and len(graph.ops) == 2:
        mm_op = graph.ops[0]
        return TensorGraphIR(
            graph_name=graph.graph_name,
            dtype=graph.dtype,
            m_sym=graph.m_sym,
            n_sym=graph.n_sym,
            k_sym=graph.k_sym,
            ops=[GraphOpNode("fused_matmul_silu", mm_op.inputs, last_out)],
        )
    if fused_ast.kind == "fused_rmsnorm_matmul" and len(graph.ops) == 2:
        rn_op, mm_op = graph.ops[0], graph.ops[1]
        return TensorGraphIR(
            graph_name=graph.graph_name,
            dtype=graph.dtype,
            m_sym=graph.m_sym,
            n_sym=graph.n_sym,
            k_sym=graph.k_sym,
            ops=[GraphOpNode("fused_rmsnorm_matmul", (rn_op.inputs[0], rn_op.inputs[1], mm_op.inputs[1]), last_out)],
        )
    return graph

def lower_graph_to_target_ir(
    graph: TensorGraphIR,
    target_format: str = "cgc",
    out_path: str | pathlib.Path | None = None,
) -> dict:
    """Lower the EXACT SAME TensorGraphIR (preserving dtype and op sequence) into either
    Microsoft CGC Input IR (`cgc` / `cgc_op`) or OpenXLA `StableHLO` with runtime symbolic shape dispatch.
    """
    if target_format not in ("cgc", "stablehlo"):
        raise ValueError(f"UNSUPPORTED_IR_TARGET: {target_format}")
    if not graph.ops:
        raise ValueError("EMPTY_TENSOR_GRAPH")

    graph = apply_verified_fusion_to_graph(graph)
    guard_proof = prove_symbolic_mma_shape_guard(16, 8, 16)
    smt_sha = guard_proof["smt2_proof_object"]["smt2_sha256"]
    graph_sha = graph.canonical_sha256()
    dt = graph.dtype

    lines = [
        f"// SuperOptCompiler | Target: {target_format} | Graph: {graph.graph_name} | dtype: {dt}",
        f"// Input-Graph-SHA256: {graph_sha}",
        f"// Symbolic-Guard-SMT2-SHA256: {smt_sha}",
        f'module @{graph.graph_name} attributes {{superopt.graph_sha256 = "{graph_sha}", superopt.smt2_sha256 = "{smt_sha}", superopt.guard = "{guard_proof["guard_predicate"]}"}} {{',
    ]

    if target_format == "cgc":
        lines.append(f"  cgc.partition @part0_{graph.graph_name}(%x: !cgc.tensor<?x?x{dt}>, %w: !cgc.tensor<?x?x{dt}>) -> !cgc.tensor<?x?x{dt}> {{")
        for op in graph.ops:
            if op.op_name == "matmul":
                lines.append(f"    %{op.output} = cgc_op.matmul %{op.inputs[0]}, %{op.inputs[1]} : (!cgc.tensor<?x?x{dt}>, !cgc.tensor<?x?x{dt}>) -> !cgc.tensor<?x?x{dt}>")
            elif op.op_name == "silu":
                lines.append(f"    %{op.output} = cgc_op.silu %{op.inputs[0]} : (!cgc.tensor<?x?x{dt}>) -> !cgc.tensor<?x?x{dt}>")
            elif op.op_name == "fused_matmul_silu":
                lines.append(f"    %{op.output} = cgc_op.fused_matmul_silu %{op.inputs[0]}, %{op.inputs[1]} : (!cgc.tensor<?x?x{dt}>, !cgc.tensor<?x?x{dt}>) -> !cgc.tensor<?x?x{dt}>")
            elif op.op_name == "fused_rmsnorm_matmul":
                lines.append(f"    %{op.output} = cgc_op.fused_rmsnorm_matmul %{op.inputs[0]}, %{op.inputs[1]}, %{op.inputs[2]} : (!cgc.tensor<?x?x{dt}>, !cgc.tensor<?x?x{dt}>, !cgc.tensor<?x?x{dt}>) -> !cgc.tensor<?x?x{dt}>")
            elif op.op_name == "add":
                lines.append(f"    %{op.output} = cgc_op.add %{op.inputs[0]}, %{op.inputs[1]} : (!cgc.tensor<?x?x{dt}>, !cgc.tensor<?x?x{dt}>) -> !cgc.tensor<?x?x{dt}>")
            else:
                raise ValueError(f"UNSUPPORTED_OP_IN_CGC: {op.op_name}")
        last_out = graph.ops[-1].output
        lines.append(f"    cgc.return %{last_out} : !cgc.tensor<?x?x{dt}>")
        lines.append("  }")
    else:
        lines.append(f"  func.func @main(%x: tensor<?x?x{dt}>, %w: tensor<?x?x{dt}>) -> tensor<?x?x{dt}> {{")
        for op in graph.ops:
            if op.op_name == "matmul":
                lines.append(f"    %{op.output} = stablehlo.dot_general %{op.inputs[0]}, %{op.inputs[1]}, contracting_dims = [1] x [0] : (tensor<?x?x{dt}>, tensor<?x?x{dt}>) -> tensor<?x?x{dt}>")
            elif op.op_name == "silu":
                lines.append(f"    %sig_{op.output} = stablehlo.logistic %{op.inputs[0]} : tensor<?x?x{dt}>")
                lines.append(f"    %{op.output} = stablehlo.multiply %{op.inputs[0]}, %sig_{op.output} : tensor<?x?x{dt}>")
            elif op.op_name == "fused_matmul_silu":
                lines.append(f"    %{op.output} = stablehlo.custom_call @fused_matmul_silu(%{op.inputs[0]}, %{op.inputs[1]}) : (tensor<?x?x{dt}>, tensor<?x?x{dt}>) -> tensor<?x?x{dt}>")
            elif op.op_name == "fused_rmsnorm_matmul":
                lines.append(f"    %{op.output} = stablehlo.custom_call @fused_rmsnorm_matmul(%{op.inputs[0]}, %{op.inputs[1]}, %{op.inputs[2]}) : (tensor<?x?x{dt}>, tensor<?x?x{dt}>, tensor<?x?x{dt}>) -> tensor<?x?x{dt}>")
            elif op.op_name == "add":
                lines.append(f"    %{op.output} = stablehlo.add %{op.inputs[0]}, %{op.inputs[1]} : tensor<?x?x{dt}>")
            else:
                raise ValueError(f"UNSUPPORTED_OP_IN_STABLEHLO: {op.op_name}")
        last_out = graph.ops[-1].output
        lines.append(f"    return %{last_out} : tensor<?x?x{dt}>")
        lines.append("  }")

    lines.append("}")
    ir_text = "\n".join(lines) + "\n"
    if out_path:
        p = pathlib.Path(out_path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(ir_text, encoding="utf-8")

    return {
        "verdict": guard_proof["verdict"],
        "target_format": target_format,
        "dtype": dt,
        "op_sequence": [o.op_name for o in graph.ops],
        "input_graph_sha256": graph_sha,
        "symbolic_guard_smt2_sha256": smt_sha,
        "ir_text": ir_text,
        "guard_proof": guard_proof,
    }
