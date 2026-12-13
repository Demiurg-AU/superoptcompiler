"""TENSAT-style E-Class ILP Extractor with exactly-one constraints, topological acyclicity, and CSE."""
from dataclasses import dataclass, field
import z3

@dataclass(frozen=True)
class ENode:
    node_id: str
    eclass_id: str
    op: str
    children_eclasses: tuple[str, ...] = ()
    base_cost: int = 1

@dataclass
class EGraphSpec:
    enodes: list[ENode] = field(default_factory=list)
    root_eclasses: list[str] = field(default_factory=list)

def extract_optimal_egraph_ilp(
    egraph: EGraphSpec,
    hardware_fusion_ops: set[str] | None = None,
) -> dict:
    """Solve exact TENSAT ILP extraction over e-classes and e-nodes:
    1. Root e-classes must be active (y_root == 1).
    2. For every e-class C, sum_{n in C} x_n == y_C (exactly one e-node per active e-class).
    3. For every e-node n, x_n => y_child for all child e-classes.
    4. Strict topological acyclicity: x_n => level[C] > level[child] for all child e-classes.
    5. Objective minimizes sum(cost(n) * x_n), naturally sharing common subexpressions (CSE).
    """
    if hardware_fusion_ops is None:
        hardware_fusion_ops = {"fused_matmul_silu", "fused_rmsnorm_qkv"}

    if not egraph.enodes or not egraph.root_eclasses:
        raise ValueError("EMPTY_EGRAPH_OR_ROOTS")

    eclasses: dict[str, list[ENode]] = {}
    for n in egraph.enodes:
        eclasses.setdefault(n.eclass_id, []).append(n)

    for r in egraph.root_eclasses:
        if r not in eclasses:
            raise ValueError(f"UNKNOWN_ROOT_ECLASS: {r}")

    opt = z3.Optimize()
    opt.set(timeout=5000)

    y_class = {cid: z3.Int(f"y_{cid}") for cid in eclasses}
    lvl_class = {cid: z3.Int(f"lvl_{cid}") for cid in eclasses}
    x_node = {n.node_id: z3.Int(f"x_{n.node_id}") for n in egraph.enodes}

    num_classes = len(eclasses)
    for cid in eclasses:
        opt.add(z3.Or(y_class[cid] == 0, y_class[cid] == 1))
        opt.add(lvl_class[cid] >= 0, lvl_class[cid] <= num_classes)

    for n in egraph.enodes:
        opt.add(z3.Or(x_node[n.node_id] == 0, x_node[n.node_id] == 1))

    # 1. Root e-classes must be selected
    for r in egraph.root_eclasses:
        opt.add(y_class[r] == 1)

    # 2. Exactly one e-node chosen iff e-class is active
    for cid, members in eclasses.items():
        opt.add(z3.Sum([x_node[m.node_id] for m in members]) == y_class[cid])

    # 3 & 4. Child closure and strict topological acyclicity
    for n in egraph.enodes:
        xn = x_node[n.node_id] == 1
        for child_cid in n.children_eclasses:
            if child_cid not in eclasses:
                raise ValueError(f"UNKNOWN_CHILD_ECLASS: {child_cid}")
            opt.add(z3.Implies(xn, y_class[child_cid] == 1))
            opt.add(z3.Implies(xn, lvl_class[n.eclass_id] > lvl_class[child_cid]))

    # 5. Minimize total node cost (shared e-classes paid once)
    total_cost = z3.IntVal(0)
    for n in egraph.enodes:
        c = int(n.base_cost)
        if n.op in hardware_fusion_ops:
            c = max(1, c // 2)
        total_cost = total_cost + x_node[n.node_id] * z3.IntVal(c)

    opt.minimize(total_cost)
    if opt.check() != z3.sat:
        raise RuntimeError("EGRAPH_ILP_EXTRACTION_UNSAT")

    m = opt.model()
    selected_nodes = [n.node_id for n in egraph.enodes if m.eval(x_node[n.node_id]).as_long() == 1]
    active_eclasses = [cid for cid in eclasses if m.eval(y_class[cid]).as_long() == 1]
    opt_cost = m.eval(total_cost).as_long()

    return {
        "verdict": "PASS",
        "selected_enodes": selected_nodes,
        "active_eclasses": active_eclasses,
        "optimal_cse_cost": opt_cost,
    }


def saturate_rust_and_extract_ilp(
    expr: str,
    op_costs: dict[str, int] | None = None,
    egraph_bin: str | None = None,
) -> dict:
    """Run Rust `egg` equality saturation (`engine/egraph`) and extract the optimal CSE DAG via Z3 ILP."""
    import json
    import pathlib
    import shutil
    import subprocess

    if op_costs is None:
        op_costs = {"+": 2, "-": 2, "*": 6, "^": 1, "&": 1, "|": 1}

    bin_path = pathlib.Path(egraph_bin) if egraph_bin else pathlib.Path("engine/egraph/target/release/superopt-egraph")
    if not bin_path.exists():
        cargo = shutil.which("cargo")
        if not cargo:
            raise FileNotFoundError("SUPEROPT_EGRAPH_BINARY_AND_CARGO_NOT_FOUND")
        subprocess.run([cargo, "build", "--release"], cwd="engine/egraph", check=True, capture_output=True, text=True)

    proc = subprocess.run([str(bin_path), expr, "--dump-egraph-json"], check=True, capture_output=True, text=True)
    raw = json.loads(proc.stdout.strip())

    enodes: list[ENode] = []
    for item in raw["enodes"]:
        op = item["op"]
        children = tuple(item["children_eclasses"])
        cost = 0 if not children else int(op_costs.get(op, 2))
        enodes.append(ENode(
            node_id=item["node_id"],
            eclass_id=item["eclass_id"],
            op=op,
            children_eclasses=children,
            base_cost=cost,
        ))

    eg = EGraphSpec(enodes=enodes, root_eclasses=[raw["root_eclass"]])
    ilp_res = extract_optimal_egraph_ilp(eg)
    selected_set = set(ilp_res["selected_enodes"])
    node_map = {n.node_id: n for n in enodes}
    class_to_node = {n.eclass_id: n for n in enodes if n.node_id in selected_set}

    def reconstruct(cid: str) -> str:
        nd = class_to_node[cid]
        if not nd.children_eclasses:
            return nd.op
        args = " ".join(reconstruct(c) for c in nd.children_eclasses)
        return f"({nd.op} {args})"

    return {
        "verdict": "PASS",
        "input_expr": expr,
        "extracted_expr": reconstruct(raw["root_eclass"]),
        "egraph_total_enodes": len(enodes),
        "optimal_cse_cost": ilp_res["optimal_cse_cost"],
        "selected_enodes": ilp_res["selected_enodes"],
    }
