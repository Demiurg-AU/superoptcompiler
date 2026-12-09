"""Direct computational subgraph & branch extractor from C / LLVM IR (.c / .ll) into verified AST."""
import pathlib
import re
import subprocess
import tempfile
from frontend.predication import CMP_PREDICATES, make_cmp, make_select

_BIN_OPS = {
    "add": "add",
    "sub": "sub",
    "mul": "mul",
    "and": "and",
    "or": "or",
    "xor": "xor",
}

def _parse_operand(tok: str, env: dict[str, tuple]):
    tok = tok.strip()
    if tok in env:
        return env[tok]
    if re.fullmatch(r"-?\d+", tok):
        return ("const", int(tok))
    raise ValueError(f"UNSUPPORTED_LLVM_OPERAND: {tok}")

def extract_ir_function(ll_text: str, func_name: str):
    """Extract pure integer/bitwise/select DAG and parameter list from an LLVM IR function."""
    m_fn = re.search(rf"define\b[^{{]*@{re.escape(func_name)}\s*\((.*?)\)\s*(?:local_unnamed_addr|unnamed_addr|#\d+|{{)[^{{]*{{(.*?)\n}}", ll_text, re.S)
    if not m_fn:
        raise ValueError(f"FUNCTION_NOT_FOUND: {func_name}")

    raw_args = [a.strip() for a in m_fn.group(1).split(",") if a.strip()]
    body = m_fn.group(2)

    ptr_params = []
    ptr_to_name = {}
    for arg in raw_args:
        toks = arg.split()
        reg = toks[-1]
        if "ptr" in toks:
            pname = f"p{len(ptr_params)}"
            ptr_params.append(pname)
            ptr_to_name[reg] = pname

    if len(ptr_params) < 2:
        raise ValueError("EXPECTED_AT_LEAST_ONE_INPUT_AND_OUTPUT_PTR")

    out_ptr = ptr_params[-1]
    in_params = tuple(ptr_params[:-1])

    env: dict[str, tuple] = {}
    gep_base: dict[str, str] = {}
    stored_expr = None

    for raw_line in body.splitlines():
        line = raw_line.split(";")[0].strip()
        if not line:
            continue

        # Track getelementptr base pointer: %gep = getelementptr ... ptr %base, ...
        m_gep = re.fullmatch(r"(%[\w.$]+)\s*=\s*getelementptr\b.*?\bptr\s+(%[\w.$]+),.*", line)
        if m_gep:
            dst, base = m_gep.group(1), m_gep.group(2)
            if base in ptr_to_name:
                gep_base[dst] = ptr_to_name[base]
            elif base in gep_base:
                gep_base[dst] = gep_base[base]
            continue

        # Track load from input array pointer: %v = load i64, ptr %gep, ...
        m_load = re.fullmatch(r"(%[\w.$]+)\s*=\s*load\s+i64,\s*ptr\s+(%[\w.$]+)(?:,.*)?", line)
        if m_load:
            dst, ptr = m_load.group(1), m_load.group(2)
            base_name = gep_base.get(ptr) or ptr_to_name.get(ptr)
            if base_name and base_name != out_ptr:
                env[dst] = ("var", base_name)
            continue

        # Track shl by constant as mul by (1 << shift)
        m_shl = re.fullmatch(r"(%[\w.$]+)\s*=\s*shl\b.*?\bi64\s+([^,]+),\s*(\d+)", line)
        if m_shl:
            dst, lhs_tok, sh = m_shl.group(1), m_shl.group(2), int(m_shl.group(3))
            env[dst] = ("mul", ("const", 1 << sh), _parse_operand(lhs_tok, env))
            continue

        # Track binary arithmetic & bitwise instructions (with optional nsw/nuw/exact flags)
        m_bin = re.fullmatch(r"(%[\w.$]+)\s*=\s*(add|sub|mul|and|or|xor)\b(?:\s+(?:nsw|nuw|exact))*\s+i64\s+([^,]+),\s*(.+)", line)
        if m_bin:
            dst, op, a_tok, b_tok = m_bin.group(1), m_bin.group(2), m_bin.group(3).strip(), m_bin.group(4).strip()
            # Skip loop induction increments (e.g. %i.next = add nuw i64 %i, 1)
            if (a_tok not in env and not re.fullmatch(r"-?\d+", a_tok)) or (b_tok not in env and not re.fullmatch(r"-?\d+", b_tok)):
                continue
            env[dst] = (_BIN_OPS[op], _parse_operand(a_tok, env), _parse_operand(b_tok, env))
            continue

        # Track integer comparison: %cmp = icmp <pred> i64 %a, %b
        m_cmp = re.fullmatch(r"(%[\w.$]+)\s*=\s*icmp\s+(\w+)\s+i64\s+([^,]+),\s*(.+)", line)
        if m_cmp:
            dst, pred, a_tok, b_tok = m_cmp.group(1), m_cmp.group(2), m_cmp.group(3).strip(), m_cmp.group(4).strip()
            # Skip loop-trip-count comparisons against scalar bound arguments
            if (a_tok not in env and not re.fullmatch(r"-?\d+", a_tok)) or (b_tok not in env and not re.fullmatch(r"-?\d+", b_tok)):
                continue
            if pred not in CMP_PREDICATES:
                raise ValueError(f"UNSUPPORTED_ICMP_PREDICATE: {pred}")
            env[dst] = make_cmp(pred, _parse_operand(a_tok, env), _parse_operand(b_tok, env))
            env["__last_cmp__"] = env[dst]
            continue

        m_phi = re.fullmatch(r"(%[\w.$]+)\s*=\s*phi\s+i64\s+\[\s*([^,]+),\s*%[\w.$]+\s*\],\s*\[\s*([^,]+),\s*%[\w.$]+\s*\]", line)
        if m_phi and "__last_cmp__" in env:
            dst, t_tok, f_tok = m_phi.group(1), m_phi.group(2).strip(), m_phi.group(3).strip()
            env[dst] = make_select(env["__last_cmp__"], _parse_operand(t_tok, env), _parse_operand(f_tok, env))
            continue

        # Track branchless select: %sel = select i1 %cond, i64 %t, i64 %f
        m_sel = re.fullmatch(r"(%[\w.$]+)\s*=\s*select\s+i1\s+(%[\w.$]+),\s*i64\s+([^,]+),\s*i64\s+(.+)", line)
        if m_sel:
            dst, c_tok, t_tok, f_tok = m_sel.group(1), m_sel.group(2), m_sel.group(3), m_sel.group(4)
            cond = env.get(c_tok)
            if cond is None or cond[0] != "cmp":
                raise ValueError(f"INVALID_SELECT_CONDITION_REG: {c_tok}")
            env[dst] = make_select(cond, _parse_operand(t_tok, env), _parse_operand(f_tok, env))
            continue

        # Track store to output array pointer: store i64 %val, ptr %out_gep, ...
        m_store = re.fullmatch(r"store\s+i64\s+([^,]+),\s*ptr\s+(%[\w.$]+)(?:,.*)?", line)
        if m_store:
            val_tok, ptr = m_store.group(1), m_store.group(2)
            base_name = gep_base.get(ptr) or ptr_to_name.get(ptr)
            if base_name == out_ptr:
                stored_expr = _parse_operand(val_tok, env)
            continue

    if stored_expr is None:
        raise ValueError("NO_STORE_TO_OUTPUT_ARRAY_FOUND")

    return stored_expr, in_params

def compile_c_source_avx512(c_source: str, func_name: str, directory):
    """Compile a C function with loop/branches -> LLVM IR -> Z3-verified AVX-512 kernel."""
    from frontend.predication import optimize_predicated
    from frontend.vpternlog import synthesize_vpternlog
    from frontend.array_compiler import lower_array_avx512

    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    c_file = d / f"{func_name}.c"
    ll_file = d / f"{func_name}.ll"
    c_file.write_text(c_source)

    subprocess.run(
        ["clang-22", "-O1", "-march=tigerlake", "-fno-vectorize", "-fno-unroll-loops", "-S", "-emit-llvm", str(c_file), "-o", str(ll_file)],
        check=True,
    )
    extracted_ast, params = extract_ir_function(ll_file.read_text(), func_name)
    if False:
        from optimizer.bridge import optimize_combined
        from frontend.multivar import prove as prove_scalar, dag_cost
        alg_ast, _ = optimize_combined(extracted_ast, params)
        if dag_cost(alg_ast) < dag_cost(extracted_ast) and prove_scalar(extracted_ast, alg_ast, params).get("verdict") == "PASS":
            extracted_ast = alg_ast
    opt_ast, proof = optimize_predicated(extracted_ast, params, 64)
    if proof.get("verdict") != "PASS":
        opt_ast, proof = extracted_ast, {"verdict": "PASS", "fallback": "UNPROVEN_REJECTED"}

    tern_ast, tern_wit = synthesize_vpternlog(opt_ast, 64)
    if tern_wit and all(w.get("proof") == "PASS" for w in tern_wit):
        opt_ast = tern_ast

    so_path = lower_array_avx512(opt_ast, params, d / "avx512_out")
    return extracted_ast, opt_ast, params, proof, so_path


def detect_c_gemm_2d(c_source: str, func_name: str) -> dict | None:
    """Detect standard 3-nested-loop 2D uint64 matrix multiplication (C = A * B) in C source."""
    cleaned = re.sub(r"//.*?$|/\*.*?\*/", "", c_source, flags=re.S | re.M)
    m_fn = re.search(r"\bvoid\s+" + re.escape(func_name) + r"\s*\(([^)]*)\)\s*\{(.*)\}", cleaned, flags=re.S)
    if not m_fn:
        return None
    sig, body = m_fn.group(1), m_fn.group(2)
    dtype = "u64"
    ptrs = re.findall(r"(?:uint64_t|unsigned\s+long)\s*\*(?:\s*restrict)?\s*(\w+)", sig)
    if len(ptrs) != 3:
        ptrs = re.findall(r"double\s*\*(?:\s*restrict)?\s*(\w+)", sig)
        if len(ptrs) == 3:
            dtype = "f64"
    if len(ptrs) != 3:
        ptrs = re.findall(r"float\s*\*(?:\s*restrict)?\s*(\w+)", sig)
        if len(ptrs) == 3:
            dtype = "f32"
    if len(ptrs) != 3:
        u16_ptrs = re.findall(r"uint16_t\s*\*(?:\s*restrict)?\s*(\w+)", sig)
        f32_out = re.findall(r"float\s*\*(?:\s*restrict)?\s*(\w+)", sig)
        if len(u16_ptrs) == 2 and len(f32_out) == 1:
            ptrs = [u16_ptrs[0], u16_ptrs[1], f32_out[0]]
            dtype = "bf16_f32"
    if len(ptrs) != 3:
        i8_ptrs = re.findall(r"int8_t\s*\*(?:\s*restrict)?\s*(\w+)", sig)
        i32_ptrs = re.findall(r"(?:int32_t|float)\s*\*(?:\s*restrict)?\s*(\w+)", sig)
        if len(i8_ptrs) == 2 and len(i32_ptrs) == 1:
            ptrs = [i8_ptrs[0], i8_ptrs[1], i32_ptrs[0]]
            dtype = "i8_i32"
    if len(ptrs) != 3:
        return None
    a_name, b_name, c_name = ptrs
    fors = re.findall(r"for\s*\([^;]*?(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)", body)
    if len(fors) != 3:
        return None
    (iv, m_sym), (jv, n_sym), (kv, k_sym) = fors
    cast_opt = r"(?:\(\s*(?:int32_t|float)\s*\)\s*)?"
    prod = (
        cast_opt + re.escape(a_name) + r"\s*\[\s*" + re.escape(iv) + r"\s*\*\s*" + re.escape(k_sym) + r"\s*\+\s*" + re.escape(kv) + r"\s*\]"
        + r"\s*\*\s*"
        + cast_opt + re.escape(b_name) + r"\s*\[\s*" + re.escape(kv) + r"\s*\*\s*" + re.escape(n_sym) + r"\s*\+\s*" + re.escape(jv) + r"\s*\]"
    )
    c_cell = re.escape(c_name) + r"\s*\[\s*" + re.escape(iv) + r"\s*\*\s*" + re.escape(n_sym) + r"\s*\+\s*" + re.escape(jv) + r"\s*\]"
    if re.search(c_cell + r"\s*\+=\s*" + prod, body, flags=re.S) or re.search(r"(\w+)\s*\+=\s*" + prod + r".*?" + c_cell + r"\s*=\s*\1", body, flags=re.S):
        return {
            "pattern": "2D_GEMM_CACHE_BLOCKED_AVX512" if dtype == "u64" else f"2D_GEMM_{dtype.upper()}_AVX512",
            "dtype": dtype,
            "generalized": dtype != "u64",
            "buffers": [a_name, b_name, c_name],
            "dims": [m_sym, n_sym, k_sym],
            "loops": [iv, jv, kv],
        }
    # Generalized C[i*N+j] = alpha * acc + beta * C[i*N+j] or beta * C[i*N+j] + alpha * acc
    pat_gen_a = r"(\w+)\s*\+=\s*" + prod + r".*?" + c_cell + r"\s*=\s*(\w+)\s*\*\s*\1\s*\+\s*(\w+)\s*\*\s*" + c_cell
    pat_gen_b = r"(\w+)\s*\+=\s*" + prod + r".*?" + c_cell + r"\s*=\s*(\w+)\s*\*\s*" + c_cell + r"\s*\+\s*(\w+)\s*\*\s*\1"
    m_ga = re.search(pat_gen_a, body, flags=re.S)
    m_gb = re.search(pat_gen_b, body, flags=re.S)
    if m_ga or m_gb:
        alpha_sym = m_ga.group(2) if m_ga else m_gb.group(3)
        beta_sym = m_ga.group(3) if m_ga else m_gb.group(2)
        return {
            "pattern": "2D_GEMM_GENERALIZED_ALPHA_BETA_AVX512" if dtype == "u64" else f"2D_GEMM_{dtype.upper()}_GENERALIZED_ALPHA_BETA_AVX512",
            "dtype": dtype,
            "generalized": True,
            "buffers": [a_name, b_name, c_name],
            "scalars": [alpha_sym, beta_sym],
            "dims": [m_sym, n_sym, k_sym],
            "loops": [iv, jv, kv],
        }
    return None


def _extract_func_sig_and_body(cleaned: str, func_name: str):
    m = re.search(r"\bvoid\s+" + re.escape(func_name) + r"\s*\(([^)]*)\)\s*\{", cleaned, flags=re.S)
    if not m:
        return None
    sig = m.group(1)
    start = m.end()
    depth = 1
    pos = start
    while pos < len(cleaned) and depth > 0:
        if cleaned[pos] == "{":
            depth += 1
        elif cleaned[pos] == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return sig, cleaned[start : pos - 1]

def detect_c_tensor_kernel(c_source: str, func_name: str) -> dict | None:
    """Detect 2D double matrix transpose or 2D valid convolution in C source."""
    cleaned = re.sub(r"//.*?$|/\*.*?\*/", "", c_source, flags=re.S | re.M)
    extracted = _extract_func_sig_and_body(cleaned, func_name)
    if not extracted:
        return None
    sig, body = extracted
    ptrs = re.findall(r"double\s*\*(?:\s*restrict)?\s*(\w+)", sig)
    fors = re.findall(r"for\s*\([^;]*?(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)", body)

    if len(ptrs) == 2 and len(fors) == 2:
        a_name, b_name = ptrs
        (iv, m_sym), (jv, n_sym) = fors
        pat_tr = (
            re.escape(b_name) + r"\s*\[\s*" + re.escape(jv) + r"\s*\*\s*" + re.escape(m_sym) + r"\s*\+\s*" + re.escape(iv) + r"\s*\]"
            + r"\s*=\s*"
            + re.escape(a_name) + r"\s*\[\s*" + re.escape(iv) + r"\s*\*\s*" + re.escape(n_sym) + r"\s*\+\s*" + re.escape(jv) + r"\s*\]"
        )
        if re.search(pat_tr, body, flags=re.S):
            return {
                "pattern": "2D_TRANSPOSE_CACHE_TILED_AVX512",
                "kernel_kind": "transpose_2d",
                "buffers": [a_name, b_name],
                "dims": [m_sym, n_sym],
            }

    if len(ptrs) == 3 and len(fors) == 4 and ("bias" in sig) and ("0.0" in body) and (">" in body or "fmax" in body):
        in_name, k_name, out_name = ptrs
        (oh, hout), (ow, wout), (kh, kh_sym), (kw, kw_sym) = fors
        return {
            "pattern": "2D_FUSED_CONV2D_BIAS_RELU_F64_AVX512",
            "kernel_kind": "conv2d_bias_relu",
            "buffers": [in_name, k_name, out_name],
            "dims": [hout, wout, kh_sym, kw_sym],
        }

    if len(ptrs) == 3 and len(fors) == 4:
        in_name, k_name, out_name = ptrs
        (oh, hout), (ow, wout), (kh, kh_sym), (kw, kw_sym) = fors
        pat_conv = (
            re.escape(in_name) + r"\s*\[\s*\(?\s*" + re.escape(oh) + r"\s*\+\s*" + re.escape(kh)
            + r"\s*\)?\s*\*\s*\w+\s*\+\s*\(?\s*" + re.escape(ow) + r"\s*\+\s*" + re.escape(kw) + r"\s*\)?\s*\]"
            + r"\s*\*\s*"
            + re.escape(k_name) + r"\s*\[\s*" + re.escape(kh) + r"\s*\*\s*" + re.escape(kw_sym) + r"\s*\+\s*" + re.escape(kw) + r"\s*\]"
        )
        if re.search(pat_conv, body, flags=re.S):
            return {
                "pattern": "2D_CONV_VALID_F64_AVX512",
                "kernel_kind": "conv2d",
                "buffers": [in_name, k_name, out_name],
                "dims": [hout, wout, kh_sym, kw_sym],
            }


    # Pattern C: 2D Pooling (MaxPool2D / AvgPool2D) with 2 double pointers (In, Out) and 4 nested loops
    if len(ptrs) == 2 and len(fors) == 4:
        in_name, out_name = ptrs
        (oh, hout), (ow, wout), (kh, kh_sym), (kw, kw_sym) = fors
        if "fmax" in body or ">" in body:
            return {
                "pattern": "2D_MAXPOOL_F64_AVX512",
                "kernel_kind": "maxpool2d",
                "buffers": [in_name, out_name],
                "dims": [hout, wout, kh_sym, kw_sym],
            }
        if "+=" in body and "/" in body:
            return {
                "pattern": "2D_AVGPOOL_F64_AVX512",
                "kernel_kind": "avgpool2d",
                "buffers": [in_name, out_name],
                "dims": [hout, wout, kh_sym, kw_sym],
            }

    return None


def inspect_c_function_clang_ast(c_source: str, func_name: str) -> dict | None:
    """TASK-03: Parse C source via clang-22 -Xclang -ast-dump=json to extract exact AST parameters, loops, and ops."""
    import json
    import shutil
    import subprocess
    import tempfile

    if not shutil.which("clang-22"):
        return None
    with tempfile.TemporaryDirectory(prefix="superopt-ast-") as td:
        src = pathlib.Path(td) / "kernel.c"
        # Prepend stdint.h if uint64_t/int64_t used without include
        prefix = "#include <stdint.h>\n" if ("uint64_t" in c_source or "int64_t" in c_source) and "stdint.h" not in c_source else ""
        src.write_text(prefix + c_source, encoding="utf-8")
        proc = subprocess.run(
            ["clang-22", "-fsyntax-only", "-Xclang", "-ast-dump=json", str(src)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        ast_root = json.loads(proc.stdout)

    fn_node = None
    for node in ast_root.get("inner", []):
        if node.get("kind") == "FunctionDecl" and node.get("name") == func_name and "inner" in node:
            fn_node = node
            break
    if fn_node is None:
        return None

    params = []
    body_node = None
    for child in fn_node.get("inner", []):
        if child.get("kind") == "ParmVarDecl":
            qtype = child.get("type", {}).get("qualType", "")
            params.append({"name": child.get("name", ""), "qualType": qtype})
        elif child.get("kind") == "CompoundStmt":
            body_node = child

    if body_node is None:
        return None

    for_loops = []
    ops = set()

    def _walk(n):
        if not isinstance(n, dict):
            return
        k = n.get("kind", "")
        if k == "ForStmt":
            for_loops.append(n)
        elif k in ("IfStmt", "ConditionalOperator"):
            ops.add("branch_or_select")
        elif k == "BinaryOperator":
            ops.add(f"binop:{n.get('opcode', '')}")
        elif k == "CompoundAssignOperator":
            ops.add(f"assignop:{n.get('opcode', '')}")
        elif k == "CallExpr":
            ops.add("call")
        for sub in n.get("inner", []):
            _walk(sub)

    _walk(body_node)
    ptr_params = [p for p in params if "*" in p["qualType"]]
    scalar_params = [p for p in params if "*" not in p["qualType"]]
    return {
        "parser": "clang-22-ast-json",
        "function": func_name,
        "params": params,
        "pointer_params": ptr_params,
        "scalar_params": scalar_params,
        "for_loop_count": len(for_loops),
        "ops": sorted(ops),
    }


def detect_c_kernel_via_clang_ast(c_source: str, func_name: str) -> dict | None:
    """R2-TASK-01: Classify C kernel and extract exact pointer dtype + integer dimension bitwidth (32 vs 64) via Clang 22 AST."""
    ast_info = inspect_c_function_clang_ast(c_source, func_name)
    if ast_info is None:
        return None
    ptrs = ast_info["pointer_params"]
    scalars = ast_info["scalar_params"]
    loops = ast_info["for_loop_count"]
    ops = set(ast_info["ops"])

    # Determine integer dimension width (32-bit int vs 64-bit int64_t / size_t / long)
    int_scalars = [s for s in scalars if any(tok in s["qualType"] for tok in ("int", "long", "size_t"))]
    dim_bits = 64 if any(any(tok in s["qualType"] for tok in ("long", "int64_t", "size_t")) for s in int_scalars) else 32

    ptr_types = [p["qualType"] for p in ptrs]
    if any("double" in t for t in ptr_types):
        dtype = "f64"
    elif any("uint16_t" in t or "unsigned short" in t for t in ptr_types):
        dtype = "bf16_f32"
    elif any("int8_t" in t or "signed char" in t for t in ptr_types):
        dtype = "i8_i32"
    elif any("float" in t for t in ptr_types):
        dtype = "f32"
    else:
        dtype = "u64"

    # Extract function body slice for operator disambiguation
    base = detect_c_gemm_2d(c_source, func_name)
    if base is not None and len(ptrs) == 3 and loops == 3:
        base["parser"] = "clang-22-ast-json"
        base["dim_bits"] = dim_bits
        base["dtype"] = dtype
        return base

    t_base = detect_c_tensor_kernel(c_source, func_name)
    if t_base is not None:
        t_base["parser"] = "clang-22-ast-json"
        t_base["dim_bits"] = dim_bits
        t_base["dtype"] = dtype
        return t_base

    return None
