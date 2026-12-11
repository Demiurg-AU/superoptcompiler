"""TASK-02 & R2-TASK-01: Native C-ABI Wrapper Generator supporting both 32-bit `int` and 64-bit `int64_t` dimensions."""
import pathlib

MEMREF1D_LL = "{ ptr, ptr, i64, [1 x i64], [1 x i64] }"
MEMREF2D_LL = "{ ptr, ptr, i64, [2 x i64], [2 x i64] }"
MEMREF3D_LL = "{ ptr, ptr, i64, [3 x i64], [3 x i64] }"
MEMREF4D_LL = "{ ptr, ptr, i64, [4 x i64], [4 x i64] }"

def _pack_memref1d_ir(prefix: str, ptr_val: str, d0: str) -> str:
    return (
        f"  %{prefix}_d0 = insertvalue {MEMREF1D_LL} poison, ptr {ptr_val}, 0\n"
        f"  %{prefix}_d1 = insertvalue {MEMREF1D_LL} %{prefix}_d0, ptr {ptr_val}, 1\n"
        f"  %{prefix}_d2 = insertvalue {MEMREF1D_LL} %{prefix}_d1, i64 0, 2\n"
        f"  %{prefix}_d3 = insertvalue {MEMREF1D_LL} %{prefix}_d2, i64 {d0}, 3, 0\n"
        f"  %{prefix}_desc = insertvalue {MEMREF1D_LL} %{prefix}_d3, i64 1, 4, 0\n"
        f"  %{prefix}_slot = alloca {MEMREF1D_LL}, align 8\n"
        f"  store {MEMREF1D_LL} %{prefix}_desc, ptr %{prefix}_slot, align 8\n"
    )

def _pack_memref_ir(prefix: str, ptr_val: str, rows_val: str, cols_val: str) -> str:
    return (
        f"  %{prefix}_d0 = insertvalue {MEMREF2D_LL} poison, ptr {ptr_val}, 0\n"
        f"  %{prefix}_d1 = insertvalue {MEMREF2D_LL} %{prefix}_d0, ptr {ptr_val}, 1\n"
        f"  %{prefix}_d2 = insertvalue {MEMREF2D_LL} %{prefix}_d1, i64 0, 2\n"
        f"  %{prefix}_d3 = insertvalue {MEMREF2D_LL} %{prefix}_d2, i64 {rows_val}, 3, 0\n"
        f"  %{prefix}_d4 = insertvalue {MEMREF2D_LL} %{prefix}_d3, i64 {cols_val}, 3, 1\n"
        f"  %{prefix}_d5 = insertvalue {MEMREF2D_LL} %{prefix}_d4, i64 {cols_val}, 4, 0\n"
        f"  %{prefix}_desc = insertvalue {MEMREF2D_LL} %{prefix}_d5, i64 1, 4, 1\n"
        f"  %{prefix}_slot = alloca {MEMREF2D_LL}, align 8\n"
        f"  store {MEMREF2D_LL} %{prefix}_desc, ptr %{prefix}_slot, align 8\n"
    )

def _pack_memref3d_ir(prefix: str, ptr_val: str, d0: str, d1: str, d2: str) -> str:
    return (
        f"  %{prefix}_s1 = mul i64 {d1}, {d2}\n"
        f"  %{prefix}_d0 = insertvalue {MEMREF3D_LL} poison, ptr {ptr_val}, 0\n"
        f"  %{prefix}_d1 = insertvalue {MEMREF3D_LL} %{prefix}_d0, ptr {ptr_val}, 1\n"
        f"  %{prefix}_d2 = insertvalue {MEMREF3D_LL} %{prefix}_d1, i64 0, 2\n"
        f"  %{prefix}_d3 = insertvalue {MEMREF3D_LL} %{prefix}_d2, i64 {d0}, 3, 0\n"
        f"  %{prefix}_d4 = insertvalue {MEMREF3D_LL} %{prefix}_d3, i64 {d1}, 3, 1\n"
        f"  %{prefix}_d5 = insertvalue {MEMREF3D_LL} %{prefix}_d4, i64 {d2}, 3, 2\n"
        f"  %{prefix}_d6 = insertvalue {MEMREF3D_LL} %{prefix}_d5, i64 %{prefix}_s1, 4, 0\n"
        f"  %{prefix}_d7 = insertvalue {MEMREF3D_LL} %{prefix}_d6, i64 {d2}, 4, 1\n"
        f"  %{prefix}_desc = insertvalue {MEMREF3D_LL} %{prefix}_d7, i64 1, 4, 2\n"
        f"  %{prefix}_slot = alloca {MEMREF3D_LL}, align 8\n"
        f"  store {MEMREF3D_LL} %{prefix}_desc, ptr %{prefix}_slot, align 8\n"
    )

def _pack_memref4d_ir(prefix: str, ptr_val: str, d0: str, d1: str, d2: str, d3: str) -> str:
    return (
        f"  %{prefix}_s2 = mul i64 {d2}, {d3}\n"
        f"  %{prefix}_s1 = mul i64 {d1}, %{prefix}_s2\n"
        f"  %{prefix}_d0 = insertvalue {MEMREF4D_LL} poison, ptr {ptr_val}, 0\n"
        f"  %{prefix}_d1 = insertvalue {MEMREF4D_LL} %{prefix}_d0, ptr {ptr_val}, 1\n"
        f"  %{prefix}_d2 = insertvalue {MEMREF4D_LL} %{prefix}_d1, i64 0, 2\n"
        f"  %{prefix}_d3 = insertvalue {MEMREF4D_LL} %{prefix}_d2, i64 {d0}, 3, 0\n"
        f"  %{prefix}_d4 = insertvalue {MEMREF4D_LL} %{prefix}_d3, i64 {d1}, 3, 1\n"
        f"  %{prefix}_d5 = insertvalue {MEMREF4D_LL} %{prefix}_d4, i64 {d2}, 3, 2\n"
        f"  %{prefix}_d6 = insertvalue {MEMREF4D_LL} %{prefix}_d5, i64 {d3}, 3, 3\n"
        f"  %{prefix}_d7 = insertvalue {MEMREF4D_LL} %{prefix}_d6, i64 %{prefix}_s1, 4, 0\n"
        f"  %{prefix}_d8 = insertvalue {MEMREF4D_LL} %{prefix}_d7, i64 %{prefix}_s2, 4, 1\n"
        f"  %{prefix}_d9 = insertvalue {MEMREF4D_LL} %{prefix}_d8, i64 {d3}, 4, 2\n"
        f"  %{prefix}_desc = insertvalue {MEMREF4D_LL} %{prefix}_d9, i64 1, 4, 3\n"
        f"  %{prefix}_slot = alloca {MEMREF4D_LL}, align 8\n"
        f"  store {MEMREF4D_LL} %{prefix}_desc, ptr %{prefix}_slot, align 8\n"
    )

def _dim_prologue(names: list[str], dim_bits: int) -> tuple[str, str, str]:
    if dim_bits == 64:
        ll_args = ", ".join(f"i64 %{n}" for n in names)
        c_args = ", ".join(f"int64_t {n}" for n in names)
        return ll_args, "", c_args
    ll_args = ", ".join(f"i32 %{n}32" for n in names)
    conv = "".join(f"  %{n} = sext i32 %{n}32 to i64\n" for n in names)
    c_args = ", ".join(f"int {n}" for n in names)
    return ll_args, conv, c_args

def render_c_abi_shim_ir(
    export_name: str,
    kernel_kind: str,
    dtype: str = "u64",
    generalized: bool = False,
    dim_bits: int = 32,
) -> tuple[str, str]:
    """Return (llvm_ir_shim, c_header_declaration) matching exact C pointer & integer dimension types."""
    c_type = {"u64": "uint64_t", "f32": "float", "f64": "double"}.get(dtype, "double")
    ll_scalar = {"u64": "i64", "f32": "float", "f64": "double"}.get(dtype, "double")

    if kernel_kind == "gemm":
        ll_d, conv_d, c_d = _dim_prologue(["M", "N", "K"], dim_bits)
        if generalized or dtype in ("f32", "f64"):
            ir = (
                f"declare void @_mlir_ciface_gemm_kernel(ptr, ptr, ptr, {ll_scalar}, {ll_scalar})\n"
                f"define dso_local void @{export_name}(ptr %A, ptr %B, ptr %C, {ll_d}, {ll_scalar} %alpha, {ll_scalar} %beta) {{\n"
                "entry:\n" + conv_d
                + _pack_memref_ir("a", "%A", "%M", "%K")
                + _pack_memref_ir("b", "%B", "%K", "%N")
                + _pack_memref_ir("c", "%C", "%M", "%N")
                + f"  call void @_mlir_ciface_gemm_kernel(ptr %a_slot, ptr %b_slot, ptr %c_slot, {ll_scalar} %alpha, {ll_scalar} %beta)\n"
                + "  ret void\n}\n"
            )
            decl = f"void {export_name}(const {c_type} * restrict A, const {c_type} * restrict B, {c_type} * restrict C, {c_d}, {c_type} alpha, {c_type} beta);\n"
            return ir, decl
        ir = (
            "declare void @_mlir_ciface_gemm_kernel(ptr, ptr, ptr)\n"
            f"define dso_local void @{export_name}(ptr %A, ptr %B, ptr %C, {ll_d}) {{\n"
            "entry:\n" + conv_d
            + _pack_memref_ir("a", "%A", "%M", "%K")
            + _pack_memref_ir("b", "%B", "%K", "%N")
            + _pack_memref_ir("c", "%C", "%M", "%N")
            + "  call void @_mlir_ciface_gemm_kernel(ptr %a_slot, ptr %b_slot, ptr %c_slot)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const {c_type} * restrict A, const {c_type} * restrict B, {c_type} * restrict C, {c_d});\n"
        return ir, decl

    if kernel_kind in ("fused_rmsnorm_f64", "fused_rmsnorm_bf16", "fused_layernorm_f64", "fused_layernorm_bf16"):
        ll_d, conv_d, c_d = _dim_prologue(["Rows", "D"], dim_bits)
        is_bf16 = kernel_kind.endswith("_bf16")
        is_ln = "layernorm" in kernel_kind
        c_ptr_t = "uint16_t" if is_bf16 else "double"
        ll_eps_t = "float" if is_bf16 else "double"
        c_eps_t = "float" if is_bf16 else "double"
        ciface = f"_mlir_ciface_{kernel_kind}_kernel"
        if is_ln:
            ir = (
                f"declare void @{ciface}(ptr, ptr, ptr, ptr, {ll_eps_t})\n"
                f"define dso_local void @{export_name}(ptr %X, ptr %Gamma, ptr %Beta, ptr %Y, {ll_d}, {ll_eps_t} %eps) {{\n"
                "entry:\n" + conv_d
                + _pack_memref_ir("x", "%X", "%Rows", "%D")
                + _pack_memref1d_ir("g", "%Gamma", "%D")
                + _pack_memref1d_ir("b", "%Beta", "%D")
                + _pack_memref_ir("y", "%Y", "%Rows", "%D")
                + f"  call void @{ciface}(ptr %x_slot, ptr %g_slot, ptr %b_slot, ptr %y_slot, {ll_eps_t} %eps)\n"
                + "  ret void\n}\n"
            )
            decl = f"void {export_name}(const {c_ptr_t} * restrict X, const {c_ptr_t} * restrict Gamma, const {c_ptr_t} * restrict Beta, {c_ptr_t} * restrict Y, {c_d}, {c_eps_t} eps);\n"
        else:
            ir = (
                f"declare void @{ciface}(ptr, ptr, ptr, {ll_eps_t})\n"
                f"define dso_local void @{export_name}(ptr %X, ptr %Gamma, ptr %Y, {ll_d}, {ll_eps_t} %eps) {{\n"
                "entry:\n" + conv_d
                + _pack_memref_ir("x", "%X", "%Rows", "%D")
                + _pack_memref1d_ir("g", "%Gamma", "%D")
                + _pack_memref_ir("y", "%Y", "%Rows", "%D")
                + f"  call void @{ciface}(ptr %x_slot, ptr %g_slot, ptr %y_slot, {ll_eps_t} %eps)\n"
                + "  ret void\n}\n"
            )
            decl = f"void {export_name}(const {c_ptr_t} * restrict X, const {c_ptr_t} * restrict Gamma, {c_ptr_t} * restrict Y, {c_d}, {c_eps_t} eps);\n"
        return ir, decl

    if kernel_kind in ("fused_swiglu_f64", "fused_swiglu_bf16", "fused_geglu_f64", "fused_geglu_bf16"):
        ll_d, conv_d, c_d = _dim_prologue(["Rows", "D"], dim_bits)
        is_bf16 = kernel_kind.endswith("_bf16")
        c_ptr_t = "uint16_t" if is_bf16 else "double"
        ciface = f"_mlir_ciface_{kernel_kind}_kernel"
        ir = (
            f"declare void @{ciface}(ptr, ptr, ptr)\n"
            f"define dso_local void @{export_name}(ptr %Gate, ptr %Up, ptr %Y, {ll_d}) {{\n"
            "entry:\n" + conv_d
            + _pack_memref_ir("g", "%Gate", "%Rows", "%D")
            + _pack_memref_ir("u", "%Up", "%Rows", "%D")
            + _pack_memref_ir("y", "%Y", "%Rows", "%D")
            + f"  call void @{ciface}(ptr %g_slot, ptr %u_slot, ptr %y_slot)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const {c_ptr_t} * restrict Gate, const {c_ptr_t} * restrict Up, {c_ptr_t} * restrict Y, {c_d});\n"
        return ir, decl

    if kernel_kind in ("online_flash_gqa_f64", "online_flash_gqa_bf16"):
        ll_d, conv_d, c_d = _dim_prologue(["B", "Hq", "Hkv", "S", "D"], dim_bits)
        is_bf16 = kernel_kind.endswith("_bf16")
        c_ptr_t = "uint16_t" if is_bf16 else "double"
        ll_sc_t = "float" if is_bf16 else "double"
        c_sc_t = "float" if is_bf16 else "double"
        ciface = f"_mlir_ciface_{kernel_kind}_kernel"
        ir = (
            f"declare void @{ciface}(ptr, ptr, ptr, ptr, {ll_sc_t})\n"
            f"define dso_local void @{export_name}(ptr %Q, ptr %K, ptr %V, ptr %O, {ll_d}, {ll_sc_t} %scale) {{\n"
            "entry:\n" + conv_d
            + _pack_memref4d_ir("q", "%Q", "%B", "%Hq", "%S", "%D")
            + _pack_memref4d_ir("k", "%K", "%B", "%Hkv", "%S", "%D")
            + _pack_memref4d_ir("v", "%V", "%B", "%Hkv", "%S", "%D")
            + _pack_memref4d_ir("o", "%O", "%B", "%Hq", "%S", "%D")
            + f"  call void @{ciface}(ptr %q_slot, ptr %k_slot, ptr %v_slot, ptr %o_slot, {ll_sc_t} %scale)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const {c_ptr_t} * restrict Q, const {c_ptr_t} * restrict K, const {c_ptr_t} * restrict V, {c_ptr_t} * restrict O, {c_d}, {c_sc_t} scale);\n"
        return ir, decl

    if kernel_kind == "mla_absorbed_attention_f64":
        ll_d, conv_d, c_d = _dim_prologue(["BH", "S", "Dc", "Dv"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_mla_absorbed_attention_f64_kernel(ptr, ptr, ptr, ptr, double)\n"
            f"define dso_local void @{export_name}(ptr %Q_abs, ptr %C_kv, ptr %V, ptr %O, {ll_d}, double %scale) {{\n"
            "entry:\n" + conv_d
            + _pack_memref3d_ir("q", "%Q_abs", "%BH", "%S", "%Dc")
            + _pack_memref_ir("c", "%C_kv", "%S", "%Dc")
            + _pack_memref3d_ir("v", "%V", "%BH", "%S", "%Dv")
            + _pack_memref3d_ir("o", "%O", "%BH", "%S", "%Dv")
            + "  call void @_mlir_ciface_mla_absorbed_attention_f64_kernel(ptr %q_slot, ptr %c_slot, ptr %v_slot, ptr %o_slot, double %scale)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict Q_abs, const double * restrict C_kv, const double * restrict V, double * restrict O, {c_d}, double scale);\n"
        return ir, decl

    if kernel_kind == "batch_invariant_row_sum_f64":
        ll_d, conv_d, c_d = _dim_prologue(["B", "D"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_batch_invariant_row_sum_f64_kernel(ptr, ptr)\n"
            f"define dso_local void @{export_name}(ptr %X, ptr %Y, {ll_d}) {{\n"
            "entry:\n" + conv_d
            + _pack_memref_ir("x", "%X", "%B", "%D")
            + _pack_memref1d_ir("y", "%Y", "%B")
            + "  call void @_mlir_ciface_batch_invariant_row_sum_f64_kernel(ptr %x_slot, ptr %y_slot)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict X, double * restrict Y, {c_d});\n"
        return ir, decl

    if kernel_kind == "certified_adaptive_sparse_attn_f64":
        ll_d, conv_d, c_d = _dim_prologue(["BH", "S", "D"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_certified_adaptive_sparse_attn_f64_kernel(ptr, ptr, ptr, ptr, double, double)\n"
            f"define dso_local void @{export_name}(ptr %Q, ptr %K, ptr %V, ptr %O, {ll_d}, double %scale, double %prune_threshold) {{\n"
            "entry:\n" + conv_d
            + _pack_memref3d_ir("q", "%Q", "%BH", "%S", "%D")
            + _pack_memref3d_ir("k", "%K", "%BH", "%S", "%D")
            + _pack_memref3d_ir("v", "%V", "%BH", "%S", "%D")
            + _pack_memref3d_ir("o", "%O", "%BH", "%S", "%D")
            + "  call void @_mlir_ciface_certified_adaptive_sparse_attn_f64_kernel(ptr %q_slot, ptr %k_slot, ptr %v_slot, ptr %o_slot, double %scale, double %prune_threshold)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict Q, const double * restrict K, const double * restrict V, double * restrict O, {c_d}, double scale, double prune_threshold);\n"
        return ir, decl

    if kernel_kind == "paged_kv_gqa_attention_f64":
        ll_d, conv_d, c_d = _dim_prologue(["B", "Hq", "Hkv", "NumBlocks", "BlockSize", "MaxBlocks", "D"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_paged_kv_gqa_attention_f64_kernel(ptr, ptr, ptr, ptr, ptr, ptr, double)\n"
            f"define dso_local void @{export_name}(ptr %Q, ptr %K_cache, ptr %V_cache, ptr %BlockTables, ptr %ContextLens, ptr %O, {ll_d}, double %scale) {{\n"
            "entry:\n" + conv_d
            + _pack_memref3d_ir("q", "%Q", "%B", "%Hq", "%D")
            + _pack_memref4d_ir("kc", "%K_cache", "%NumBlocks", "%Hkv", "%BlockSize", "%D")
            + _pack_memref4d_ir("vc", "%V_cache", "%NumBlocks", "%Hkv", "%BlockSize", "%D")
            + _pack_memref_ir("bt", "%BlockTables", "%B", "%MaxBlocks")
            + _pack_memref1d_ir("cl", "%ContextLens", "%B")
            + _pack_memref3d_ir("o", "%O", "%B", "%Hq", "%D")
            + "  call void @_mlir_ciface_paged_kv_gqa_attention_f64_kernel(ptr %q_slot, ptr %kc_slot, ptr %vc_slot, ptr %bt_slot, ptr %cl_slot, ptr %o_slot, double %scale)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict Q, const double * restrict K_cache, const double * restrict V_cache, const int32_t * restrict BlockTables, const int32_t * restrict ContextLens, double * restrict O, {c_d}, double scale);\n"
        return ir, decl

    if kernel_kind == "speculative_tree_attention_f64":
        ll_d, conv_d, c_d = _dim_prologue(["BH", "S", "D"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_speculative_tree_attention_f64_kernel(ptr, ptr, ptr, ptr, ptr, double)\n"
            f"define dso_local void @{export_name}(ptr %Q, ptr %K, ptr %V, ptr %TreeMask, ptr %O, {ll_d}, double %scale) {{\n"
            "entry:\n" + conv_d
            + _pack_memref3d_ir("q", "%Q", "%BH", "%S", "%D")
            + _pack_memref3d_ir("k", "%K", "%BH", "%S", "%D")
            + _pack_memref3d_ir("v", "%V", "%BH", "%S", "%D")
            + _pack_memref_ir("m", "%TreeMask", "%S", "%S")
            + _pack_memref3d_ir("o", "%O", "%BH", "%S", "%D")
            + "  call void @_mlir_ciface_speculative_tree_attention_f64_kernel(ptr %q_slot, ptr %k_slot, ptr %v_slot, ptr %m_slot, ptr %o_slot, double %scale)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict Q, const double * restrict K, const double * restrict V, const uint8_t * restrict TreeMask, double * restrict O, {c_d}, double scale);\n"
        return ir, decl

    if kernel_kind == "hadamard_fwht_f64":
        ll_d, conv_d, c_d = _dim_prologue(["Rows", "D"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_hadamard_fwht_f64_kernel(ptr, ptr, double)\n"
            f"define dso_local void @{export_name}(ptr %X, ptr %Y, {ll_d}, double %inv_sqrt_d) {{\n"
            "entry:\n" + conv_d
            + _pack_memref_ir("x", "%X", "%Rows", "%D")
            + _pack_memref_ir("y", "%Y", "%Rows", "%D")
            + "  call void @_mlir_ciface_hadamard_fwht_f64_kernel(ptr %x_slot, ptr %y_slot, double %inv_sqrt_d)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict X, double * restrict Y, {c_d}, double inv_sqrt_d);\n"
        return ir, decl

    if kernel_kind == "mxfp4_gemm_f32":
        ll_d, conv_d, c_d = _dim_prologue(["M", "N", "Khalf"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_mxfp4_gemm_f32_kernel(ptr, ptr, ptr, ptr, float, float)\n"
            f"define dso_local void @{export_name}(ptr %A, ptr %BT, ptr %C, ptr %LUT, {ll_d}, float %alpha, float %beta) {{\n"
            "entry:\n" + conv_d
            + _pack_memref_ir("a", "%A", "%M", "%Khalf")
            + _pack_memref_ir("b", "%BT", "%N", "%Khalf")
            + _pack_memref_ir("c", "%C", "%M", "%N")
            + _pack_memref1d_ir("l", "%LUT", "16")
            + "  call void @_mlir_ciface_mxfp4_gemm_f32_kernel(ptr %a_slot, ptr %b_slot, ptr %c_slot, ptr %l_slot, float %alpha, float %beta)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const uint8_t * restrict A, const uint8_t * restrict BT, float * restrict C, const float * restrict LUT, {c_d}, float alpha, float beta);\n"
        return ir, decl

    if kernel_kind in ("rope_4d_f64", "rope_4d_bf16"):
        ll_d, conv_d, c_d = _dim_prologue(["B", "H", "S", "D"], dim_bits)
        is_bf16 = kernel_kind.endswith("_bf16")
        c_ptr_t = "uint16_t" if is_bf16 else "double"
        ciface = f"_mlir_ciface_{kernel_kind}_kernel"
        ir = (
            f"declare void @{ciface}(ptr, ptr, ptr, ptr)\n"
            f"define dso_local void @{export_name}(ptr %X, ptr %Cos, ptr %Sin, ptr %Out, {ll_d}) {{\n"
            "entry:\n" + conv_d
            + "  %halfD = udiv i64 %D, 2\n"
            + _pack_memref4d_ir("x", "%X", "%B", "%H", "%S", "%D")
            + _pack_memref_ir("c", "%Cos", "%S", "%halfD")
            + _pack_memref_ir("s", "%Sin", "%S", "%halfD")
            + _pack_memref4d_ir("o", "%Out", "%B", "%H", "%S", "%D")
            + f"  call void @{ciface}(ptr %x_slot, ptr %c_slot, ptr %s_slot, ptr %o_slot)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const {c_ptr_t} * restrict X, const {c_ptr_t} * restrict Cos, const {c_ptr_t} * restrict Sin, {c_ptr_t} * restrict Out, {c_d});\n"
        return ir, decl

    if kernel_kind in ("fp8_e4m3_gemm", "fp8_e5m2_gemm"):
        ll_d, conv_d, c_d = _dim_prologue(["M", "N", "K"], dim_bits)
        ciface = f"_mlir_ciface_{kernel_kind}_f32_kernel"
        ir = (
            f"declare void @{ciface}(ptr, ptr, ptr, ptr, float, float)\n"
            f"define dso_local void @{export_name}(ptr %A, ptr %B, ptr %C, ptr %LUT, {ll_d}, float %alpha, float %beta) {{\n"
            "entry:\n" + conv_d
            + _pack_memref_ir("a", "%A", "%M", "%K")
            + _pack_memref_ir("b", "%B", "%K", "%N")
            + _pack_memref_ir("c", "%C", "%M", "%N")
            + _pack_memref1d_ir("l", "%LUT", "256")
            + f"  call void @{ciface}(ptr %a_slot, ptr %b_slot, ptr %c_slot, ptr %l_slot, float %alpha, float %beta)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const uint8_t * restrict A, const uint8_t * restrict B, float * restrict C, const float * restrict LUT, {c_d}, float alpha, float beta);\n"
        return ir, decl

    if kernel_kind == "speculative_tree_attention_f64":
        ll_d, conv_d, c_d = _dim_prologue(["BH", "S", "D"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_speculative_tree_attention_f64_kernel(ptr, ptr, ptr, ptr, ptr, double)\n"
            f"define dso_local void @{export_name}(ptr %Q, ptr %K, ptr %V, ptr %TreeMask, ptr %O, {ll_d}, double %scale) {{\n"
            "entry:\n" + conv_d
            + _pack_memref3d_ir("q", "%Q", "%BH", "%S", "%D")
            + _pack_memref3d_ir("k", "%K", "%BH", "%S", "%D")
            + _pack_memref3d_ir("v", "%V", "%BH", "%S", "%D")
            + _pack_memref_ir("m", "%TreeMask", "%S", "%S")
            + _pack_memref3d_ir("o", "%O", "%BH", "%S", "%D")
            + "  call void @_mlir_ciface_speculative_tree_attention_f64_kernel(ptr %q_slot, ptr %k_slot, ptr %v_slot, ptr %m_slot, ptr %o_slot, double %scale)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict Q, const double * restrict K, const double * restrict V, const uint8_t * restrict TreeMask, double * restrict O, {c_d}, double scale);\n"
        return ir, decl

    if kernel_kind == "batched_mha_attention_bf16":
        ll_d, conv_d, c_d = _dim_prologue(["BH", "S", "D"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_batched_mha_fused_attention_bf16_kernel(ptr, ptr, ptr, ptr, float)\n"
            f"define dso_local void @{export_name}(ptr %Q, ptr %K, ptr %V, ptr %O, {ll_d}, float %scale) {{\n"
            "entry:\n" + conv_d
            + _pack_memref3d_ir("q", "%Q", "%BH", "%S", "%D")
            + _pack_memref3d_ir("k", "%K", "%BH", "%S", "%D")
            + _pack_memref3d_ir("v", "%V", "%BH", "%S", "%D")
            + _pack_memref3d_ir("o", "%O", "%BH", "%S", "%D")
            + "  call void @_mlir_ciface_batched_mha_fused_attention_bf16_kernel(ptr %q_slot, ptr %k_slot, ptr %v_slot, ptr %o_slot, float %scale)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const uint16_t * restrict Q, const uint16_t * restrict K, const uint16_t * restrict V, uint16_t * restrict O, {c_d}, float scale);\n"
        return ir, decl

    if kernel_kind == "batched_mha_attention":
        ll_d, conv_d, c_d = _dim_prologue(["BH", "S", "D"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_batched_mha_fused_attention_kernel(ptr, ptr, ptr, ptr, double)\n"
            f"define dso_local void @{export_name}(ptr %Q, ptr %K, ptr %V, ptr %O, {ll_d}, double %scale) {{\n"
            "entry:\n" + conv_d
            + _pack_memref3d_ir("q", "%Q", "%BH", "%S", "%D")
            + _pack_memref3d_ir("k", "%K", "%BH", "%S", "%D")
            + _pack_memref3d_ir("v", "%V", "%BH", "%S", "%D")
            + _pack_memref3d_ir("o", "%O", "%BH", "%S", "%D")
            + "  call void @_mlir_ciface_batched_mha_fused_attention_kernel(ptr %q_slot, ptr %k_slot, ptr %v_slot, ptr %o_slot, double %scale)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict Q, const double * restrict K, const double * restrict V, double * restrict O, {c_d}, double scale);\n"
        return ir, decl

    if kernel_kind == "bf16_gemm":
        ll_d, conv_d, c_d = _dim_prologue(["M", "N", "K"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_bf16_gemm_f32_kernel(ptr, ptr, ptr, float, float)\n"
            f"define dso_local void @{export_name}(ptr %A, ptr %B, ptr %C, {ll_d}, float %alpha, float %beta) {{\n"
            "entry:\n" + conv_d
            + _pack_memref_ir("a", "%A", "%M", "%K")
            + _pack_memref_ir("b", "%B", "%K", "%N")
            + _pack_memref_ir("c", "%C", "%M", "%N")
            + "  call void @_mlir_ciface_bf16_gemm_f32_kernel(ptr %a_slot, ptr %b_slot, ptr %c_slot, float %alpha, float %beta)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const uint16_t * restrict A, const uint16_t * restrict B, float * restrict C, {c_d}, float alpha, float beta);\n"
        return ir, decl

    if kernel_kind == "vnni_int8_gemm":
        ll_d, conv_d, c_d = _dim_prologue(["M", "N", "K"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_vnni_int8_gemm_kernel(ptr, ptr, ptr)\n"
            f"define dso_local void @{export_name}(ptr %A, ptr %B, ptr %C, {ll_d}) {{\n"
            "entry:\n" + conv_d
            + _pack_memref_ir("a", "%A", "%M", "%K")
            + _pack_memref_ir("b", "%B", "%K", "%N")
            + _pack_memref_ir("c", "%C", "%M", "%N")
            + "  call void @_mlir_ciface_vnni_int8_gemm_kernel(ptr %a_slot, ptr %b_slot, ptr %c_slot)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const int8_t * restrict A, const int8_t * restrict B, int32_t * restrict C, {c_d});\n"
        return ir, decl

    if kernel_kind == "transpose_2d":
        ll_d, conv_d, c_d = _dim_prologue(["M", "N"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_transpose_kernel(ptr, ptr)\n"
            f"define dso_local void @{export_name}(ptr %A, ptr %B, {ll_d}) {{\n"
            "entry:\n" + conv_d
            + _pack_memref_ir("a", "%A", "%M", "%N")
            + _pack_memref_ir("b", "%B", "%N", "%M")
            + "  call void @_mlir_ciface_transpose_kernel(ptr %a_slot, ptr %b_slot)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict A, double * restrict B, {c_d});\n"
        return ir, decl

    if kernel_kind == "conv2d":
        ll_d, conv_d, c_d = _dim_prologue(["Hout", "Wout", "Win", "Kh", "Kw"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_conv2d_kernel(ptr, ptr, ptr)\n"
            f"define dso_local void @{export_name}(ptr %In, ptr %K, ptr %Out, {ll_d}) {{\n"
            "entry:\n" + conv_d
            + "  %Hin = add i64 %Hout, %Kh\n"
            + _pack_memref_ir("in", "%In", "%Hin", "%Win")
            + _pack_memref_ir("k", "%K", "%Kh", "%Kw")
            + _pack_memref_ir("out", "%Out", "%Hout", "%Wout")
            + "  call void @_mlir_ciface_conv2d_kernel(ptr %in_slot, ptr %k_slot, ptr %out_slot)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict In, const double * restrict K, double * restrict Out, {c_d});\n"
        return ir, decl

    if kernel_kind == "conv2d_bias_relu":
        ll_d, conv_d, c_d = _dim_prologue(["Hout", "Wout", "Win", "Kh", "Kw"], dim_bits)
        ir = (
            "declare void @_mlir_ciface_conv2d_bias_relu_kernel(ptr, ptr, double, ptr)\n"
            f"define dso_local void @{export_name}(ptr %In, ptr %K, ptr %Out, {ll_d}, double %bias) {{\n"
            "entry:\n" + conv_d
            + "  %Hin = add i64 %Hout, %Kh\n"
            + _pack_memref_ir("in", "%In", "%Hin", "%Win")
            + _pack_memref_ir("k", "%K", "%Kh", "%Kw")
            + _pack_memref_ir("out", "%Out", "%Hout", "%Wout")
            + "  call void @_mlir_ciface_conv2d_bias_relu_kernel(ptr %in_slot, ptr %k_slot, double %bias, ptr %out_slot)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict In, const double * restrict K, double * restrict Out, {c_d}, double bias);\n"
        return ir, decl

    if kernel_kind in ("maxpool2d", "avgpool2d"):
        pmode = "max" if kernel_kind == "maxpool2d" else "avg"
        ll_d, conv_d, c_d = _dim_prologue(["Hin", "Win", "Hout", "Wout", "Kh", "Kw", "stride"], dim_bits)
        ir = (
            f"declare void @_mlir_ciface_{pmode}pool2d_kernel(ptr, ptr, i64, i64, i64)\n"
            f"define dso_local void @{export_name}(ptr %In, ptr %Out, {ll_d}) {{\n"
            "entry:\n" + conv_d
            + _pack_memref_ir("in", "%In", "%Hin", "%Win")
            + _pack_memref_ir("out", "%Out", "%Hout", "%Wout")
            + f"  call void @_mlir_ciface_{pmode}pool2d_kernel(ptr %in_slot, ptr %out_slot, i64 %Kh, i64 %Kw, i64 %stride)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict In, double * restrict Out, {c_d});\n"
        return ir, decl

    raise ValueError(f"UNSUPPORTED_SHIM_KERNEL: {kernel_kind}")

def attach_c_abi_shim(
    so_path: str | pathlib.Path,
    export_name: str,
    kernel_kind: str,
    dtype: str = "u64",
    generalized: bool = False,
    dim_bits: int = 32,
) -> str:
    """Link C-ABI shim + core object file into a single standalone shared object and return C header declaration."""
    from frontend.array_compiler import run
    so_p = pathlib.Path(so_path)
    core_obj = so_p.with_suffix(".o") if so_p.with_suffix(".o").is_file() else (so_p.parent / "optimized.o")
    if not core_obj.is_file():
        raise FileNotFoundError(f"CORE_OBJECT_NOT_FOUND: {core_obj}")
    shim_ll = so_p.with_suffix(".shim.ll")
    shim_o = so_p.with_suffix(".shim.o")
    ir_txt, c_decl = render_c_abi_shim_ir(export_name, kernel_kind, dtype=dtype, generalized=generalized, dim_bits=dim_bits)
    shim_ll.write_text(ir_txt, encoding="utf-8")
    run(["llc-22", "-O3", "-mcpu=tigerlake", "-relocation-model=pic", "-filetype=obj", shim_ll, "-o", shim_o])
    link_flags = ["-lm"] if (kernel_kind in ("batched_mha_attention", "batched_mha_attention_bf16", "rope_4d_bf16", "speculative_tree_attention_f64", "paged_kv_gqa_attention_f64", "certified_adaptive_sparse_attn_f64", "mla_absorbed_attention_f64") or kernel_kind.startswith("fused_") or kernel_kind.startswith("online_flash_gqa")) else ["-nostdlib", "-Wl,--no-undefined"]
    run([
        "clang-22", "-shared", *link_flags,
        "-Wl,--hash-style=both", "-Wl,-z,noexecstack", "-Wl,-z,relro",
        shim_o, core_obj, "-o", so_p,
    ])
    shim_ll.unlink(missing_ok=True)
    shim_o.unlink(missing_ok=True)
    return c_decl
