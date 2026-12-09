"""TASK-02: Native C-ABI Wrapper Generator (hides MLIR MemRef2D behind standard C pointer signatures)."""
import pathlib

MEMREF2D_LL = "{ ptr, ptr, i64, [2 x i64], [2 x i64] }"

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

def render_c_abi_shim_ir(
    export_name: str,
    kernel_kind: str,
    dtype: str = "u64",
    generalized: bool = False,
) -> tuple[str, str]:
    """Return (llvm_ir_shim, c_header_declaration) exposing standard C pointer ABI."""
    c_type = {"u64": "uint64_t", "f32": "float", "f64": "double"}.get(dtype, "double")
    ll_scalar = {"u64": "i64", "f32": "float", "f64": "double"}.get(dtype, "double")

    if kernel_kind == "gemm":
        if generalized or dtype in ("f32", "f64"):
            ir = (
                f"declare void @_mlir_ciface_gemm_kernel(ptr, ptr, ptr, {ll_scalar}, {ll_scalar})\n"
                f"define dso_local void @{export_name}(ptr %A, ptr %B, ptr %C, i32 %M32, i32 %N32, i32 %K32, {ll_scalar} %alpha, {ll_scalar} %beta) {{\n"
                "entry:\n  %M = sext i32 %M32 to i64\n  %N = sext i32 %N32 to i64\n  %K = sext i32 %K32 to i64\n"
                + _pack_memref_ir("a", "%A", "%M", "%K")
                + _pack_memref_ir("b", "%B", "%K", "%N")
                + _pack_memref_ir("c", "%C", "%M", "%N")
                + f"  call void @_mlir_ciface_gemm_kernel(ptr %a_slot, ptr %b_slot, ptr %c_slot, {ll_scalar} %alpha, {ll_scalar} %beta)\n"
                + "  ret void\n}\n"
            )
            decl = f"void {export_name}(const {c_type} * restrict A, const {c_type} * restrict B, {c_type} * restrict C, int M, int N, int K, {c_type} alpha, {c_type} beta);\n"
            return ir, decl
        ir = (
            "declare void @_mlir_ciface_gemm_kernel(ptr, ptr, ptr)\n"
            f"define dso_local void @{export_name}(ptr %A, ptr %B, ptr %C, i32 %M32, i32 %N32, i32 %K32) {{\n"
            "entry:\n  %M = sext i32 %M32 to i64\n  %N = sext i32 %N32 to i64\n  %K = sext i32 %K32 to i64\n"
            + _pack_memref_ir("a", "%A", "%M", "%K")
            + _pack_memref_ir("b", "%B", "%K", "%N")
            + _pack_memref_ir("c", "%C", "%M", "%N")
            + "  call void @_mlir_ciface_gemm_kernel(ptr %a_slot, ptr %b_slot, ptr %c_slot)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const {c_type} * restrict A, const {c_type} * restrict B, {c_type} * restrict C, int M, int N, int K);\n"
        return ir, decl

    if kernel_kind == "transpose_2d":
        ir = (
            "declare void @_mlir_ciface_transpose_kernel(ptr, ptr)\n"
            f"define dso_local void @{export_name}(ptr %A, ptr %B, i32 %M32, i32 %N32) {{\n"
            "entry:\n  %M = sext i32 %M32 to i64\n  %N = sext i32 %N32 to i64\n"
            + _pack_memref_ir("a", "%A", "%M", "%N")
            + _pack_memref_ir("b", "%B", "%N", "%M")
            + "  call void @_mlir_ciface_transpose_kernel(ptr %a_slot, ptr %b_slot)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict A, double * restrict B, int M, int N);\n"
        return ir, decl

    if kernel_kind == "conv2d":
        ir = (
            "declare void @_mlir_ciface_conv2d_kernel(ptr, ptr, ptr)\n"
            f"define dso_local void @{export_name}(ptr %In, ptr %K, ptr %Out, i32 %Hout32, i32 %Wout32, i32 %Win32, i32 %Kh32, i32 %Kw32) {{\n"
            "entry:\n  %Hout = sext i32 %Hout32 to i64\n  %Wout = sext i32 %Wout32 to i64\n  %Win = sext i32 %Win32 to i64\n  %Kh = sext i32 %Kh32 to i64\n  %Kw = sext i32 %Kw32 to i64\n  %Hin = add i64 %Hout, %Kh\n"
            + _pack_memref_ir("in", "%In", "%Hin", "%Win")
            + _pack_memref_ir("k", "%K", "%Kh", "%Kw")
            + _pack_memref_ir("out", "%Out", "%Hout", "%Wout")
            + "  call void @_mlir_ciface_conv2d_kernel(ptr %in_slot, ptr %k_slot, ptr %out_slot)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict In, const double * restrict K, double * restrict Out, int Hout, int Wout, int Win, int Kh, int Kw);\n"
        return ir, decl

    if kernel_kind == "conv2d_bias_relu":
        ir = (
            "declare void @_mlir_ciface_conv2d_bias_relu_kernel(ptr, ptr, double, ptr)\n"
            f"define dso_local void @{export_name}(ptr %In, ptr %K, ptr %Out, i32 %Hout32, i32 %Wout32, i32 %Win32, i32 %Kh32, i32 %Kw32, double %bias) {{\n"
            "entry:\n  %Hout = sext i32 %Hout32 to i64\n  %Wout = sext i32 %Wout32 to i64\n  %Win = sext i32 %Win32 to i64\n  %Kh = sext i32 %Kh32 to i64\n  %Kw = sext i32 %Kw32 to i64\n  %Hin = add i64 %Hout, %Kh\n"
            + _pack_memref_ir("in", "%In", "%Hin", "%Win")
            + _pack_memref_ir("k", "%K", "%Kh", "%Kw")
            + _pack_memref_ir("out", "%Out", "%Hout", "%Wout")
            + "  call void @_mlir_ciface_conv2d_bias_relu_kernel(ptr %in_slot, ptr %k_slot, double %bias, ptr %out_slot)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict In, const double * restrict K, double * restrict Out, int Hout, int Wout, int Win, int Kh, int Kw, double bias);\n"
        return ir, decl

    if kernel_kind in ("maxpool2d", "avgpool2d"):
        pmode = "max" if kernel_kind == "maxpool2d" else "avg"
        ir = (
            f"declare void @_mlir_ciface_{pmode}pool2d_kernel(ptr, ptr, i64, i64, i64)\n"
            f"define dso_local void @{export_name}(ptr %In, ptr %Out, i32 %Hin32, i32 %Win32, i32 %Hout32, i32 %Wout32, i32 %Kh32, i32 %Kw32, i32 %stride32) {{\n"
            "entry:\n  %Hin = sext i32 %Hin32 to i64\n  %Win = sext i32 %Win32 to i64\n  %Hout = sext i32 %Hout32 to i64\n  %Wout = sext i32 %Wout32 to i64\n  %Kh = sext i32 %Kh32 to i64\n  %Kw = sext i32 %Kw32 to i64\n  %stride = sext i32 %stride32 to i64\n"
            + _pack_memref_ir("in", "%In", "%Hin", "%Win")
            + _pack_memref_ir("out", "%Out", "%Hout", "%Wout")
            + f"  call void @_mlir_ciface_{pmode}pool2d_kernel(ptr %in_slot, ptr %out_slot, i64 %Kh, i64 %Kw, i64 %stride)\n"
            + "  ret void\n}\n"
        )
        decl = f"void {export_name}(const double * restrict In, double * restrict Out, int Hin, int Win, int Hout, int Wout, int Kh, int Kw, int stride);\n"
        return ir, decl

    raise ValueError(f"UNSUPPORTED_SHIM_KERNEL: {kernel_kind}")

def attach_c_abi_shim(so_path: str | pathlib.Path, export_name: str, kernel_kind: str, dtype: str = "u64", generalized: bool = False) -> str:
    """Link C-ABI shim + core object file into a single standalone shared object and return C header declaration."""
    from frontend.array_compiler import run
    so_p = pathlib.Path(so_path)
    core_obj = so_p.parent / "optimized.o"
    if not core_obj.is_file():
        raise FileNotFoundError(f"CORE_OBJECT_NOT_FOUND: {core_obj}")
    shim_ll = so_p.with_suffix(".shim.ll")
    shim_o = so_p.with_suffix(".shim.o")
    ir_txt, c_decl = render_c_abi_shim_ir(export_name, kernel_kind, dtype=dtype, generalized=generalized)
    shim_ll.write_text(ir_txt, encoding="utf-8")
    run(["llc-22", "-O3", "-mcpu=tigerlake", "-relocation-model=pic", "-filetype=obj", shim_ll, "-o", shim_o])
    run([
        "clang-22", "-shared", "-nostdlib", "-Wl,--no-undefined",
        "-Wl,--hash-style=both", "-Wl,-z,noexecstack", "-Wl,-z,relro",
        shim_o, core_obj, "-o", so_p,
    ])
    shim_ll.unlink(missing_ok=True)
    shim_o.unlink(missing_ok=True)
    return c_decl
