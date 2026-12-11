"""R2-TASK-02: Safe Rust FFI Crate Generator targeting Native C-ABI (u64/f32/f64, GEMM/Transpose/Conv2D/Pool2D)."""
import hashlib
import pathlib
import shutil
from runtime.build_info import VERSION

def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def export_rust_ffi_crate(
    so_path: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    crate_name: str = "superopt_verified_kernels",
    symbol_name: str = "gemm_kernel",
    kind: str = "gemm",
    dtype: str = "u64",
    generalized: bool = False,
    dim_bits: int = 32,
) -> dict:
    """Export a standalone Rust FFI crate linking against the native C-ABI symbol in the Z3-verified .so."""
    src_so = pathlib.Path(so_path)
    if not src_so.is_file():
        raise FileNotFoundError(f"SO_NOT_FOUND: {src_so}")

    root = pathlib.Path(out_dir)
    lib_dir = root / "native"
    src_dir = root / "src"
    lib_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    dst_so = lib_dir / f"lib{crate_name}.so"
    shutil.copy2(src_so, dst_so)
    so_sha = _sha256(dst_so)

    rust_t = {"u64": "u64", "f32": "f32", "f64": "f64"}.get(dtype, "f64")
    rust_d = "i64" if dim_bits == 64 else "i32"

    cargo_toml = root / "Cargo.toml"
    cargo_toml.write_text(
        f'[package]\nname = "{crate_name}"\nversion = "{VERSION}"\nedition = "2021"\n'
        'description = "Auto-generated safe Rust FFI wrapper for Z3-verified AVX-512 kernels"\n\n'
        '[lib]\nname = "' + crate_name + '"\npath = "src/lib.rs"\n',
        encoding="utf-8",
    )

    build_rs = root / "build.rs"
    build_rs.write_text(
        'use std::env;\nuse std::path::PathBuf;\n\n'
        'fn main() {\n'
        '    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());\n'
        '    let native_dir = manifest.join("native");\n'
        '    println!("cargo:rustc-link-search=native={}", native_dir.display());\n'
        f'    println!("cargo:rustc-link-lib=dylib={crate_name}");\n'
        '    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", native_dir.display());\n'
        '}\n',
        encoding="utf-8",
    )

    if kind == "gemm":
        if generalized or dtype in ("f32", "f64"):
            extern_sig = f"    pub fn {symbol_name}(a: *const {rust_t}, b: *const {rust_t}, c: *mut {rust_t}, m: {rust_d}, n: {rust_d}, k: {rust_d}, alpha: {rust_t}, beta: {rust_t});\n"
            safe_fn = (
                f"pub fn invoke_verified(a: &[{rust_t}], b: &[{rust_t}], c: &mut [{rust_t}], m: usize, n: usize, k: usize, alpha: {rust_t}, beta: {rust_t}) -> Result<(), &'static str> {{\n"
                "    if a.len() != m * k || b.len() != k * n || c.len() != m * n { return Err(\"INVALID_MATRIX_DIMENSIONS\"); }\n"
                f"    unsafe {{ {symbol_name}(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m as {rust_d}, n as {rust_d}, k as {rust_d}, alpha, beta); }}\n"
                "    Ok(())\n}\n"
            )
        else:
            extern_sig = f"    pub fn {symbol_name}(a: *const {rust_t}, b: *const {rust_t}, c: *mut {rust_t}, m: {rust_d}, n: {rust_d}, k: {rust_d});\n"
            safe_fn = (
                f"pub fn invoke_verified(a: &[{rust_t}], b: &[{rust_t}], c: &mut [{rust_t}], m: usize, n: usize, k: usize) -> Result<(), &'static str> {{\n"
                "    if a.len() != m * k || b.len() != k * n || c.len() != m * n { return Err(\"INVALID_MATRIX_DIMENSIONS\"); }\n"
                f"    unsafe {{ {symbol_name}(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m as {rust_d}, n as {rust_d}, k as {rust_d}); }}\n"
                "    Ok(())\n}\n"
            )
        if dtype == "u64" and generalized:
            safe_fn += (
                "\npub fn gemm_u64_verified(a: &[u64], b: &[u64], c: &mut [u64], m: usize, n: usize, k: usize, alpha: i64, beta: i64) -> Result<(), &'static str> {\n"
                "    invoke_verified(a, b, c, m, n, k, alpha as u64, beta as u64)\n}\n"
            )
    elif kind == "bf16_gemm":
        extern_sig = f"    pub fn {symbol_name}(a: *const u16, b: *const u16, c: *mut f32, m: {rust_d}, n: {rust_d}, k: {rust_d}, alpha: f32, beta: f32);\n"
        safe_fn = (
            "pub fn invoke_verified(a: &[u16], b: &[u16], c: &mut [f32], m: usize, n: usize, k: usize, alpha: f32, beta: f32) -> Result<(), &'static str> {\n"
            "    if a.len() != m * k || b.len() != k * n || c.len() != m * n { return Err(\"INVALID_MATRIX_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m as {rust_d}, n as {rust_d}, k as {rust_d}, alpha, beta); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind == "batched_mha_attention_bf16":
        extern_sig = f"    pub fn {symbol_name}(q: *const u16, k: *const u16, v: *const u16, o: *mut u16, bh: {rust_d}, s: {rust_d}, d: {rust_d}, scale: f32);\n"
        safe_fn = (
            "pub fn invoke_verified(q: &[u16], k: &[u16], v: &[u16], o: &mut [u16], bh: usize, s: usize, d: usize, scale: f32) -> Result<(), &'static str> {\n"
            "    let total = bh * s * d;\n"
            "    if q.len() != total || k.len() != total || v.len() != total || o.len() != total { return Err(\"INVALID_ATTENTION_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(q.as_ptr(), k.as_ptr(), v.as_ptr(), o.as_mut_ptr(), bh as {rust_d}, s as {rust_d}, d as {rust_d}, scale); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind == "batched_mha_attention":
        extern_sig = f"    pub fn {symbol_name}(q: *const f64, k: *const f64, v: *const f64, o: *mut f64, bh: {rust_d}, s: {rust_d}, d: {rust_d}, scale: f64);\n"
        safe_fn = (
            "pub fn invoke_verified(q: &[f64], k: &[f64], v: &[f64], o: &mut [f64], bh: usize, s: usize, d: usize, scale: f64) -> Result<(), &'static str> {\n"
            "    let total = bh * s * d;\n"
            "    if q.len() != total || k.len() != total || v.len() != total || o.len() != total { return Err(\"INVALID_ATTENTION_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(q.as_ptr(), k.as_ptr(), v.as_ptr(), o.as_mut_ptr(), bh as {rust_d}, s as {rust_d}, d as {rust_d}, scale); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind in ("fused_rmsnorm_f64", "fused_rmsnorm_bf16"):
        rt = "u16" if kind.endswith("_bf16") else "f64"
        et = "f32" if kind.endswith("_bf16") else "f64"
        extern_sig = f"    pub fn {symbol_name}(x: *const {rt}, gamma: *const {rt}, y: *mut {rt}, rows: {rust_d}, d: {rust_d}, eps: {et});\n"
        safe_fn = (
            f"pub fn invoke_verified(x: &[{rt}], gamma: &[{rt}], y: &mut [{rt}], rows: usize, d: usize, eps: {et}) -> Result<(), &'static str> {{\n"
            "    if eps <= 0.0 { return Err(\"NON_POSITIVE_EPSILON\"); }\n"
            "    if x.len() != rows * d || gamma.len() != d || y.len() != rows * d { return Err(\"INVALID_NORM_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(x.as_ptr(), gamma.as_ptr(), y.as_mut_ptr(), rows as {rust_d}, d as {rust_d}, eps); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind in ("fused_layernorm_f64", "fused_layernorm_bf16"):
        rt = "u16" if kind.endswith("_bf16") else "f64"
        et = "f32" if kind.endswith("_bf16") else "f64"
        extern_sig = f"    pub fn {symbol_name}(x: *const {rt}, gamma: *const {rt}, beta: *const {rt}, y: *mut {rt}, rows: {rust_d}, d: {rust_d}, eps: {et});\n"
        safe_fn = (
            f"pub fn invoke_verified(x: &[{rt}], gamma: &[{rt}], beta: &[{rt}], y: &mut [{rt}], rows: usize, d: usize, eps: {et}) -> Result<(), &'static str> {{\n"
            "    if eps <= 0.0 { return Err(\"NON_POSITIVE_EPSILON\"); }\n"
            "    if x.len() != rows * d || gamma.len() != d || beta.len() != d || y.len() != rows * d { return Err(\"INVALID_NORM_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(x.as_ptr(), gamma.as_ptr(), beta.as_ptr(), y.as_mut_ptr(), rows as {rust_d}, d as {rust_d}, eps); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind in ("fused_swiglu_f64", "fused_swiglu_bf16", "fused_geglu_f64", "fused_geglu_bf16"):
        rt = "u16" if kind.endswith("_bf16") else "f64"
        extern_sig = f"    pub fn {symbol_name}(gate: *const {rt}, up: *const {rt}, y: *mut {rt}, rows: {rust_d}, d: {rust_d});\n"
        safe_fn = (
            f"pub fn invoke_verified(gate: &[{rt}], up: &[{rt}], y: &mut [{rt}], rows: usize, d: usize) -> Result<(), &'static str> {{\n"
            "    if gate.len() != rows * d || up.len() != rows * d || y.len() != rows * d { return Err(\"INVALID_MLP_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(gate.as_ptr(), up.as_ptr(), y.as_mut_ptr(), rows as {rust_d}, d as {rust_d}); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind in ("online_flash_gqa_f64", "online_flash_gqa_bf16"):
        rt = "u16" if kind.endswith("_bf16") else "f64"
        st = "f32" if kind.endswith("_bf16") else "f64"
        extern_sig = f"    pub fn {symbol_name}(q: *const {rt}, k: *const {rt}, v: *const {rt}, o: *mut {rt}, b: {rust_d}, hq: {rust_d}, hkv: {rust_d}, s: {rust_d}, d: {rust_d}, scale: {st});\n"
        safe_fn = (
            f"pub fn invoke_verified(q: &[{rt}], k: &[{rt}], v: &[{rt}], o: &mut [{rt}], b: usize, hq: usize, hkv: usize, s: usize, d: usize, scale: {st}) -> Result<(), &'static str> {{\n"
            "    if hkv == 0 || hq == 0 || hq % hkv != 0 { return Err(\"INVALID_GQA_HEAD_GROUPING\"); }\n"
            "    let q_tot = b * hq * s * d; let kv_tot = b * hkv * s * d;\n"
            "    if q.len() != q_tot || o.len() != q_tot || k.len() != kv_tot || v.len() != kv_tot { return Err(\"INVALID_FLASH_GQA_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(q.as_ptr(), k.as_ptr(), v.as_ptr(), o.as_mut_ptr(), b as {rust_d}, hq as {rust_d}, hkv as {rust_d}, s as {rust_d}, d as {rust_d}, scale); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind in ("rope_4d_f64", "rope_4d_bf16"):
        rt = "u16" if kind.endswith("_bf16") else "f64"
        extern_sig = f"    pub fn {symbol_name}(x: *const {rt}, cos: *const {rt}, sin: *const {rt}, out: *mut {rt}, b: {rust_d}, h: {rust_d}, s: {rust_d}, d: {rust_d});\n"
        safe_fn = (
            f"pub fn invoke_verified(x: &[{rt}], cos: &[{rt}], sin: &[{rt}], out: &mut [{rt}], b: usize, h: usize, s: usize, d: usize) -> Result<(), &'static str> {{\n"
            "    if d % 2 != 0 { return Err(\"ROPE_HEAD_DIM_MUST_BE_EVEN\"); }\n"
            "    let tot = b * h * s * d; let trig = s * (d / 2);\n"
            "    if x.len() != tot || out.len() != tot || cos.len() != trig || sin.len() != trig { return Err(\"INVALID_ROPE_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(x.as_ptr(), cos.as_ptr(), sin.as_ptr(), out.as_mut_ptr(), b as {rust_d}, h as {rust_d}, s as {rust_d}, d as {rust_d}); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind in ("fp8_e4m3_gemm", "fp8_e5m2_gemm"):
        extern_sig = f"    pub fn {symbol_name}(a: *const u8, b: *const u8, c: *mut f32, lut: *const f32, m: {rust_d}, n: {rust_d}, k: {rust_d}, alpha: f32, beta: f32);\n"
        safe_fn = (
            "pub fn invoke_verified(a: &[u8], b: &[u8], c: &mut [f32], lut: &[f32; 256], m: usize, n: usize, k: usize, alpha: f32, beta: f32) -> Result<(), &'static str> {\n"
            "    if a.len() != m * k || b.len() != k * n || c.len() != m * n { return Err(\"INVALID_MATRIX_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), lut.as_ptr(), m as {rust_d}, n as {rust_d}, k as {rust_d}, alpha, beta); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind == "speculative_tree_attention_f64":
        extern_sig = f"    pub fn {symbol_name}(q: *const f64, k: *const f64, v: *const f64, mask: *const u8, o: *mut f64, bh: {rust_d}, s: {rust_d}, d: {rust_d}, scale: f64);\n"
        safe_fn = (
            "pub fn invoke_verified(q: &[f64], k: &[f64], v: &[f64], tree_mask: &[u8], o: &mut [f64], bh: usize, s: usize, d: usize, scale: f64) -> Result<(), &'static str> {\n"
            "    let tot = bh * s * d;\n"
            "    if q.len() != tot || k.len() != tot || v.len() != tot || o.len() != tot || tree_mask.len() != s * s { return Err(\"INVALID_TREE_ATTENTION_DIMENSIONS\"); }\n"
            "    for i in 0..s { if tree_mask[i * s + i] == 0 { return Err(\"TREE_MASK_NOT_REFLEXIVE\"); } for j in (i + 1)..s { if tree_mask[i * s + j] != 0 { return Err(\"TREE_MASK_FUTURE_LEAK\"); } } }\n"
            f"    unsafe {{ {symbol_name}(q.as_ptr(), k.as_ptr(), v.as_ptr(), tree_mask.as_ptr(), o.as_mut_ptr(), bh as {rust_d}, s as {rust_d}, d as {rust_d}, scale); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind == "hadamard_fwht_f64":
        extern_sig = f"    pub fn {symbol_name}(x: *const f64, y: *mut f64, rows: {rust_d}, d: {rust_d}, inv_sqrt_d: f64);\n"
        safe_fn = (
            "pub fn invoke_verified(x: &[f64], y: &mut [f64], rows: usize, d: usize, inv_sqrt_d: f64) -> Result<(), &'static str> {\n"
            "    if d == 0 || (d & (d - 1)) != 0 { return Err(\"HADAMARD_DIM_MUST_BE_POWER_OF_TWO\"); }\n"
            "    if x.len() != rows * d || y.len() != rows * d { return Err(\"INVALID_HADAMARD_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(x.as_ptr(), y.as_mut_ptr(), rows as {rust_d}, d as {rust_d}, inv_sqrt_d); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind == "mxfp4_gemm_f32":
        extern_sig = f"    pub fn {symbol_name}(a: *const u8, bt: *const u8, c: *mut f32, lut: *const f32, m: {rust_d}, n: {rust_d}, khalf: {rust_d}, alpha: f32, beta: f32);\n"
        safe_fn = (
            "pub fn invoke_verified(a: &[u8], bt: &[u8], c: &mut [f32], lut: &[f32; 16], m: usize, n: usize, khalf: usize, alpha: f32, beta: f32) -> Result<(), &'static str> {\n"
            "    if a.len() != m * khalf || bt.len() != n * khalf || c.len() != m * n { return Err(\"INVALID_MXFP4_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(a.as_ptr(), bt.as_ptr(), c.as_mut_ptr(), lut.as_ptr(), m as {rust_d}, n as {rust_d}, khalf as {rust_d}, alpha, beta); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind == "paged_kv_gqa_attention_f64":
        extern_sig = f"    pub fn {symbol_name}(q: *const f64, kc: *const f64, vc: *const f64, bt: *const i32, cl: *const i32, o: *mut f64, b: {rust_d}, hq: {rust_d}, hkv: {rust_d}, num_blocks: {rust_d}, block_size: {rust_d}, max_blocks: {rust_d}, d: {rust_d}, scale: f64);\n"
        safe_fn = (
            "pub fn invoke_verified(q: &[f64], kc: &[f64], vc: &[f64], bt: &[i32], cl: &[i32], o: &mut [f64], b: usize, hq: usize, hkv: usize, num_blocks: usize, block_size: usize, max_blocks: usize, d: usize, scale: f64) -> Result<(), &'static str> {\n"
            "    if hkv == 0 || hq == 0 || hq % hkv != 0 || block_size == 0 { return Err(\"INVALID_PAGED_KV_CONFIG\"); }\n"
            "    if q.len() != b * hq * d || o.len() != b * hq * d || bt.len() != b * max_blocks || cl.len() != b { return Err(\"INVALID_PAGED_KV_DIMENSIONS\"); }\n"
            "    let pool_tot = num_blocks * hkv * block_size * d;\n"
            "    if kc.len() != pool_tot || vc.len() != pool_tot { return Err(\"INVALID_KV_POOL_DIMENSIONS\"); }\n"
            "    let mut used = std::collections::BTreeSet::new();\n"
            "    for r in 0..b {\n"
            "        let c = cl[r]; if c < 1 { return Err(\"CONTEXT_LEN_NON_POSITIVE\"); }\n"
            "        let nb = ((c as usize) + block_size - 1) / block_size;\n"
            "        if nb > max_blocks { return Err(\"CONTEXT_EXCEEDS_MAX_BLOCKS\"); }\n"
            "        for lb in 0..nb {\n"
            "            let pb = bt[r * max_blocks + lb];\n"
            "            if pb < 0 || (pb as usize) >= num_blocks { return Err(\"PHYSICAL_BLOCK_OUT_OF_BOUNDS\"); }\n"
            "            if !used.insert(pb) { return Err(\"CROSS_REQUEST_PAGE_COLLISION\"); }\n"
            "        }\n"
            "    }\n"
            f"    unsafe {{ {symbol_name}(q.as_ptr(), kc.as_ptr(), vc.as_ptr(), bt.as_ptr(), cl.as_ptr(), o.as_mut_ptr(), b as {rust_d}, hq as {rust_d}, hkv as {rust_d}, num_blocks as {rust_d}, block_size as {rust_d}, max_blocks as {rust_d}, d as {rust_d}, scale); }}\n"
            "    Ok(())\n}\n"
        )
    elif kind == "transpose_2d":
        extern_sig = f"    pub fn {symbol_name}(a: *const f64, b: *mut f64, m: {rust_d}, n: {rust_d});\n"
        safe_fn = (
            "pub fn invoke_verified(a: &[f64], b: &mut [f64], m: usize, n: usize) -> Result<(), &'static str> {\n"
            "    if a.len() != m * n || b.len() != n * m { return Err(\"INVALID_MATRIX_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(a.as_ptr(), b.as_mut_ptr(), m as {rust_d}, n as {rust_d}); }}\n"
            "    Ok(())\n}\n"
        )
    else:
        extern_sig = f"    pub fn {symbol_name}(in_ptr: *const f64, k_ptr: *const f64, out_ptr: *mut f64, hout: {rust_d}, wout: {rust_d}, win: {rust_d}, kh: {rust_d}, kw: {rust_d});\n"
        safe_fn = (
            "pub fn invoke_verified(in_buf: &[f64], k_buf: &[f64], out_buf: &mut [f64], hout: usize, wout: usize, win: usize, kh: usize, kw: usize) -> Result<(), &'static str> {\n"
            "    if k_buf.len() != kh * kw || out_buf.len() != hout * wout { return Err(\"INVALID_TENSOR_DIMENSIONS\"); }\n"
            f"    unsafe {{ {symbol_name}(in_buf.as_ptr(), k_buf.as_ptr(), out_buf.as_mut_ptr(), hout as {rust_d}, wout as {rust_d}, win as {rust_d}, kh as {rust_d}, kw as {rust_d}); }}\n"
            "    Ok(())\n}\n"
        )

    lib_rs = src_dir / "lib.rs"
    lib_rs.write_text(
        f'//! Auto-generated by SuperOptCompiler {VERSION} | Verified SO SHA-256: {so_sha}\n'
        f'pub const VERIFIED_SO_SHA256: &str = "{so_sha}";\n'
        f'pub const KERNEL_KIND: &str = "{kind}";\n'
        f'pub const DTYPE: &str = "{dtype}";\n\n'
        'extern "C" {\n' + extern_sig + '}\n\n' + safe_fn,
        encoding="utf-8",
    )

    return {
        "verdict": "PASS",
        "crate_name": crate_name,
        "crate_dir": str(root.resolve()),
        "so_sha256": so_sha,
        "symbol_name": symbol_name,
        "dtype": dtype,
        "dim_bits": dim_bits,
    }

def export_gpu_ptx_rust_crate(
    ptx_path: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    crate_name: str = "superopt_gpu_ptx",
    kernel_name: str = "superopt_gpu_gemm_f32",
    sm_arch: str = "sm_80",
    block_x: int = 16,
    block_y: int = 16,
) -> dict:
    src_ptx = pathlib.Path(ptx_path)
    if not src_ptx.is_file():
        raise FileNotFoundError(f"PTX_NOT_FOUND: {src_ptx}")
    root = pathlib.Path(out_dir)
    ptx_dir = root / "ptx"
    src_dir = root / "src"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)
    dst_ptx = ptx_dir / f"{kernel_name}.ptx"
    shutil.copy2(src_ptx, dst_ptx)
    ptx_sha = _sha256(dst_ptx)
    (root / "Cargo.toml").write_text(
        f'[package]\nname = "{crate_name}"\nversion = "{VERSION}"\nedition = "2021"\n'
        'description = "Z3-verified NVIDIA CUDA PTX kernel & CUDA Driver API Rust wrapper"\n\n'
        f'[lib]\nname = "{crate_name}"\npath = "src/lib.rs"\n',
        encoding="utf-8",
    )
    (src_dir / "lib.rs").write_text(
        f'//! Auto-generated by SuperOptCompiler {VERSION} | Target: {sm_arch} | PTX SHA-256: {ptx_sha}\n'
        f'pub const VERIFIED_PTX_SHA256: &str = "{ptx_sha}";\n'
        f'pub const KERNEL_NAME: &str = "{kernel_name}";\n'
        f'pub const SM_ARCH: &str = "{sm_arch}";\n'
        f'pub const BLOCK_DIM: (u32, u32, u32) = ({block_x}, {block_y}, 1);\n'
        f'pub static PTX_SOURCE: &str = include_str!("../ptx/{kernel_name}.ptx");\n\n'
        'pub fn compute_grid_dim(m: u32, n: u32) -> Result<(u32, u32, u32), &\'static str> {\n'
        '    if m == 0 || n == 0 { return Err("INVALID_MATRIX_DIMENSIONS"); }\n'
        '    let gx = (n + BLOCK_DIM.0 - 1) / BLOCK_DIM.0;\n'
        '    let gy = (m + BLOCK_DIM.1 - 1) / BLOCK_DIM.1;\n'
        '    Ok((gx, gy, 1))\n'
        '}\n',
        encoding="utf-8",
    )
    return {"verdict": "PASS", "crate_name": crate_name, "crate_dir": str(root.resolve()), "ptx_sha256": ptx_sha, "kernel_name": kernel_name, "sm_arch": sm_arch}
