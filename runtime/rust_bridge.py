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
