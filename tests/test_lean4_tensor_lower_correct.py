import pathlib
import shutil
import subprocess
import pytest

def test_lean4_tensor_lower_correct_kernel_typechecks():
    lean_bin = shutil.which("lean")
    if not lean_bin:
        pytest.skip("lean binary not installed in environment")
    lean_file = pathlib.Path("lean/SuperOpt/TensorLower.lean").resolve()
    assert lean_file.exists()
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean 4 proof failed: {proc.stderr}"
    src = lean_file.read_text(encoding="utf-8")
    assert "theorem fuseMatmulSilu_sound" in src
    assert "theorem lower_correct" in src
