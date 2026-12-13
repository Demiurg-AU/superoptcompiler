import pathlib
import shutil
import subprocess
import pytest

def test_lean4_all_modules_build_and_typecheck():
    lake_bin = shutil.which("lake")
    lean_bin = shutil.which("lean")
    if not lake_bin or not lean_bin:
        pytest.skip("lake/lean binary not installed in environment")
    proc = subprocess.run([lake_bin, "build"], capture_output=True, text=True)
    assert proc.returncode == 0, f"lake build failed: {proc.stderr}\n{proc.stdout}"
    for rel in (
        "lean/SuperOpt.lean",
        "lean/SuperOpt/TensorLower.lean",
        "lean/SuperOpt/F2Memory.lean",
        "lean/SuperOpt/F2SubByteRMW.lean",
        "lean/SuperOpt/LipschitzErrorComposition.lean",
    ):
        assert pathlib.Path(rel).exists()
    lip_src = pathlib.Path("lean/SuperOpt/LipschitzErrorComposition.lean").read_text(encoding="utf-8")
    assert "theorem lipschitz_error_composition_sound" in lip_src
    assert "theorem lipschitz_amplification_strictly_exceeds_additive" in lip_src
