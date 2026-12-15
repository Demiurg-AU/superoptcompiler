"""M-01: no built kernel may depend on a symbol that glibc does not provide (rsqrt case)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence/portability/CLOUD3/M-01"
LOADER = {"_ITM_deregisterTMCloneTable", "_ITM_registerTMCloneTable", "__gmon_start__"}


def test_fused_norm_expands_rsqrt_before_the_libm_conversion():
    src = (ROOT / "frontend/fused_norm_avx512.py").read_text()
    assert src.index('"--math-expand-ops=ops=rsqrt"') < src.index('"--convert-math-to-libm"')
    assert "math.rsqrt" in src                                   # the IR still states rsqrt; lowering expands it


def test_every_frontend_using_math_rsqrt_expands_it():
    for p in (ROOT / "frontend").glob("*.py"):
        s = p.read_text()
        if "math.rsqrt" in s and "--convert-math-to-libm" in s:
            assert "--math-expand-ops=ops=rsqrt" in s, p.name


def test_after_fix_no_kernel_has_an_unresolvable_symbol():
    after = json.loads((E / "undefined-symbols-after-fix.json").read_text())
    assert len(after) == 30
    assert all(v["unresolvable"] == [] for v in after.values()), {k: v for k, v in after.items() if v["unresolvable"]}


def test_before_fix_the_scan_finds_rsqrt_negative_control():
    before = json.loads((E / "undefined-symbols-before-fix-c18-build.json").read_text())
    bad = {k for k, u in before.items() if any(s not in LOADER and "@GLIBC" not in s for s in u)}
    assert bad == {"fused_rmsnorm_f64.so", "fused_layernorm_f64.so"}
