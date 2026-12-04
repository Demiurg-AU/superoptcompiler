"""Check actual public native routes stop before compiler or loader on CPU HOLD."""
import json
import pytest

from frontend import array_compiler, mlir_frontend, vector_i32
from runtime import compiler, dispatch


def unsupported():
    raise RuntimeError("CPU_COMPATIBILITY_HOLD:INJECTED")


def forbidden(*args, **kwargs):
    pytest.fail("CPU gate did not stop execution")


@pytest.mark.parametrize("kind", ["scalar", "array", "vector"])
@pytest.mark.parametrize("selection", ["baseline", "verified"])
def test_compile_program_cpu_hold(tmp_path, monkeypatch, kind, selection):
    monkeypatch.setattr(compiler, "require_cpu", unsupported)
    for name in ("optimize_combined", "optimize_polynomial", "lower_mlir", "lower_array", "compile_kernel"):
        monkeypatch.setattr(compiler, name, forbidden)
    out = tmp_path/"program"
    with pytest.raises(RuntimeError, match="CPU_COMPATIBILITY_HOLD"):
        compiler.compile_program("x+y*z", ("x","y","z"), out, kind, selection)
    assert json.loads((out/"report.json").read_text())["verdict"] == "HOLD"
    assert not list(out.rglob("*.so"))


@pytest.mark.parametrize("kind", ["scalar", "array", "vector"])
def test_direct_codegen_cpu_hold(tmp_path, monkeypatch, kind):
    module = {"scalar":mlir_frontend, "array":array_compiler, "vector":vector_i32}[kind]
    monkeypatch.setattr(module, "require_cpu", unsupported)
    monkeypatch.setattr(module, "run", forbidden)
    with pytest.raises(RuntimeError, match="CPU_COMPATIBILITY_HOLD"):
        if kind == "scalar":
            module.compile_native(tmp_path/"input.ll", tmp_path/"program.so")
        elif kind == "array":
            module.compile_array(tmp_path/"input.ll", tmp_path/"array", "auto_vector")
        else:
            module.compile_kernel(("var","x"), ("x","y","z"), tmp_path/"vector")


@pytest.mark.parametrize("kind", ["array", "vector"])
def test_direct_loader_cpu_hold(tmp_path, monkeypatch, kind):
    module = {"array":array_compiler, "vector":vector_i32}[kind]
    monkeypatch.setattr(module, "require_cpu", unsupported)
    monkeypatch.setattr(module.ctypes, "CDLL", forbidden)
    with pytest.raises(RuntimeError, match="CPU_COMPATIBILITY_HOLD"):
        if kind == "array":
            module.ArrayKernel(tmp_path/"kernel.so", 3)
        else:
            module.prepare(tmp_path/"kernel.so", (), None)


def test_dispatch_cpu_hold(monkeypatch):
    monkeypatch.setattr(dispatch, "require_cpu", unsupported)
    monkeypatch.setattr(dispatch, "sha", forbidden)
    with pytest.raises(RuntimeError, match="CPU_COMPATIBILITY_HOLD"):
        dispatch.select_backend(1024)
