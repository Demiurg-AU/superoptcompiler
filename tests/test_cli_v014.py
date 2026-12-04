import ctypes
import pathlib
import subprocess

import numpy as np
import pytest

from runtime.compiler import compile_program

from runtime.dispatch import (
    select_backend,
    execute_polynomial,
)

from frontend.array_compiler import ArrayKernel

ROOT = pathlib.Path(
    __file__
).resolve().parents[1]


def test_cli_version():

    result = subprocess.check_output(
        [str(ROOT/"superoptc"),"--version"],
        text=True,
    )

    from runtime.build_info import VERSION
    assert result.strip() == "SuperOptCompiler " + VERSION


@pytest.mark.parametrize(
    "size",
    [
        0,17,1024,16384,
        262144,1048576,
        4194304,12345,
    ],
)
def test_dispatch(size):

    result = select_backend(size)

    assert result["backend"] == (
        "llvm_baseline"
    )

    assert pathlib.Path(
        result["binary"]
    ).exists()


def test_invalid_dispatch():

    with pytest.raises(ValueError):

        select_backend(-1)


def test_runtime_execution():

    x = np.arange(
        19,dtype=np.uint32
    )

    y = x+3

    z = x+7

    out = np.empty_like(x)

    result = execute_polynomial(
        (x,y,z),out
    )

    assert result["backend"] == (
        "llvm_baseline"
    )

    assert np.array_equal(
        out,y+z
    )


def test_scalar_compile(tmp_path):

    result = compile_program(
        "2*(x|255)-(x^255)",
        ("x",),
        tmp_path/"scalar",
        "scalar",
        "verified",
    )

    assert result["verdict"] == (
        "PASS_CODEGEN"
    )

    library = ctypes.CDLL(
        result["native_binary"]
    )

    fn = library.superopt

    fn.argtypes = [
        ctypes.c_uint64
    ]

    fn.restype = ctypes.c_uint64

    mask = (1 << 64)-1

    for x in [
        0,1,255,256,
        1 << 63,mask,
    ]:

        assert fn(x) == (
            (x+255)&mask
        )


def test_multivar_compile(tmp_path):

    result = compile_program(
        "x*y+x*z",
        ("x","y","z"),
        tmp_path/"multivar",
        "scalar",
        "verified",
    )

    assert result["verdict"] == (
        "PASS_CODEGEN"
    )

    library = ctypes.CDLL(
        result["native_binary"]
    )

    fn = library.superopt

    fn.argtypes = [
        ctypes.c_uint64
    ]*3

    fn.restype = ctypes.c_uint64

    assert fn(3,5,7) == 36


def test_array_compile(tmp_path):

    result = compile_program(
        "x+y*z",
        ("x","y","z"),
        tmp_path/"array",
        "array",
        "baseline",
    )

    kernel = ArrayKernel(
        result["native_binary"],
        3,
    )

    x = np.arange(
        33,dtype=np.uint64
    )

    y = x+3

    z = x+7

    out = np.empty_like(x)

    kernel((x,y,z),out)

    assert np.array_equal(
        out,x+y*z
    )


def test_output_overwrite_rejected(
    tmp_path,
):

    with pytest.raises(FileExistsError):

        compile_program(
            "x+1",
            ("x",),
            tmp_path,
        )
