import numpy as np
import pytest

from frontend.multivar import parse_expression

from frontend.array_compiler import (
    emit_array_mlir,
    lower_array,
    compile_array,
    ArrayKernel,
)

P = ("x","y","z")


def expr(text):
    return parse_expression(text,P)


def test_loop_emission():

    ir = emit_array_mlir(
        expr("x*y+x*z"),P
    )

    assert "scf.for" in ir

    assert ir.count("memref.load") == 3

    assert ir.count("memref.store") == 1

    assert "llvm.emit_c_interface" in ir


def test_array_dag():

    ir = emit_array_mlir(
        expr("(x+y)*(x+y)"),P
    )

    assert ir.count("arith.addi") == 1


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):

    root = tmp_path_factory.mktemp(
        "array-kernel"
    )

    ir = lower_array(
        expr("x+y*z"),P,root
    )

    so = compile_array(
        ir,root/"native","scalar"
    )

    return ArrayKernel(so,3)


@pytest.mark.parametrize(
    "size",
    [0,1,7,8,17,257,4096],
)
def test_native_array(kernel,size):

    x = np.arange(size,dtype=np.uint64)

    y = x+np.uint64(3)

    z = x+np.uint64(7)

    output = np.empty_like(x)

    kernel((x,y,z),output)

    assert np.array_equal(
        output,x+y*z
    )


def test_length_mismatch(kernel):

    x = np.zeros(8,dtype=np.uint64)

    with pytest.raises(ValueError):

        kernel(
            (x,x,x),
            np.zeros(7,dtype=np.uint64),
        )


def test_invalid_dtype(kernel):

    x = np.zeros(8,dtype=np.int64)

    with pytest.raises(ValueError):

        kernel(
            (x,x,x),
            np.zeros(8,dtype=np.uint64),
        )


def test_alias_rejected(kernel):

    x = np.zeros(8,dtype=np.uint64)

    with pytest.raises(ValueError):
        kernel((x,x,x),x)


def test_noncontiguous_rejected(kernel):

    x = np.zeros(16,dtype=np.uint64)[::2]

    with pytest.raises(ValueError):

        kernel(
            (x,x,x),
            np.zeros(8,dtype=np.uint64),
        )


def test_readonly_output(kernel):

    x = np.zeros(8,dtype=np.uint64)

    output = np.zeros_like(x)

    output.flags.writeable = False

    with pytest.raises(ValueError):
        kernel((x,x,x),output)
