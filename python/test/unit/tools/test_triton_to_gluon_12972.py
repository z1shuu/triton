import importlib.util
import sys

import pytest
import triton
import triton.language as tl

from triton._internal_testing import is_cuda
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource
from triton.tools.triton_to_gluon_translator.hopper_helpers import _get_default_input_precision
from triton.tools.triton_to_gluon_translator.target import TranslatorTarget
from triton.tools.triton_to_gluon_translator.translator import convert_triton_to_gluon


def test_default_input_precision_preserves_explicit_false():
    assert _get_default_input_precision(None, None) == "tf32"
    assert _get_default_input_precision(True, None) == "tf32"
    assert _get_default_input_precision(False, None) == "ieee"
    assert _get_default_input_precision(None, "tf32") == "tf32"
    assert _get_default_input_precision(None, "ieee") == "ieee"
    with pytest.raises(AssertionError, match="Only one"):
        _get_default_input_precision(False, "ieee")


@triton.jit
def dot_fp32_allow_false(a_ptr, b_ptr, c_ptr):
    rows = tl.arange(0, 64)[:, None]
    cols = tl.arange(0, 64)[None, :]
    red = tl.arange(0, 16)
    a = tl.load(a_ptr + rows * 16 + red[None, :])
    b = tl.load(b_ptr + red[:, None] * 64 + cols)
    acc = tl.zeros((64, 64), dtype=tl.float32)
    out = tl.dot(a, b, acc=acc, allow_tf32=False)
    tl.store(c_ptr + rows * 64 + cols, out)


@triton.jit
def dot_fp32_input_ieee(a_ptr, b_ptr, c_ptr):
    rows = tl.arange(0, 64)[:, None]
    cols = tl.arange(0, 64)[None, :]
    red = tl.arange(0, 16)
    a = tl.load(a_ptr + rows * 16 + red[None, :])
    b = tl.load(b_ptr + red[:, None] * 64 + cols)
    acc = tl.zeros((64, 64), dtype=tl.float32)
    out = tl.dot(a, b, acc=acc, input_precision="ieee")
    tl.store(c_ptr + rows * 64 + cols, out)


@triton.jit
def dot_fp32_no_acc(a_ptr, b_ptr, c_ptr):
    rows = tl.arange(0, 64)[:, None]
    cols = tl.arange(0, 64)[None, :]
    red = tl.arange(0, 16)
    a = tl.load(a_ptr + rows * 16 + red[None, :])
    b = tl.load(b_ptr + red[:, None] * 64 + cols)
    out = tl.dot(a, b, input_precision="ieee")
    tl.store(c_ptr + rows * 64 + cols, out)


@pytest.mark.skipif(not is_cuda(), reason="requires CUDA")
@pytest.mark.parametrize("kernel", [dot_fp32_allow_false, dot_fp32_input_ieee, dot_fp32_no_acc])
def test_fp32_ieee_translates_to_fma_ptx(tmp_path, kernel):
    source = convert_triton_to_gluon([kernel], target=TranslatorTarget("sm90"))
    mod_path = tmp_path / f"{kernel.__name__}.py"
    mod_path.write_text(source)
    spec = importlib.util.spec_from_file_location(kernel.__name__, mod_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[kernel.__name__] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)

    signature = {"a_ptr": "*fp32", "b_ptr": "*fp32", "c_ptr": "*fp32"}
    compiled = triton.compile(
        GluonASTSource(fn=getattr(module, kernel.__name__), signature=signature, constexprs={}),
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": 4},
    )
    ptx = compiled.asm["ptx"]
    assert "fma.rn.f32" in ptx
    assert "wgmma.mma_async" not in ptx
