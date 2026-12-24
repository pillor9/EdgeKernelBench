"""Pointwise TensorIR for ekb_l1_001_abs on each of the three profiles."""

from tvm.script import tir as T
from pipeline.interfaces import from_tir


def build(task):
    shape = task.input_specs[0].shape

    @T.prim_func
    def absolute(x: T.Buffer(shape, "float32"), y: T.Buffer(shape, "float32")):
        T.func_attr({"tir.noalias": True})
        for b, c, h, w in T.grid(*shape):
            with T.block("absolute"):
                vb, vc, vh, vw = T.axis.remap("SSSS", [b, c, h, w])
                y[vb, vc, vh, vw] = T.abs(x[vb, vc, vh, vw])

    return from_tir(task, absolute)
