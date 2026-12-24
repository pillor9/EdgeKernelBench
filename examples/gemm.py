"""GEMM with host-side transposition of the fixed linear weight."""

from tvm import relax
from pipeline.interfaces import from_relax


def build(task):
    weight = task.parameter("linear.weight").T.copy()
    bias = task.parameter("linear.bias")

    def linear(x, w, b):
        return relax.op.add(relax.op.matmul(x, w), b)

    return from_relax(task, linear, params={"weight": weight, "bias": bias})
