"""TensorIR matrix multiplication and bias for ekb_l1_061_gemm."""

from tvm.script import tir as T
from pipeline.interfaces import from_tir


def build(task):
    m, k = task.input_specs[0].shape
    weight = task.parameter("linear.weight")
    bias = task.parameter("linear.bias")
    n = weight.shape[0]

    @T.prim_func
    def linear(x: T.Buffer((m, k), "float32"),
               w: T.Buffer((n, k), "float32"),
               b: T.Buffer((n,), "float32"),
               y: T.Buffer((m, n), "float32")):
        T.func_attr({"tir.noalias": True})
        product = T.alloc_buffer((m, n), "float32")
        for i, j, r in T.grid(m, n, k):
            with T.block("matmul"):
                row, col, red = T.axis.remap("SSR", [i, j, r])
                with T.init():
                    product[row, col] = T.float32(0)
                product[row, col] += x[row, red] * w[col, red]
        for i, j in T.grid(m, n):
            with T.block("bias"):
                row, col = T.axis.remap("SS", [i, j])
                y[row, col] = product[row, col] + b[col]

    return from_tir(task, linear, params={"weight": weight, "bias": bias})
