"""One candidate for all three workload shapes of ekb_l1_001_abs."""

from tvm import relax
from pipeline.interfaces import BuildResult


def build(task):
    spec = task.input_specs[0]
    x = relax.Var("x", relax.TensorStructInfo(spec.shape, spec.dtype))
    builder = relax.BlockBuilder()
    with builder.function("main", [x]):
        with builder.dataflow():
            out = builder.emit_output(relax.op.maximum(x, relax.op.negative(x)))
        builder.emit_func_output(out)
    return BuildResult(builder.get(), (), task.input_names)
