"""Convert a concrete PyTorch reference or a build(task) result to executable IR."""

from contextlib import contextmanager
from typing import Any, Iterator
import runpy

from pipeline.interfaces import BuildResult, NamedArray
from pipeline.workflow import run_build_isolated, validate_build_result


TARGETS = {
    "local": "llvm",
    "vivo_cpu": "llvm -keys=arm_cpu,cpu -mcpu=generic -mtriple=aarch64-linux-android -num-cores=8",
    "rk3588_gpu": "opencl -device=mali",
    "jetson_gpu": "cuda -arch=sm_87",
}
SCENARIOS = {
    "local": "mobile_personal", "vivo_cpu": "mobile_personal",
    "rk3588_gpu": "smart_aiot", "jetson_gpu": "embodied_robotics",
}


def import_reference(path, variant, *, normalize=True):
    import torch
    from tvm import relax
    from tvm.relax.frontend.torch import from_exported_program
    from .normalization import normalize_imported_module

    task = variant.build_task
    model = runpy.run_path(str(path))["Model"](*task.init_args).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(torch.from_numpy(task.parameter(name).copy()))
        for name, buf in model.named_buffers():
            buf.copy_(torch.from_numpy(task.buffer(name).copy()))
        inputs = tuple(torch.from_numpy(x.value.copy()) for x in variant.hidden_cases[0].inputs)
        exported = torch.export.export(model, inputs, strict=False).run_decompositions()
    with _export_tensor_state_as_parameters(exported):
        mod = from_exported_program(exported, keep_params_as_input=True,
                                    unwrap_unit_return_tuple=True, run_ep_decomposition=False)
    mod, params = relax.frontend.detach_params(mod)
    if normalize:
        mod = normalize_imported_module(mod)
    fixed = tuple(NamedArray(f"fixed_{i}", tensor.numpy())
                  for i, tensor in enumerate(params.get("main", ())))
    result = BuildResult(mod, fixed, task.input_names)
    validate_build_result(result, task, require_script_roundtrip=False)
    return result


def build(source, task):
    result = run_build_isolated(source, task).result
    if result.runtime_policy is not None:
        raise ValueError("Runtime settings are selected by --backend")
    validate_build_result(result, task)
    return result


def schedule(result, backend):
    import tvm
    from tvm import relax, dlight

    target = tvm.target.Target(TARGETS[backend])
    with target:
        mod = relax.transform.LegalizeOps()(result.mod)
        mod = relax.transform.FuseTIR()(mod)
        mod = relax.transform.DeadCodeElimination([result.entry_name])(mod)
        if target.kind.name in {"cuda", "opencl"}:
            mod = _bind_scalar_seeds(mod, target)
            mod = dlight.ApplyDefaultSchedule(dlight.gpu.Fallback())(mod)
    return mod


def lower_reference_remainder(mod, backend, *, for_search=False):
    """Use the target remainder intrinsic while retaining the scheduled loops."""
    import tvm
    from tvm import tir

    function = mod["floor_mod"]
    if not isinstance(function, tir.PrimFunc) or len(function.params) != 3:
        raise ValueError("Expected a binary floor_mod kernel")
    a_buf, b_buf, out = (function.buffer_map[p] for p in function.params)
    if any(buf.dtype != "float32" for buf in (a_buf, b_buf, out)):
        raise ValueError("Expected FP32 floor_mod buffers")

    rewrites = 0

    def replace(stmt):
        nonlocal rewrites
        if not isinstance(stmt, tir.BufferStore) or not stmt.buffer.same_as(out):
            return None
        a, b = (tir.BufferLoad(buf, stmt.indices) for buf in (a_buf, b_buf))
        if not tvm.ir.structural_equal(stmt.value, a - tir.floor(a / b) * b):
            raise ValueError("Unexpected floor_mod expression")
        # Torch uses the remainder with the divisor sign. FP32 floor(a/b)
        # can round to the next integer near an exact multiple.
        rem = tir.Var("rem", "float32")
        # LLVM maps truncmod to frem. GPU source backends need fmod.
        op = tir.truncmod if backend in ("local", "vivo_cpu") else tir.fmod
        opposite = tir.any(tir.all(rem < 0, b > 0), tir.all(rem > 0, b < 0))
        value = tir.Select(opposite, rem + b, rem)
        rewrites += 1
        if for_search:
            # TVM 0.23's MetaSchedule FLOP estimator handles LetStmt but not Let.
            store = tir.BufferStore(stmt.buffer, value, stmt.indices, stmt.predicate)
            return tir.LetStmt(rem, op(a, b), store)
        return tir.BufferStore(stmt.buffer, tir.Let(rem, op(a, b), value), stmt.indices, stmt.predicate)

    body = tir.stmt_functor.ir_transform(function.body, None, replace, ["tir.BufferStore"])
    if rewrites != 1:
        raise ValueError("Expected one floor_mod output")
    result = tvm.IRModule(mod.functions, attrs=mod.attrs)
    result.update_func(mod.get_global_var("floor_mod"), function.with_body(body))
    return result


@contextmanager
def _export_tensor_state_as_parameters(exported_program: Any) -> Iterator[None]:
    """Expose buffers and lifted constants as parameters during import.

    This lets detach_params separate all fixed tensors from the Relax graph.
    """
    from torch.export.graph_signature import InputKind

    specs = list(exported_program.graph_signature.input_specs)
    original_spec_fields = [
        (spec, spec.kind, getattr(spec, "persistent", None)) for spec in specs
    ]
    state_dict = exported_program.state_dict
    constants = exported_program.constants
    original_state_dict = dict(state_dict)
    original_constants = dict(constants)
    try:
        for spec in specs:
            if spec.kind not in {InputKind.BUFFER, InputKind.CONSTANT_TENSOR}:
                continue
            target = spec.target
            if not isinstance(target, str):
                raise ValueError("exported tensor state lacks a stable target name")
            if target in original_state_dict:
                tensor = original_state_dict[target]
            elif target in original_constants:
                tensor = original_constants[target]
            else:
                raise ValueError(f"exported tensor state is missing its value: {target}")
            state_dict[target] = tensor
            constants.pop(target, None)
            spec.kind = InputKind.PARAMETER
            spec.persistent = None
        yield
    finally:
        state_dict.clear()
        state_dict.update(original_state_dict)
        constants.clear()
        constants.update(original_constants)
        for spec, kind, persistent in original_spec_fields:
            spec.kind = kind
            spec.persistent = persistent


def _bind_scalar_seeds(mod, target):
    """Bind unscheduled scalar GPU kernels before applying DLight."""
    import tvm
    from tvm import tir

    if target.kind.name not in ("cuda", "opencl"):
        return mod
    result = tvm.IRModule(mod.functions, attrs=mod.attrs)
    for gv, func in mod.functions.items():
        if not isinstance(func, tir.PrimFunc) or not func.buffer_map:
            continue
        blocked = []
        stores = []

        def inspect(node):
            if isinstance(node, tir.BufferStore):
                stores.append(node)
                if len(node.buffer.shape) != 0:
                    blocked.append(True)
            if isinstance(node, tir.For) and node.thread_binding is not None:
                blocked.append(True)
            if isinstance(node, tir.AttrStmt) and node.attr_key in (
                "thread_extent", "virtual_thread"
            ):
                blocked.append(True)

        tir.stmt_functor.post_order_visit(func.body, inspect)
        if blocked or not stores:
            continue
        thread = tir.IterVar(
            tvm.ir.Range(0, 1), tir.Var("scalar_thread", "int32"),
            tir.IterVar.ThreadIndex, "threadIdx.x",
        )
        # Relax's reshape analysis requires BlockRealize at the root.
        # Bind only its contents, preserving the root block and its metadata.
        root = func.body
        if not isinstance(root, tir.BlockRealize):
            raise ValueError("Scalar kernel has no root block")

        def bind(stmt):
            if stmt.same_as(root.block.body):
                return tir.AttrStmt(thread, "thread_extent", 1, stmt)
            return None

        body = tir.stmt_functor.ir_transform(root, bind, None)
        result[gv] = func.with_body(body).with_attr("tir.is_scheduled", True)
    return result


