"""Mirror TVM 0.23 VM and host TIR lowering up to native code generation."""

import math

import numpy as np


def _workspace(func, dims, workers=None):
    import tvm
    from tvm import tir

    live = {}
    peak = upper = 0
    count = 0
    calls = 0

    concurrent = [1]

    def parallel(node):
        return (isinstance(node, tir.For) and node.kind == tir.ForKind.PARALLEL
                and not (isinstance(node.extent, tir.IntImm) and int(node.extent) == 1))

    def exit_loop(node):
        if parallel(node):
            concurrent.pop()
        return None

    def visit(node):
        nonlocal peak, upper, count, calls
        if parallel(node):
            if len(concurrent) != 1:
                raise ValueError("Nested parallel workspace requires execution evidence")
            extent = int(node.extent) if isinstance(node.extent, tir.IntImm) else None
            if extent is None or extent <= 0:
                raise ValueError("Unknown parallel loop extent")
            concurrent.append(min(extent, workers) if workers else extent)
        if isinstance(node, tir.LetStmt) and isinstance(node.value, tir.Call):
            value = node.value
            if getattr(value.op, "name", "") == "tir.TVMBackendAllocWorkspace":
                size = value.args[2]
                if not isinstance(size, tir.IntImm):
                    # The VM may call a polymorphic PrimFunc at one concrete shape.
                    # Substitute only dimensions shared by every call to this function.
                    bindings = {}
                    def collect(expr):
                        if isinstance(expr, tir.Var) and expr.name in dims:
                            bindings[expr] = tir.IntImm(expr.dtype, dims[expr.name])
                    tir.stmt_functor.post_order_visit(size, collect)
                    size = tvm.arith.Analyzer().simplify(tir.stmt_functor.substitute(size, bindings))
                if not isinstance(size, tir.IntImm):
                    raise ValueError("Dynamic workspace extent")
                live[node.var] = (int(size), int(size) * concurrent[-1])
                count += 1
                peak = max(peak, sum(x[0] for x in live.values()))
                upper = max(upper, sum(x[1] for x in live.values()))
        if isinstance(node, tir.Call):
            op = getattr(node.op, "name", "")
            if op == "tir.TVMBackendAllocWorkspace":
                calls += 1
            elif op == "tir.TVMBackendFreeWorkspace":
                if node.args[2] not in live:
                    raise ValueError("Unmatched workspace free")
                del live[node.args[2]]
            elif op in {"tir.call_extern", "tir.call_pure_extern"}:
                raise ValueError("Opaque native call")
        return None

    tir.stmt_functor.ir_transform(func.body, visit, exit_loop)
    if live or count != calls:
        raise ValueError("Incomplete workspace lifetime")
    return peak, upper


def _lower(mod, target, workers=None):
    import tvm
    from tvm import relax, tir
    from tvm.relax import vm_build
    from tvm.tir.build import split_host_device_mods

    target = tvm.target.Target(target)
    with target:
        optimized = relax.get_pipeline("default")(mod)
    if optimized.attrs and optimized.attrs.get("external_mods"):
        raise ValueError("External modules need allocator instrumentation")
    builder = relax.ExecBuilder()
    ir = vm_build._filter_tir(vm_build._vmcodegen(builder, optimized, "bytecode"))
    if ir is None:
        # Bytecode-only entries (e.g. views) have no operator workspace.
        return optimized, {}
    dimensions = {}
    for fn in optimized.functions.values():
        if not isinstance(fn, relax.Function):
            continue

        def resolve(call):
            if not isinstance(call, relax.Call) or not isinstance(call.op, tvm.ir.GlobalVar):
                return
            fn = ir[call.op]
            seen = dimensions.setdefault(call.op.name_hint, {})
            for param, arg in zip(fn.params, call.args):
                if param not in fn.buffer_map or not isinstance(arg.struct_info, relax.TensorStructInfo):
                    continue
                shape = arg.struct_info.shape
                if shape is None:
                    continue
                for dim, fixed in zip(fn.buffer_map[param].shape, shape.values):
                    if isinstance(dim, tir.Var) and isinstance(fixed, tir.IntImm):
                        seen.setdefault(dim.name, set()).add(int(fixed))

        relax.analysis.post_order_visit(fn.body, resolve)
    host = target.host or (target if target.kind.name == "llvm" else tvm.target.Target("llvm"))
    ir = tir.transform.BindTarget(target.with_host(host))(ir)
    host_ir, _ = split_host_device_mods(tir.get_tir_pipeline("default")(ir))
    lowered = tir.pipeline.finalize_host_passes()(host_ir)
    workspace = {}
    for gv, func in lowered.functions.items():
        known = {key: next(iter(vals)) for key, vals in dimensions.get(gv.name_hint, {}).items()
                 if len(vals) == 1}
        workspace[gv.name_hint] = _workspace(func, known, workers)
    return optimized, workspace


def estimate(mod, target, entry, *, workers=None):
    import tvm
    from tvm import relax

    lowered, workspace = _lower(mod, target, workers)
    body = lowered[entry].body
    if not isinstance(body, relax.SeqExpr):
        raise ValueError("Expected a linear VM entry")
    blocks = []
    refs = {}
    events = []

    def aliases(expr):
        if isinstance(expr, relax.Tuple):
            return set().union(*(aliases(item) for item in expr.fields))
        if isinstance(expr, relax.Var):
            return refs.get(expr, set())
        if isinstance(expr, relax.Constant):
            return set()
        raise ValueError(f"Unsupported output or alias {type(expr).__name__}")

    for block in body.blocks:
        for item in block.bindings:
            x = item.value
            ids = set()
            extra = (0, 0)
            label = ""
            if isinstance(x, relax.Call):
                op = getattr(x.op, "name", "")
                if op == "relax.vm.alloc_storage":
                    shape, _, dtype, scope = x.args
                    if str(scope.value) not in ("global", ""):
                        raise ValueError("Unknown storage scope")
                    size = math.prod(int(v) for v in shape.values) * np.dtype(str(dtype.value)).itemsize
                    ids.add(len(blocks))
                    blocks.append(int(size))
                elif op == "relax.vm.kill_object":
                    refs.pop(x.args[0], None)
                elif op == "relax.vm.alloc_tensor":
                    ids = aliases(x.args[0])
                elif isinstance(x.op, tvm.ir.GlobalVar):
                    label = x.op.name_hint
                    extra = workspace[label]
                elif isinstance(x.op, relax.ExternFunc):
                    builtin = str(x.op.global_symbol)
                    if builtin in {"vm.builtin.reshape", "vm.builtin.view", "vm.builtin.copy",
                                   "runtime.TVMTensorCreateView"}:
                        ids = aliases(x.args[0])
                    elif builtin not in {"vm.builtin.check_tensor_info", "vm.builtin.match_shape",
                                         "vm.builtin.check_tuple_info"}:
                        raise ValueError(f"Opaque function {builtin}")
                elif op != "relax.null_value":
                    raise ValueError(f"Unknown VM operation {op}")
            else:
                ids = aliases(x)
            if ids:
                refs[item.var] = ids
            events.append((set().union(*refs.values()), extra, label))
    outputs = aliases(body.body)
    timeline = [(sum(blocks[i] for i in live - outputs), extra, label) for live, extra, label in events]
    tensor, scratch, label = max(timeline, key=lambda x: x[0] + x[1][0], default=(0, (0, 0), ""))
    low = tensor + scratch[0]
    high = max((t + w[1] for t, w, _ in timeline), default=0)
    ws_low = max((w[0] for _, w, _ in timeline), default=0)
    ws_high = max((w[1] for _, w, _ in timeline), default=0)
    result = dict(peak_bytes=low if low == high else None,
                  intermediate_peak_bytes=max((x[0] for x in timeline), default=0),
                  workspace_peak_bytes=ws_low if ws_low == ws_high else None,
                  peak_event=(dict(operator=label or None, intermediate_bytes=tensor,
                                   workspace_bytes=scratch[0]) if low == high else None),
                  requested_storage_bytes=sum(blocks),
                  storage_count=len(blocks), excluded_output_blocks=len(outputs))
    if ws_low != ws_high:
        result.update(peak_lower_bytes=low, peak_upper_bytes=high, workspace_lower_bytes=ws_low,
                      workspace_upper_bytes=ws_high, parallel_worker_cap=workers)
    return result
