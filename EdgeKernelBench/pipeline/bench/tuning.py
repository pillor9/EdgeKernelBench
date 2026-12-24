"""MetaSchedule search and selection, shared by the host and the device worker."""

import hashlib
import heapq
import json
import math
from pathlib import Path
import statistics

NATIVE_TIMEOUT = 120
RPC_TIMEOUT = 300
NO_SEARCH = "no_tunable_tasks"
NO_SEARCH_REASON = "TVM lowers this Relax graph during compilation. No PrimFunc is available for search."


def verify_no_workloads(mod, target):
    import tvm
    from tvm.meta_schedule.relax_integration import extract_tasks
    if (extract_tasks(mod, target, {})
            or any(isinstance(f, tvm.tir.PrimFunc) for f in mod.functions.values())):
        raise ValueError("Cannot skip tuning for a graph with TIR workloads")


def ranked(mod, target, root):
    """Visit complete schedules in order of weighted tuning cost."""
    from tvm.meta_schedule.database import JSONDatabase
    from tvm.meta_schedule.relax_integration import extract_tasks

    timeout = RPC_TIMEOUT if "linux-android" in str(target) else NATIVE_TIMEOUT
    db = JSONDatabase(work_dir=str(root), allow_missing=False)
    tasks = sorted(extract_tasks(mod, target, {}), key=lambda t: t.task_name)
    if not tasks:
        raise ValueError("No tunable TVM workload")
    options = []
    for task in tasks:
        workload, = task.dispatched
        if not db.has_workload(workload):
            raise ValueError(f"No exact TVM match for {task.task_name}")
        records = []
        # get_top_k also excludes empty traces and TVM's failed-trial sentinel.
        for row in db.get_top_k(db.commit_workload(workload), len(db)):
            times = [float(t) for t in row.run_secs]
            if not times or not all(math.isfinite(t) and 0 < t < timeout for t in times):
                continue
            if (row.target is None or str(row.target) != str(target)
                    or str(row.target.host) != str(target.host)):
                raise ValueError("MetaSchedule target or host mismatch")
            records.append((statistics.fmean(times) * task.weight, row))
        if not records:
            raise ValueError(f"No valid measurement for {task.task_name}. Increase the search budget.")
        options.append(records)

    start = (0,) * len(options)
    seen = {start}
    queue = [(0, start)]
    while queue:
        _, indices = heapq.heappop(queue)
        yield [(task.task_name, options[i][k][1]) for i, (task, k) in enumerate(zip(tasks, indices))]
        for i, k in enumerate(indices):
            if k + 1 == len(options[i]):
                continue
            nxt = (*indices[:i], k + 1, *indices[i + 1:])
            if nxt not in seen:
                cost = sum(options[j][rank][0] for j, rank in enumerate(nxt))
                heapq.heappush(queue, (cost, nxt))
                seen.add(nxt)


def apply(mod, target, choice):
    import tvm
    from tvm import relax, tir
    from tvm.meta_schedule.database import MemoryDatabase

    selected = MemoryDatabase()
    signatures = {}
    for name, row in choice:
        selected.commit_workload(row.workload.mod)
        selected.commit_tuning_record(row)
        trace = json.dumps(row.as_json()[0], separators=(",", ":"), sort_keys=True)
        signatures[name] = hashlib.sha256(trace.encode()).hexdigest()
    with target, selected, tvm.transform.PassContext(opt_level=3):
        scheduled = relax.transform.MetaScheduleApplyDatabase(enable_warning=False)(mod)
    kernels = {gv.name_hint: f for gv, f in scheduled.functions.items() if isinstance(f, tir.PrimFunc)}
    missing = sorted(name for name, f in kernels.items()
                     if not (f.attrs and f.attrs.get("tir.is_scheduled", False)))
    if not kernels or missing or len(signatures) != len(choice):
        raise ValueError(f"Incomplete TVM coverage, missing kernels {missing}")
    return scheduled, {"kernels": sorted(kernels), "traces": signatures}


def _check_divisors(mod):
    """Never feed synthetic index values into a tensor-dependent integer divisor."""
    from tvm import tir

    def visit(expr):
        if (isinstance(expr, (tir.Div, tir.FloorDiv, tir.Mod, tir.FloorMod))
                and str(expr.dtype).startswith(("int", "uint"))):
            loads = []
            tir.stmt_functor.post_order_visit(
                expr.b, lambda node: loads.append(node) if isinstance(node, tir.BufferLoad) else None)
            if loads:
                raise ValueError("Integer divisors from tensors need a task-specific tuning input")

    for fn in mod.functions.values():
        if isinstance(fn, tir.PrimFunc):
            tir.stmt_functor.post_order_visit(fn.body, visit)


def _allocator(job):
    """Supply valid indices for isolated TIR measurements.

    TVM 0.23 fills 32/64-bit storage using floating-point bit patterns.
    Using those bits as integer indices can read outside a gather buffer.
    """
    path = str(Path("data.npz").resolve())
    indices = {}
    for key, (dtype, shape) in job["integer_arguments"].items():
        signature = dtype, tuple(shape)
        indices[signature] = None if signature in indices else key

    def allocate(device, args_info, repeat, remote=None):
        import numpy as np
        import tvm
        from tvm.meta_schedule.runner.utils import alloc_argument_common

        lookup = remote.get_function if remote is not None else tvm.get_global_func
        # The serial fill covers the tail of small tensors too.
        random_fill = lookup("tvm.contrib.random.random_fill")

        def fill(tensor):
            dtype, shape = str(tensor.dtype), tuple(tensor.shape)
            if not dtype.startswith(("int", "uint")):
                random_fill(tensor)
                return
            key = indices.get((dtype, shape))
            if key is None:
                tensor.copyfrom(np.zeros(shape, dtype=dtype))
            else:
                with np.load(path, allow_pickle=False) as data:
                    tensor.copyfrom(data[key])

        return alloc_argument_common(fill, device, args_info, repeat)

    return allocate


def _android(evaluator, port, allocate):
    from tvm.meta_schedule.builder import LocalBuilder
    from tvm.meta_schedule.runner import RPCConfig, RPCRunner

    def export_ndk(module):
        from tvm.contrib import ndk
        from pathlib import Path
        import tempfile
        import uuid
        out = str(Path(tempfile.mkdtemp()) / f"ekb_{uuid.uuid4().hex}.so")
        module.export_library(out, fcompile=ndk.create_shared)
        return out

    def connect(config):
        from tvm import rpc
        remote = rpc.connect("127.0.0.1", port, session_timeout=config.session_timeout_sec)
        remote.get_function("runtime.config_threadpool")(1, 8)
        if int(remote.get_function("runtime.NumThreads")()) != 8:
            raise RuntimeError("Expected eight Android worker threads")
        return remote

    def rpc_allocate(remote, device, args_info, repeat):
        return allocate(device, args_info, repeat, remote)

    def cleanup(remote, path):
        if remote is not None and path:
            remote.remove(path)

    # Use ADB's direct port forward instead of a TVM tracker.
    config = RPCConfig(tracker_host="127.0.0.1", tracker_port=port,
                       tracker_key="direct", session_timeout_sec=RPC_TIMEOUT)
    builder = LocalBuilder(max_workers=1, timeout_sec=180, f_export=export_ndk)
    runner = RPCRunner(rpc_config=config, evaluator_config=evaluator, max_workers=1,
                       f_create_session=connect, f_alloc_argument=rpc_allocate, f_cleanup=cleanup)
    return builder, runner


def _mali_runner(evaluator, allocate):
    """Release the OpenCL context at the end of every tuning batch."""
    from tvm.meta_schedule.runner import LocalRunner, PyRunner
    from tvm.meta_schedule.utils import derived_object

    @derived_object
    class BatchRunner(PyRunner):
        def run(self, inputs):
            if not inputs:
                return []
            runner = LocalRunner(evaluator_config=evaluator, timeout_sec=NATIVE_TIMEOUT,
                                 f_alloc_argument=allocate)
            try:
                # TVM 0.23 LocalRunner returns completed futures.
                return runner.run(inputs)
            finally:
                runner.pool.shutdown()

    return BatchRunner()


def _limit(builder, search):
    """TVM checks max_trials_global before each batch. Cap the final batch too."""
    from tvm.meta_schedule.builder import BuilderResult, PyBuilder
    from tvm.meta_schedule.utils import derived_object

    @derived_object
    class LimitedBuilder(PyBuilder):
        def build(self, inputs):
            remaining = search["budget"]["max_trials_global"] - search["records"]
            count = min(len(inputs), remaining)
            search["records"] += count
            built = list(builder.build(list(inputs)[:count])) if count else []
            return built + [BuilderResult(None, "Global trial budget exhausted")
                            for _ in range(len(inputs) - count)]

    return LimitedBuilder()


def tune(job, result, run, clocks):
    """Search on the device and verify the chosen graph against all three seeds."""
    import tvm
    from tvm.meta_schedule.builder import LocalBuilder
    from tvm.meta_schedule.relax_integration import extract_tasks, tune_relax
    from tvm.meta_schedule.runner import EvaluatorConfig, LocalRunner

    result["stage"] = "search"
    if tvm.__version__ != job["tvm"]:
        raise RuntimeError("TVM versions differ on the host and worker")
    target = tvm.target.Target(job["target"], host=job["host_target"])
    mod = tvm.ir.load_json(Path("workload.json").read_text())
    tasks = extract_tasks(mod, target, {})
    budget = job["tune"]
    if not tasks:
        # Sort and scan can stay in Relax until the target dispatch passes.
        verify_no_workloads(mod, target)
        result["search"] = dict(mode=NO_SEARCH, reason=NO_SEARCH_REASON, budget=budget,
                                records=0, database_rows=0, database_sha256={}, rejected=[],
                                selection={"kernels": [], "traces": {}})
        Path("baseline.json").write_text(tvm.ir.save_json(mod))
        run(job, result)
        result.update(status="tuned", stage="done")
        return
    if budget["max_trials_global"] < len(tasks):
        raise ValueError(f"Increase --trials to cover at least {len(tasks)} TVM workloads")
    budget["num_trials_per_iter"] = min(64, budget["max_trials_global"] // len(tasks))
    # The Mali driver retains profiling events until the OpenCL context exits.
    # Adaptive repeats for a microsecond kernel can consume gigabytes of RAM.
    evaluator = (EvaluatorConfig(number=1, repeat=5, min_repeat_ms=0)
                 if job["backend"] == "rk3588_gpu" else
                 EvaluatorConfig(number=3, repeat=1, min_repeat_ms=100))
    search = result["search"] = dict(mode="metaschedule", budget=budget, records=0,
                                     rejected=[], evaluator=evaluator._asdict())
    gpu = job["backend"] in ("jetson_gpu", "rk3588_gpu")
    if gpu:
        dev = tvm.cuda(0) if job["backend"] == "jetson_gpu" else tvm.opencl(0)
        if not dev.exist:
            raise RuntimeError(f"No device for {job['backend']}")
        search.update(device=dev.device_name, gpu_before=clocks())
    _check_divisors(mod)
    allocate = _allocator(job)
    if job["backend"] == "vivo_cpu":
        builder, runner = _android(evaluator, job["rpc_port"], allocate)
    else:
        if job["backend"] == "jetson_gpu":
            import tvm.contrib.nvcc
        builder = LocalBuilder(max_workers=1, timeout_sec=120)
        if job["backend"] == "rk3588_gpu":
            runner = _mali_runner(evaluator, allocate)
        else:
            runner = LocalRunner(evaluator_config=evaluator, timeout_sec=NATIVE_TIMEOUT,
                                 f_alloc_argument=allocate)
    root = Path("out")
    db = tune_relax(mod=mod, params={}, target=target, work_dir=str(root),
                    builder=_limit(builder, search), runner=runner, **budget)
    if gpu:
        search["gpu_after"] = clocks()
    search["database_rows"] = len(db)
    result["stage"] = "selection"
    for choice in ranked(mod, target, root):
        scheduled, selection = apply(mod, target, choice)
        Path("baseline.json").write_text(tvm.ir.save_json(scheduled))
        checks = {}
        try:
            run(job, checks)
        except Exception as error:
            # Only skip a schedule for a compiler or numerical failure.
            if checks.get("stage") != "compile" and "mismatch" not in checks:
                raise
            search["rejected"].append(dict(selection=selection, error=str(error)[-400:]))
            if len(search["rejected"]) >= 8:
                break
            continue
        if gpu and search["device"] != checks["hardware"]["device"]:
            raise RuntimeError("GPU changed during tuning")
        search["selection"] = selection
        result.update(checks)
        result.update(status="tuned", stage="done")
        return
    raise RuntimeError("No verified TVM baseline within eight ranked choices")
