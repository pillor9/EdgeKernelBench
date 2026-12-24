"""Run in one short-lived process on the board, or on the host for LLVM/RPC."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import traceback
import subprocess
import sys
from pipeline.workflow.measurement import recompute
import uuid

import numpy as np

from pipeline.workflow.paired_timing import (
    TimingConfig, TimingDomain, TimingEnvironment, WarmupEvidence,
    require_stable_timing, run_paired_timing,
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def leaves(value, spec):
    if spec["kind"] == "tensor":
        if not callable(getattr(value, "numpy", None)):
            raise ValueError("Expected a tensor")
        yield value.numpy()
        return
    if hasattr(value, "numpy") or len(value) != len(spec["children"]):
        raise ValueError("Output structure differs from PyTorch")
    for field, child in zip(value, spec["children"], strict=True):
        yield from leaves(field, child)


class OutputMismatch(ValueError):
    """A numeric failure with a small report safe to pass to a generator."""

    def __init__(self, message, index, reason, **details):
        super().__init__(message)
        self.diagnostic = dict(output=index, reason=reason, **details)


def check(value, expected, spec, policy):
    errors = []
    for i, (actual, want) in enumerate(zip(leaves(value, spec), expected, strict=True)):
        if want.shape != actual.shape or want.dtype != actual.dtype:
            raise OutputMismatch(
                f"Output {i} expected {want.shape} {want.dtype}, got {actual.shape} {actual.dtype}",
                i, "tensor_spec", shape=list(actual.shape), dtype=str(actual.dtype))
        if not np.isfinite(want).all() or not np.isfinite(actual).all():
            raise OutputMismatch(f"Nonfinite output {i}", i, "nonfinite")
        if want.dtype.kind not in "fc":
            if not np.array_equal(want, actual):
                raise OutputMismatch(f"Output {i} requires exact equality", i, "exact_equality",
                                     failing_elements=int(np.count_nonzero(want != actual)), total=want.size)
            errors.append(0)
            continue
        delta = np.abs(actual.astype("complex128" if want.dtype.kind == "c" else "float64") - want)
        maximum = float(delta.max(initial=0))
        if not np.all(delta <= policy["atol"] + policy["rtol"] * np.abs(want).astype("float64")):
            limit = policy["atol"] + policy["rtol"] * np.abs(want).astype("float64")
            worst = np.unravel_index(np.argmax(delta - limit), delta.shape)
            index = tuple(int(item) for item in worst)
            failed = int(np.count_nonzero(delta > limit))
            raise OutputMismatch(
                f"Output {i} exceeds task tolerance at {index}, "
                f"actual={actual[worst]}, expected={want[worst]}, "
                f"error={delta[worst]:.8g}, limit={limit[worst]:.8g}, "
                f"failing_elements={failed}/{want.size}, max absolute error {maximum:g}",
                i, "tolerance", failing_elements=failed, total=want.size,
                max_abs=maximum if math.isfinite(maximum) else None)
        errors.append(maximum)
    return errors


def gpu_clocks():
    clocks = []
    for root in Path("/sys/class/devfreq").glob("*gpu*"):
        fields = {}
        for key in ("governor", "min_freq", "cur_freq", "max_freq"):
            try:
                fields[key] = (root / key).read_text().strip()
            except OSError:
                pass
        clocks.append(fields)
    return clocks


def gpu_frequency_matches(backend, report):
    freq = {"rk3588_gpu": "1000000000", "jetson_gpu": "1300500000"}[backend]
    return all(
        len(snapshot) == 1 and snapshot[0].get("cur_freq") == freq
        and snapshot[0].get("min_freq") == freq == snapshot[0].get("max_freq")
        for snapshot in (report["gpu_before"], report["gpu_after"])
    )


def rk_environment():
    """Best-effort readings outside the timed interval. Availability depends on the kernel."""
    readings = {}
    for pattern in ("devices/system/cpu/cpufreq/policy*/scaling_cur_freq",
                    "class/devfreq/*dmc*/cur_freq", "class/thermal/thermal_zone*/temp"):
        for path in Path("/sys").glob(pattern):
            try:
                readings[str(path)] = int(path.read_text().strip())
            except (ValueError, OSError):
                continue
    return readings


def check_readonly(args, data, keys):
    for i, (tensor, name) in enumerate(zip(args, keys, strict=True)):
        actual = tensor.numpy()
        expected = data[name]
        if actual.dtype != expected.dtype or actual.shape != expected.shape or not np.array_equal(actual, expected):
            raise ValueError(f"Program modified read-only argument {i}")


def system_memory():
    path = Path("/proc/meminfo")
    if not path.exists():
        return {}
    return {s.split(":")[0]: int(s.split()[1]) * 1024 for s in path.read_text().splitlines()
            if s.startswith(("MemAvailable:", "MemTotal:"))}


def guard_memory(required_bytes=0):
    # A shared-memory Mali driver can exhaust system RAM without growing worker RSS.
    fields = system_memory()
    reserve = max(1024**3, fields.get("MemTotal", 0) // 10)
    available = fields.get("MemAvailable", math.inf)
    if available < reserve + required_bytes:
        raise MemoryError(f"Insufficient system RAM for another dispatch "
                          f"({available} B, reserve {reserve} B, requested {required_bytes} B)")


def rk_allocator(job, report=None):
    """Apply one VM allocator to both sides and all ten segments.

    TVM 0.23 OpenCL buffer allocation uses the device pool even when the
    VM was configured as naive. For large segments, returning buffers to
    that same pool avoids retaining another set on each invocation.
    """
    memory = system_memory()
    total = memory.get("MemTotal")
    requested = job.get("rk_storage_bytes")
    # Include three checks, a separate trace, and the hidden pre-call of
    # each probe, warmup and scored/discarded time_evaluator invocation.
    calls = 4 + 2 * (1 + 10 + 11)
    reserve = max(1024**3, (total or 0) // 10)
    available = memory.get("MemAvailable")
    demand = calls * requested if requested is not None else None
    if not total or available is None or demand is None:
        reason = "unknown_demand_or_capacity"
    elif demand > available - reserve:
        reason = "reuse_required"
    else:
        reason = "fits_without_reuse"
    if report is not None:
        report["rk_allocator_decision"] = dict(
            reason=reason, total_bytes=total, available_bytes=available, reserve_bytes=reserve,
            calls_per_arm=calls, estimated_requests_bytes=demand)
    return "naive" if reason == "fits_without_reuse" else "pooled"


class SavedEntry:
    def __init__(self, vm, entry, args, device, storage_bytes=0):
        self.vm, self.device = vm, device
        self.storage_bytes = storage_bytes
        self.timers = {}
        vm.save_function(entry, "ekb_time", *args, include_return=False)

    def time_evaluator(self, number):
        guard_memory((number + 1) * self.storage_bytes)
        if number not in self.timers:
            self.timers[number] = self.vm.time_evaluator(
                "ekb_time", self.device, number=number, repeat=1, min_repeat_ms=0)
        self.device.sync()
        ms = float(self.timers[number]().mean) * 1000
        self.device.sync()
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError("Invalid device latency")
        return ms

    def warmup_to_target(self, *, evaluator_number, target_duration_ms, minimum_invocations):
        elapsed = calls = 0
        while calls < minimum_invocations or elapsed < target_duration_ms:
            elapsed += self.time_evaluator(evaluator_number) * evaluator_number
            calls += evaluator_number
        return WarmupEvidence(calls, elapsed)


def native_sources(module):
    if module.kind == "llvm":
        yield module.inspect_source()
    else:
        for child in module.imports:
            yield from native_sources(child)


def compile_program(job, name, report):
    import tvm
    import tvm_ffi

    backend = job["backend"]
    if job.get("reuse_compiled"):
        return tvm.runtime.load_module(f"./{name}.so")
    sources = []
    edits = job.get("native") if name == "candidate" else None
    if edits or job["export"]:
        from native import fingerprint, link_android, replace_source
    if backend in ("rk3588_gpu", "jetson_gpu"):
        kind = "cuda" if backend == "jetson_gpu" else "opencl"
        if kind == "cuda":
            import tvm.contrib.nvcc

        def capture(source, *_):
            if edits:
                source = replace_source(source, edits, len(sources), backend)
            sources.append(source)
            return source
        tvm_ffi.register_global_func(f"tvm_callback_{kind}_postproc", capture, override=True)
    mod = tvm.ir.load_json(Path(f"{name}.json").read_text())
    target = tvm.target.Target(job["target"], host=job.get("host_target"))
    ex = tvm.compile(mod, target=target)
    if backend == "vivo_cpu" and edits:
        code, = native_sources(ex.mod)
        sources = [replace_source(code, edits, 0, backend)]
    if edits and len(sources) != len(edits):
        raise ValueError("Generated module count changed since export")
    if job.get("save_compiled"):
        ex.export_library(f"{name}.so")
    if job["export"]:
        ext = {"jetson_gpu": "cu", "rk3588_gpu": "cl"}.get(backend, "ll")
        if ext == "ll" and not edits:
            sources = list(native_sources(ex.mod))
        if not sources:
            raise RuntimeError(f"No generated .{ext} for this module")
        for i, code in enumerate(sources):
            path = Path("out") / f"{name}_{i}.{ext}"
            path.write_text(code)
            report.setdefault("sources", []).append(path.name)
            report.setdefault("source_hashes", {})[path.name] = fingerprint(code, backend)
    if backend == "vivo_cpu" and (not job["export"] or job["link"]):
        from tvm.contrib import ndk
        if edits:
            link_android(ex, sources[0], f"{name}.so", ndk.create_shared)
        else:
            ex.export_library(f"{name}.so", fcompile=ndk.create_shared)
        report["ndk_linked"] = True
    return ex


def run(job, report):
    import tvm

    backend = job["backend"]
    if job.get("rk_big_cores"):
        allowed = {4, 5, 6, 7}
        if backend != "rk3588_gpu" or not allowed.issubset(os.sched_getaffinity(0)):
            raise RuntimeError("The requested RK3588 CPU cores are unavailable")
        os.sched_setaffinity(0, allowed)
        if os.sched_getaffinity(0) != allowed:
            raise RuntimeError("Failed to pin the OpenCL worker")
    report.update(tvm=tvm.__version__, python=platform.python_version())
    if tvm.__version__ != job["tvm"]:
        raise RuntimeError(f"TVM version mismatch, host {job['tvm']}, worker {tvm.__version__}")
    report["stage"] = "compile"
    executables = {}
    for role in job["programs"]:
        report["role"] = role
        executables[role] = compile_program(job, role, report)
        report[role + "_compiled"] = True
    if job["export"]:
        report.update(status="exported", stage="export")
        return
    report["stage"] = "device"
    session = uuid.uuid4().hex
    remote = None
    if backend == "vivo_cpu":
        from tvm import rpc
        remote = rpc.connect("127.0.0.1", job["rpc_port"], session_timeout=job["timeout"])
        remote.get_function("runtime.config_threadpool")(1, 8)
        if int(remote.get_function("runtime.NumThreads")()) != 8:
            raise RuntimeError("Android runtime did not accept the requested 8 threads")
        for role in executables:
            path = f"ekb_{session}_{role}.so"
            remote.upload(f"{role}.so", target=path)
            executables[role] = remote.load_module(path)
        dev = remote.cpu(0)
        hardware = {"rpc": "android", "threads": 8, "requested_affinity_mode": 1,
                    "serial_sha256": job["serial_sha256"]}
    else:
        dev = {"local": tvm.cpu, "jetson_gpu": tvm.cuda, "rk3588_gpu": tvm.opencl}[backend](0)
        if not dev.exist:
            raise RuntimeError(f"{backend} device unavailable")
        hardware = {"machine": platform.machine(), "os": platform.system(),
                    "host_sha256": digest(platform.node()), "threads": os.getenv("TVM_NUM_THREADS")}
        if backend != "local":
            hardware.update(device=dev.device_name, compute_version=dev.compute_version)
            if backend == "rk3588_gpu":
                hardware["worker_cpu_affinity"] = sorted(os.sched_getaffinity(0))
            report["gpu_before"] = gpu_clocks()
    report["hardware"] = hardware
    if job.get("tuned_on") is not None:
        # Worker affinity can be selected separately for the validation run.
        if set(job["tuned_on"]) != set(hardware):
            raise ValueError("Incomplete tuning device information")
        for key, expected in job["tuned_on"].items():
            if key != "worker_cpu_affinity" and hardware.get(key) != expected:
                raise ValueError(f"TVM search and evaluation differ in {key}")
    options = {}
    if backend == "rk3588_gpu":
        report["rk_allocator"] = job.get("rk_allocator") or rk_allocator(job, report)
        report["rk_storage_bytes"] = job.get("rk_storage_bytes")
        options["memory_cfg"] = report["rk_allocator"]
    arms = {}
    report["checks"] = []
    with np.load("data.npz", allow_pickle=False) as data:
        for role, ex in executables.items():
            report.update(stage="load", role=role)
            vm = tvm.relax.VirtualMachine(ex, dev, **options)
            meta = job["programs"][role]
            entry = meta["entry"]
            fixed = [tvm.runtime.tensor(data[k], device=dev) for k in meta["fixed"]]
            report["stage"] = "correctness"
            for case in job["cases"]:
                guard_memory(meta.get("storage_bytes", 0))
                report["seed"] = case["seed"]
                args = [tvm.runtime.tensor(data[k], device=dev) for k in case["inputs"]] + fixed
                if remote is None:
                    out = vm[entry](*args)
                else:
                    vm.set_input(entry, *args)
                    vm.invoke_stateful(entry)
                    out = vm.get_outputs(entry)
                dev.sync()
                try:
                    errors = check(out, (data[k] for k in case["expected"]), job["output"], job["contract"])
                except OutputMismatch as failure:
                    report["mismatch"] = failure.diagnostic
                    raise
                if meta.get("submitted"):
                    check_readonly(args, data, case["inputs"] + meta["fixed"])
                report["checks"].append({"role": role, "seed": case["seed"], "max_abs": errors})
                if case["seed"] == 0:
                    timed_args = args
                del out
            report[role + "_correct"] = True
            arms[role] = SavedEntry(vm, entry, timed_args, dev, meta.get("storage_bytes", 0))
            if (role == "candidate" or job.get("trace_baseline")) and remote is None and job.get("trace", True):
                trace_field = "observed_storage" if role == "candidate" else "baseline_observed_storage"
                # Keep this VM separate. No callback runs on either timing VM.
                try:
                    from vm_trace import observe
                    guard_memory(meta.get("storage_bytes", 0))
                    report[trace_field] = observe(ex, dev, timed_args, entry, options)
                except MemoryError:
                    raise
                except Exception as error:
                    report[trace_field] = {"status": "unavailable", "reason": str(error)[-500:]}
    for key in ("role", "seed"):
        report.pop(key, None)
    if job["check_only"]:
        report.update(status="checked", stage="done")
        return
    report["stage"] = "timing"
    domain = TimingDomain(backend, digest(hardware), job["target"], job["policy"],
                          digest([tvm.__version__, tvm.support.libinfo().get("GIT_COMMIT_HASH")]),
                          digest([hardware, tvm.__version__]), session)
    config = (TimingConfig(outer_pairs=11, evaluator_maximum_number=1, warmup_minimum_invocations=10,
                           warmup_duration_basis="fixed_dispatch_count")
              if backend == "rk3588_gpu" else TimingConfig(warmup_minimum_invocations=5, minimum_warmup_duration_ms_per_side=100.0))
    if backend == "rk3588_gpu":
        report["system_before"] = rk_environment()
    measured = run_paired_timing(arms["candidate"], arms["baseline"], candidate_domain=domain,
                                baseline_domain=domain, config=config,
                                environment=TimingEnvironment(True, hardware))
    if backend == "rk3588_gpu":
        report["system_after"] = rk_environment()
    if "gpu_before" in report:
        report["gpu_after"] = gpu_clocks()
        report["paper_clock_verified"] = gpu_frequency_matches(backend, report)
    report["sessions"] = [measured.to_manifest()]
    if measured.stable:
        require_stable_timing(measured)


def segment_run(job, path):
    child = {"stage": "startup", "status": "failed"}
    try:
        first = path.name == "segment_0.json"
        run(dict(job, trace=first, save_compiled=first, reuse_compiled=not first), child)
    except Exception as error:
        child["error"] = f"{type(error).__name__}: {error}"[-2400:]
        traceback.print_exc()
    path.write_text(json.dumps(child, allow_nan=False))


def segment_process(job, path):
    # A clean single-threaded Linux parent may share imports. It never opens
    # a GPU context. Otherwise use a fresh interpreter for each Mali session.
    if sys.platform.startswith("linux") and len(os.listdir("/proc/self/task")) == 1:
        pid = os.fork()
        if pid == 0:
            try:
                segment_run(job, path)
                os._exit(0)
            except BaseException:
                traceback.print_exc()
                os._exit(1)
        _, status = os.waitpid(pid, 0)
        if status:
            raise RuntimeError(f"OpenCL segment failed with wait status {status}")
    else:
        subprocess.run([sys.executable, "-B", __file__, str(path), job["rk_allocator"]], check=True)


def measure(job, result):
    if job["backend"] == "rk3588_gpu" and not job["export"] and not job["check_only"]:
        # The Mali g24p0 driver retains event resources for the lifetime of a context.
        import tvm
        job["rk_allocator"] = rk_allocator(job, result)
        sessions = []
        clocks = []
        for i in range(10):
            result.update(stage="opencl_segment", segment=i)
            path = Path(f"segment_{i}.json")
            segment_process(job, path)
            child = json.loads(path.read_text())
            if "sessions" not in child:
                result.update(child)
                return
            if child["rk_allocator"] != job["rk_allocator"]:
                raise ValueError("OpenCL allocator changed between sessions")
            clocks.append({k: child[k] for k in ("gpu_before", "gpu_after", "paper_clock_verified", "rk_allocator",
                                                 "system_before", "system_after")})
            sessions.extend(child["sessions"])
            result.update(child, sessions=sessions)
        result.pop("segment", None)
        result["segment_clocks"] = clocks
        result["paper_clock_verified"] = all(c["paper_clock_verified"] for c in clocks)
    else:
        run(job, result)
    if job["export"] or job["check_only"]:
        return
    summary = recompute(result["sessions"], job["backend"])
    result.update(timing=summary, timing_valid=summary["stable"])
    if not summary["stable"]:
        result["status"] = "unstable"
        return
    result.update(status="passed", latency_ms=summary["candidate_ms"],
                  baseline_ms=summary["baseline_ms"], stage="done")
    if not job["self_check"]:
        result["speedup"] = summary["median_speedup"]


def verify_baseline(job, report):
    """Check a selected schedule outside the Mali search process."""
    if job["backend"] != "rk3588_gpu":
        return run(job, report)
    path = Path(f"selection_{uuid.uuid4().hex}.json")
    subprocess.run([sys.executable, "-B", __file__, str(path), "verify"], check=True)
    report.update(json.loads(path.read_text()))
    if report.get("status") != "checked" or not report.get("baseline_correct"):
        raise RuntimeError(report.get("error", "Incomplete OpenCL baseline check"))


if __name__ == "__main__":
    result = {"stage": "startup", "status": "failed"}
    child = len(sys.argv) == 3
    try:
        job = json.loads(Path("job.json").read_text())
        if child and sys.argv[2] == "verify":
            if job["backend"] != "rk3588_gpu" or not job.get("tune") or not job["check_only"]:
                raise ValueError("Expected a Mali tuning job")
            run(job, result)
        elif child:
            if sys.argv[2] not in ("pooled", "naive"):
                raise ValueError("Invalid RK3588 allocator")
            job["rk_allocator"] = sys.argv[2]
            segment_run(job, Path(sys.argv[1]))
            sys.exit(0)
        elif job.get("tune"):
            from tuning import tune
            tune(job, result, verify_baseline, gpu_clocks)
        else:
            measure(job, result)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"[-2400:]
        traceback.print_exc()
    Path(sys.argv[1] if child else "out/result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2))
