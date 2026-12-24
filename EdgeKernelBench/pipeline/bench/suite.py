"""One attempt per task. Missing programs and failed runs stay in the denominator."""

import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from collections import Counter

from .catalog import profiles, get_task, sha
from .compiler import TARGETS
from . import budgets
from .budgets import agent_tasks as _agent_tasks
from pipeline.memory import verdict
from pipeline.workflow.candidate_builder import _tree_from_dict
from pipeline.workflow.measurement import recompute
from pipeline.workflow.numerical_policy import validate_correctness_contract

_GPU = {"jetson_gpu", "rk3588_gpu"}
_SHA256 = re.compile("[0-9a-f]{64}")


def _validate_plan(plan):
    backend, scenario = plan["backend"], plan["scenario"]
    tasks, scope = plan["tasks"], plan["scope"]
    if backend not in TARGETS or scope not in ("agent", "subset", "scenario"):
        raise ValueError("Unknown backend or suite scope")
    budgets.validate(plan.get("memory_budget", "paper"), backend, scenario)
    available = profiles(scenario).keys()
    if (not isinstance(tasks, list) or not tasks or len(set(tasks)) != len(tasks)
            or not set(tasks) <= available):
        raise ValueError("Choose unique task IDs from the selected scenario")
    if scope == "scenario" and set(tasks) != available:
        raise ValueError("A scenario run must include every task in the scenario")
    if scope == "agent" and set(tasks) != _agent_tasks(backend, scenario):
        raise ValueError("An agent run must include the complete budgeted subset")
    for flag in ("require_clock", "reference", "rk_big_cores", "generated"):
        if type(plan.get(flag, False)) is not bool:
            raise ValueError(f"Invalid plan flag {flag}")
    if plan["baseline"] == "TVM":
        receipts = plan.get("tvm_receipts", {})
        if not set(receipts) <= set(tasks) or not all(_SHA256.fullmatch(v) for v in receipts.values()):
            raise ValueError("Invalid TVM receipt hashes")
    elif plan["baseline"] not in ("custom", "tvm_default") or plan.get("reference"):
        raise ValueError("Invalid baseline or incompatible reference option")
    if ((plan.get("require_clock") and backend not in _GPU)
            or (plan.get("rk_big_cores") and backend != "rk3588_gpu")):
        raise ValueError("The device does not support the requested timing controls")


def verified_clocks(report):
    from .worker import gpu_frequency_matches
    backend = report["backend"]
    if backend not in _GPU or report.get("paper_clock_verified") is not True:
        return False
    readings = report.get("segment_clocks", []) if backend == "rk3588_gpu" else [report]
    return (len(readings) == len(report["sessions"]) and gpu_frequency_matches(backend, report)
            and all(item["paper_clock_verified"] is True and gpu_frequency_matches(backend, item)
                    for item in readings))


def _check_search(report, plan, name):
    from .baselines import HOSTS, DATABASE_FILES, NO_SEARCH, NO_SEARCH_REASON

    search = report["tvm_search"]
    kernels = search["selection"]["kernels"]
    traces = search["selection"]["traces"]
    if (report["host_target"] != HOSTS[plan["backend"]]
            or search["receipt_sha256"] != plan["tvm_receipts"][name]
            or type(search["records"]) is not int or type(search["budget"]["max_trials_global"]) is not int
            or search["budget"]["max_trials_global"] < 1):
        raise ValueError("Incorrect TVM search identity or budget")
    if search.get("mode") == NO_SEARCH:
        if (kernels != [] or traces != {} or search["records"] or search["database_sha256"]
                or search["reason"] != NO_SEARCH_REASON):
            raise ValueError("Unexpected tuning evidence for a Relax-only program")
    elif (search.get("mode", "metaschedule") != "metaschedule"
            or not isinstance(kernels, list) or not kernels or len(set(kernels)) != len(kernels)
            or not isinstance(traces, dict) or not traces or not set(traces) <= set(kernels)
            or not all(isinstance(k, str) and k for k in kernels)
            or not all(_SHA256.fullmatch(key) for key in traces.values())
            or set(search["database_sha256"]) != set(DATABASE_FILES)
            or not all(_SHA256.fullmatch(key) for key in search["database_sha256"].values())
            or not len(traces) <= search["records"] <= search["budget"]["max_trials_global"]):
        raise ValueError("Incorrect TVM search identity, coverage or budget")
    hardware = report["hardware"]
    if (set(hardware) != set(search["hardware"]) or
            any(hardware.get(k) != v for k, v in search["hardware"].items() if k != "worker_cpu_affinity")):
        raise ValueError("TVM search and measurement used different hardware")


def _check_domain(report, plan):
    from .worker import digest

    hardware = report["hardware"]
    backend = plan["backend"]
    policy = "android_kBig_8" if backend == "vivo_cpu" else "default"
    domain = report["sessions"][0]["domain"]
    if (report["score_scope"] != _scope_type(plan) or report["self_check"] is not False
            or not hardware or not report["tvm"] or report["tvm"] != report["host_tvm"]
            or domain["target"] != report["target"] or domain["runtime_policy_id"] != policy
            or domain["device_identity_sha256"] != digest(hardware)
            or domain["runtime_identity_sha256"] != digest([hardware, report["tvm"]])
            or not _SHA256.fullmatch(domain["compiler_identity_sha256"])
            or any(not isinstance(s["domain"]["session_id"], str)
                   or s["environment"]["checks"] != hardware or s["environment"]["reasons"]
                   for s in report["sessions"])):
        raise ValueError("Timing environment does not match the worker")
    if backend == "vivo_cpu" and (hardware.get("rpc") != "android" or hardware.get("threads") != 8
                                  or hardware.get("requested_affinity_mode") != 1
                                  or not _SHA256.fullmatch(hardware["serial_sha256"])):
        raise ValueError("Missing Android device or thread policy")
    if backend in _GPU and not hardware.get("device"):
        raise ValueError("Missing GPU identity")
    if backend == "rk3588_gpu" and "rk_allocator" in report:
        mode = report["rk_allocator"]
        segments = report["segment_clocks"]
        if (mode not in ("pooled", "naive") or len(segments) != 10
                or any(s["rk_allocator"] != mode for s in segments)):
            raise ValueError("Inconsistent RK3588 VM allocators")
    if plan.get("rk_big_cores") and hardware.get("worker_cpu_affinity") != [4, 5, 6, 7]:
        raise ValueError("Unexpected RK3588 process affinity")


def _scope_type(plan):
    if plan.get("reference") or plan["backend"] == "local" or plan["baseline"] == "tvm_default":
        return "diagnostic"
    return "edge"


def _checks(report):
    validate_correctness_contract(report["correctness_contract"], expected_task_source_sha256=report["source_sha256"])
    task = report["task_spec"]
    if task["task_id"] != report["task_id"] or task["execution_mode"] != "eval":
        raise ValueError("Incorrect task specification")
    outputs = _tree_from_dict(task["output_spec"]).tensor_leaves()
    checks = []
    for item in report.get("checks", []):
        errors = item["max_abs"]
        if (type(item["seed"]) is not int or not isinstance(errors, list) or not errors
                or len(errors) != len(outputs)
                or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in errors)
                or any(x and spec.dtype.startswith(("int", "uint", "bool")) for x, spec in zip(errors, outputs))):
            raise ValueError("Invalid correctness check")
        checks.append((item["role"], item["seed"]))
    return checks


def _trace_matches(memory, trace):
    """Reconstruct the peak of non-output VM allocations from their lifetimes."""
    blocks = trace.get("storage_requests")
    if (trace.get("method") != "vm.set_instrument" or type(trace["calls"]) is not int
            or trace["calls"] < 0 or not isinstance(blocks, list)):
        return False
    deltas = Counter()
    for block in blocks:
        start, end, size = block["allocated_at"], block["last_live_at"], block["bytes"]
        if (any(type(x) is not int for x in (start, end, size))
                or not 1 <= start <= end <= trace["calls"] or size < 0 or type(block["output"]) is not bool):
            return False
        if not block["output"]:
            deltas[start] += size
            deltas[end + 1] -= size
    live = peak = 0
    for i in sorted(deltas):
        live += deltas[i]
        peak = max(peak, live)
    return (memory.get("vm_intermediates_match") is True and len(blocks) == memory["storage_count"]
            and sum(b["output"] for b in blocks) == memory["excluded_output_blocks"]
            and peak == trace["intermediate_peak_bytes"] == memory["intermediate_peak_bytes"])


def _consistent_peak(memory):
    peak = memory["peak_bytes"]
    low, high = memory.get("peak_lower_bytes", peak), memory.get("peak_upper_bytes", peak)
    vm, workspace = memory["intermediate_peak_bytes"], memory["workspace_peak_bytes"]
    w_low = memory.get("workspace_lower_bytes", workspace)
    w_high = memory.get("workspace_upper_bytes", workspace)
    if (any(type(n) is not int or n < 0 for n in (low, high, vm, w_low, w_high))
            or peak != (low if low == high else None) or low > high or w_low > w_high
            or not max(vm, w_low) <= low <= vm + w_low or not max(vm, w_high) <= high <= vm + w_high):
        return False
    if peak is not None:
        event = memory.get("peak_event") or {}
        a, b = event.get("intermediate_bytes"), event.get("workspace_bytes")
        if (type(a) is not int or type(b) is not int or not 0 <= a <= vm
                or not 0 <= b <= w_high or a + b != peak):
            return False
    return True


def _memory(report, limit):
    memory = report.get("memory") or {}
    if memory.get("status") != "estimated":
        return memory.get("status", "unavailable"), None
    trace = report.get("observed_storage") or {}
    evidence = "plan_only"
    if "intermediate_peak_bytes" in trace:
        if not _trace_matches(memory, trace):
            return "trace_mismatch", None
        evidence = "vm_checked"
    if not limit:
        return evidence, None
    if (memory.get("budget_bytes") != limit["budget_bytes"] or memory.get("paper_id") != limit["paper_id"]
            or memory.get("budget_source", "paper") != limit["budget_source"]):
        return "budget_mismatch", None
    gpu = report["backend"] in _GPU
    if gpu and evidence != "vm_checked":
        return evidence, None
    if limit["budget_source"] == "tvm":
        baseline = report["baseline_memory"]
        if (not _consistent_peak(baseline) or
                (gpu and not _trace_matches(baseline, report.get("baseline_observed_storage", {})))):
            return "baseline_unverified", None
    if not _consistent_peak(memory):
        return "invalid_plan", None
    outcome = verdict(memory, limit["budget_bytes"])
    if memory.get("within_budget") is not outcome:
        return "budget_mismatch", None
    return evidence, outcome


def _outcome(report, plan, name):
    if any(report[key] != plan[key] for key in ("backend", "scenario")) or report["task_id"] != name:
        raise ValueError("Run identity mismatch")
    row = {"task_id": name, "status": report["status"], "compiled": False, "correct": False,
           "valid": False, "speedup": None, "within_budget": None, "memory_evidence": "unscored"}
    if row["status"] in ("reference", "exported", "checked"):
        return row
    if row["status"] not in ("passed", "failed", "unstable", "clock_unverified"):
        raise ValueError("Unknown evaluation status")
    if plan.get("reference"):
        if report.get("implementation") != "tvm_default" or report.get("candidate_sha256"):
            raise ValueError("Expected a reference diagnostic")
    elif report.get("self_check") or not report.get("candidate_sha256"):
        return row
    elif report.get("implementation") != "submitted" or not _SHA256.fullmatch(report["candidate_sha256"]):
        raise ValueError("Missing submitted program identity")
    for key in ("candidate_sha256", "baseline_sha256"):
        if key in plan and plan[key].get(name) != report.get(key):
            raise ValueError("Program differs from the suite input")
    source, _, profile_hash = get_task(plan["scenario"], name)
    target = TARGETS[plan["backend"]]
    if plan["baseline"] == "TVM":
        from .baselines import target_for
        target = target_for(plan["backend"])
    if (type(report["parameter_seed"]) is not int or report["parameter_seed"] != 0
            or report["source_sha256"] != sha(source) or report["profile_sha256"] != profile_hash
            or report["target"] != target or report["baseline"] != plan["baseline"]):
        raise ValueError("Task source, profile, target or baseline mismatch")
    row["compiled"] = report.get("candidate_compiled") is True
    if not row["compiled"]:
        return row
    checks = _checks(report)
    expected = [(role, seed) for role in ("candidate", "baseline") for seed in range(3)]
    row["correct"] = report.get("candidate_correct") is True and checks[:3] == expected[:3]
    if report["status"] not in ("passed", "unstable"):
        return row
    if (not row["correct"] or report.get("baseline_compiled") is not True
            or report.get("baseline_correct") is not True or checks != expected):
        raise ValueError("Incomplete correctness evidence")
    if plan["baseline"] == "TVM":
        _check_search(report, plan, name)
        row["tvm_search_mode"] = report["tvm_search"].get("mode", "metaschedule")
        row["tvm_receipt_sha256"] = report["tvm_search"]["receipt_sha256"]
    elif plan["baseline"] == "custom" and not _SHA256.fullmatch(report["baseline_sha256"]):
        raise ValueError("Missing custom baseline identity")
    _check_domain(report, plan)
    if plan["backend"] in _GPU:
        row["clock_verified"] = verified_clocks(report)
        if plan["backend"] == "rk3588_gpu":
            row["rk_allocator"] = report.get("rk_allocator")
    if plan.get("require_clock") and not row.get("clock_verified"):
        raise ValueError("Missing clock evidence")
    summary = recompute(report["sessions"], plan["backend"])
    baseline = report.get("baseline_memory") if plan["baseline"] == "TVM" else None
    limit = budgets.resolve(plan.get("memory_budget", "paper"), report, baseline)
    row["budget_source"] = limit["budget_source"] if limit else None
    memory = report.get("memory") or {}
    row["peak_temporary_memory_bytes"] = (memory.get("peak_bytes")
                                          if memory.get("status") == "estimated" else None)
    row["budget_bytes"] = limit["budget_bytes"] if limit else None
    if report["status"] == "unstable":
        # Memory is observed in a separate run. Jitter invalidates speed only.
        if (summary["stable"] or report["timing_valid"] is not False or report["timing"] != summary
                or any(report.get(k) is not None for k in ("speedup", "latency_ms", "baseline_ms"))):
            raise ValueError("Invalid unstable timing evidence")
        row["memory_evidence"], row["within_budget"] = _memory(report, limit)
        return row
    if (not summary["stable"] or report["timing_valid"] is not True or report["timing"] != summary
            or report["speedup"] != summary["median_speedup"] or report["latency_ms"] != summary["candidate_ms"]
            or report["baseline_ms"] != summary["baseline_ms"]):
        raise ValueError("Timing summary disagrees with raw sessions")
    row["memory_evidence"], row["within_budget"] = _memory(report, limit)
    return dict(row, valid=True, speedup=summary["median_speedup"])


def summarize(root):
    try:
        plan = json.loads((root / "plan.json").read_text())
        _validate_plan(plan)
    except (TypeError, KeyError, AttributeError) as error:
        raise ValueError("Malformed suite plan") from error
    tasks = plan["tasks"]
    rows = []
    identities = set()
    sessions = set()
    for name in tasks:
        path = root / name / "result.json"
        try:
            result = json.loads(path.read_text())
            if plan.get("generated") and result.get("candidate_sha256") is not None:
                if result["candidate_sha256"] != sha((path.parent / "candidate.py").read_text()):
                    raise ValueError("Saved generated program differs from the measured candidate")
            row = _outcome(result, plan, name)
            if row["valid"] or row.get("within_budget") is not None:
                tokens = {session["domain"]["session_id"] for session in result["sessions"]}
                if sessions.intersection(tokens):
                    raise ValueError("Timing session reused across tasks")
                sessions.update(tokens)
                domain = result["sessions"][0]["domain"]
                identities.add(tuple(domain[k] for k in ("device_identity_sha256", "runtime_identity_sha256",
                                                          "compiler_identity_sha256", "target", "runtime_policy_id")))
        except (KeyError, ValueError, OSError, TypeError, IndexError, ArithmeticError, AttributeError) as error:
            row = {"task_id": name, "status": "invalid_record" if path.exists() else "missing",
                   "error": str(error), "valid": False}
        rows.append(row)
    if len(identities) > 1:
        raise ValueError("Cannot aggregate across different hardware, runtimes or compiler targets")
    valid = [r["speedup"] for r in rows if r["valid"]]
    total = len(tasks)
    counts = {k: sum(r.get(k) is True for r in rows) for k in ("compiled", "correct", "valid")}
    metrics = dict(total=total, **counts, compile_at_1=counts["compiled"] / total,
                   correct_at_1=counts["correct"] / total, fast_at_1=sum(x >= 1.0 for x in valid) / total,
                   geometric_mean_valid=math.exp(statistics.fmean(map(math.log, valid))) if valid else None,
                   budget_pass=sum(r.get("within_budget") is True for r in rows),
                   budget_exceeded=sum(r.get("within_budget") is False for r in rows))
    if plan["baseline"] == "TVM":
        metrics["valid_without_search"] = sum(r["valid"] and r["tvm_search_mode"] == "no_tunable_tasks"
                                              for r in rows)
    if plan["backend"] in _GPU:
        metrics["valid_with_verified_clock"] = sum(r["valid"] and r.get("clock_verified") is True for r in rows)
        metrics["valid_without_verified_clock"] = counts["valid"] - metrics["valid_with_verified_clock"]
    if plan["backend"] == "rk3588_gpu":
        metrics["valid_by_allocator"] = dict(Counter(
            r.get("rk_allocator") or "unspecified" for r in rows if r["valid"]))
    if plan["scope"] == "agent":
        metrics["budget_unknown"] = total - metrics["budget_pass"] - metrics["budget_exceeded"]
        passed = metrics["budget_pass"]
        complete = metrics["budget_unknown"] == 0
        metrics["mbsr"] = passed / total if complete else None
        metrics["mbsr_percent"] = 100 * passed / total if complete else None
        metrics["mbsr_method"] = "compiler estimate of peak temporary memory usage"
    payload = dict(backend=plan["backend"], scenario=plan["scenario"], baseline=plan["baseline"],
                   implementation="tvm_default" if plan.get("reference") else "submitted",
                   scope_type=_scope_type(plan),
                   clock_policy=("required" if plan.get("require_clock") else "reported")
                   if plan["backend"] in _GPU else "not_applicable",
                   rk_big_cores=plan.get("rk_big_cores", False),
                   memory_budget=plan.get("memory_budget", "paper"), scope=plan["scope"], metrics=metrics, tasks=rows)
    (root / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(baseline=plan["baseline"], scope_type=_scope_type(plan), **metrics), indent=2))
    return int(counts["valid"] < total)


def run_suite(args):
    available = profiles(args.scenario)
    tasks = args.tasks or sorted(available)
    if args.agent_set:
        tasks = sorted(_agent_tasks(args.backend, args.scenario))
    scope = "agent" if args.agent_set else "subset" if args.tasks else "scenario"
    plan = dict(backend=args.backend, scenario=args.scenario, tasks=tasks, scope=scope,
                baseline="TVM" if args.tvm_db else "custom" if args.baselines else "tvm_default",
                memory_budget=args.memory_budget, reference=args.reference, require_clock=args.require_clock,
                rk_big_cores=args.rk_big_cores, generated=bool(args.generator))
    if args.tvm_db:
        from .baselines import case_path
        plan["tvm_receipts"] = {}
        for name in tasks:
            path = case_path(args.tvm_db, args.backend, args.scenario, name) / "result.json"
            if name in available and path.is_file():
                plan["tvm_receipts"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    _validate_plan(plan)
    for key, directory in (("candidate_sha256", args.candidates), ("baseline_sha256", args.baselines)):
        if directory:
            plan[key] = {}
            for name in tasks:
                try:
                    plan[key][name] = sha((directory / f"{name}.py").read_text())
                except (OSError, UnicodeError):
                    continue
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    budget = args.memory_budget
    if isinstance(budget, dict):
        budget = args.out / "budgets.json"
        budget.write_text(json.dumps(args.memory_budget, indent=2) + "\n")
    for i, name in enumerate(tasks, start=1):
        print(f"[{i}/{len(tasks)}] {name}", flush=True)
        root = args.out / name
        command = [sys.executable, "-m", "pipeline", "eval", "--task", name, "--out", str(root),
                   "--backend", args.backend, "--scenario", args.scenario, "--memory-budget", str(budget),
                   "--timeout", str(args.timeout), "--remote-tmp", args.remote_tmp]
        if args.ssh:
            command.extend(["--ssh", args.ssh])
        if args.generator:
            command.extend(["--generator", args.generator])
            if args.feedback_from:
                command.extend(["--feedback-from", str(args.feedback_from / name)])
        elif not args.reference:
            path = args.candidates / f"{name}.py"
            if not path.is_file():
                continue
            command.extend(["--candidate", str(path)])
        if args.rk_big_cores:
            command.append("--rk-big-cores")
        if args.require_clock:
            command.append("--require-clock")
        if args.tvm_db:
            command.extend(["--tvm-db", str(args.tvm_db)])
        if args.baselines:
            command.extend(["--baseline", str(args.baselines / f"{name}.py")])
        with (args.out / f"{name}.log").open("w") as log:
            try:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout * 2 + 240)
            except subprocess.TimeoutExpired:
                print("Host timeout", file=log)
    return summarize(args.out)
