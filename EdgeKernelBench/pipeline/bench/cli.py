"""Inspect, compile and evaluate EdgeKernelBench tasks."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import traceback

import numpy as np

from . import budgets
from .catalog import catalog, get_task, load, profiles, sha
from .compiler import TARGETS, SCENARIOS, build, import_reference, schedule
from .transport import run_worker, ssh_alias
from .lease import device_lease
from .feedback import feedback, read_feedback
from .suite import run_suite, summarize
from pipeline.memory import analyze_memory
from pipeline.workflow.response_parser import normalize_response


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def arrays(variant):
    values = {}
    cases = []
    for case in variant.hidden_cases:
        record = {"seed": case.seed}
        for key, tensors in (("inputs", case.inputs), ("expected", case.reference)):
            names = []
            for i, item in enumerate(tensors):
                name = f"seed{case.seed}_{key}_{i}"
                values[name] = item.value
                names.append(name)
            record[key] = names
        cases.append(record)
    return values, cases


def evaluate(args, report, root):
    report["stage"] = "task"
    source, _, profile_hash = get_task(args.scenario, args.task)
    path = root / "task.py"
    path.write_text(source)
    report.update(source_sha256=sha(source), profile_sha256=profile_hash)
    variant = load(path, args.task)
    task = variant.build_task
    contract = dict(variant.correctness_contract)
    report.update(task_spec=task.metadata(), correctness_contract=contract)
    data, cases = arrays(variant)
    if args.command == "reference":
        (args.out / "task.py").write_text(source)
        np.savez(args.out / "reference.npz", **data)
        np.savez(args.out / "state.npz", **{n: task.parameter(n) for n in task.parameter_names()},
                 **{n: task.buffer(n) for n in task.buffer_names()})
        report.update(status="reference", cases=cases)
        return
    report["stage"] = "build"
    import tvm
    export = args.command == "export"
    tuning = args.command == "tune"
    tuned = args.tvm_db is not None
    target = TARGETS[args.backend]
    if tuning or tuned:
        from . import baselines
        target = baselines.target_for(args.backend)
    report.update(target=target, host_tvm=tvm.__version__)
    if tuning or tuned:
        report["host_target"] = baselines.HOSTS[args.backend]
    baseline_plan = None
    if tuned:
        report.update(stage="tvm_baseline", baseline="TVM",
                      implementation="submitted" if args.generator or args.candidate else "tvm_default")
        baseline_plan, receipt = budgets.load_baseline(args.tvm_db, report)
    candidate = args.candidate
    if args.generator:
        report["stage"] = "generate"
        request = {"task_id": args.task, "scenario": args.scenario, "reference": source,
                   "backend": args.backend, "profile_sha256": profile_hash,
                   "interfaces": ["BuildResult", "from_relax", "from_tir"],
                   "memory_budget": budgets.resolve(args.memory_budget, report, baseline_plan),
                   "target": target, "task": task.metadata(), "tolerances": {k: contract[k] for k in ("atol", "rtol")},
                   "response": "Return Python source defining build(task) -> pipeline.interfaces.BuildResult"}
        if args.feedback_from:
            request["previous"] = read_feedback(args.feedback_from, report)
        with (args.out / "generator.log").open("w") as log:
            proc = subprocess.run(shlex.split(args.generator), input=json.dumps(request),
                                  stdout=subprocess.PIPE, stderr=log, text=True, check=True,
                                  timeout=args.timeout)
        candidate = args.out / "candidate.py"
        candidate.write_text(normalize_response(proc.stdout).source)
    report.update(stage="build", self_check=candidate is None and not (tuning or tuned),
                  implementation="tvm_default" if candidate is None else "submitted",
                  baseline="TVM" if tuning or tuned else "custom" if args.baseline else "tvm_default")
    selected_export = export and tuned and candidate is None
    if export and tuned and candidate is not None:
        # Use the evaluation target without applying baseline traces to the submission.
        report["export_target_receipt_sha256"] = receipt
    if tuning or selected_export:
        result = import_reference(path, variant)
        report["implementation"] = "TVM"
    elif candidate is not None:
        text = candidate.read_text()
        report["candidate_sha256"] = sha(text)
        result = build(text, task)
    else:
        result = import_reference(path, variant)
    programs = {"baseline" if selected_export or tuning else "candidate": result}
    if not export and not tuning and not args.ncu and (not args.check_only or tuned):
        if args.baseline:
            baseline = args.baseline.read_text()
            report["baseline_sha256"] = sha(baseline)
            programs["baseline"] = build(baseline, task)
        else:
            programs["baseline"] = result if candidate is None else import_reference(path, variant)
    job = dict(backend=args.backend, target=target, tvm=tvm.__version__,
               trace_baseline=tuning or tuned or args.backend == "rk3588_gpu", rk_big_cores=args.rk_big_cores,
               policy="android_kBig_8" if args.backend == "vivo_cpu" else "default",
               output=task.output_spec.to_dict(), contract=contract, cases=cases, programs={},
               export=export, check_only=args.check_only, link=args.link, self_check=report["self_check"], timeout=args.timeout,
               rpc_port=int(os.getenv("VIVO_RPC_PORT", "9490")),
               serial_sha256=sha(os.getenv("VIVO_SERIAL", "")))
    if tuning or tuned:
        job["host_target"] = report["host_target"]
    if args.native:
        from .native import load_edits
        job["native"] = load_edits(args.native, report)
    if args.ncu:
        job["ncu"] = True
        report["profiler"] = "ncu"
    report["stage"] = "lowering"
    for role, program in programs.items():
        submitted = candidate is not None if role == "candidate" else args.baseline is not None
        remainder = not submitted and args.task == "ekb_l1_091_mod" and tuple(task.init_args) == (0,)
        if remainder:
            report.setdefault("reference_lowering", {})[role] = "remainder_with_divisor_sign"
        if tuning:
            mod = baselines.lower(program, tvm.target.Target(target, host=job["host_target"]))
            job["tune"] = dict(max_trials_global=args.trials, max_trials_per_task=args.max_trials_per_task,
                               cost_model="xgb", task_scheduler="gradient")
        elif role == "baseline" and tuned:
            report["stage"] = "tvm_baseline"
            mod, proof = baselines.schedule(program, report, args.tvm_db, receipt)
            report["tvm_search"] = proof
            job["tuned_on"] = proof["hardware"]
            report["stage"] = "lowering"
        else:
            mod = schedule(program, args.backend)
        if remainder and not (role == "baseline" and tuned):
            from .compiler import lower_reference_remainder
            mod = lower_reference_remainder(mod, args.backend, for_search=tuning)
        ir_path = root / ("workload.json" if tuning else f"{role}.json")
        ir_path.write_text(tvm.ir.save_json(mod))
        if export:
            (args.out / "relax.py").write_text(program.mod.script(show_meta=True))
            (args.out / "scheduled.py").write_text(mod.script(show_meta=True))
            (args.out / "scheduled.json").write_bytes((root / f"{role}.json").read_bytes())
        fixed = []
        if not export:
            for i, param in enumerate(program.params):
                key = f"{'candidate' if program is result else role}_param_{i}"
                data[key] = param.value
                fixed.append(key)
        job["programs"][role] = {"entry": program.entry_name, "fixed": fixed, "submitted": submitted}
        if not tuning and (role == "candidate" or tuned or args.backend == "rk3588_gpu"):
            field = "memory" if role == "candidate" else "baseline_memory"
            try:
                memory_target = tvm.target.Target(job["target"], host=job.get("host_target"))
                report[field] = analyze_memory(mod, memory_target, backend=args.backend, entry=program.entry_name)
            except Exception as error:
                report[field] = {"status": "unavailable", "error": str(error)[-600:]}
    if "memory" in report and not args.native:
        limit = budgets.resolve(args.memory_budget, report, baseline_plan)
        if limit:
            report["memory"].update(limit)
    if args.native:
        # Edited kernels may use workspaces invisible to the IR memory planner.
        memory = report["memory"]
        if memory.get("status") == "estimated":
            memory["status"] = "ir_estimate"
        memory.update(within_budget=None, budget_bytes=None)
    if tuning:
        keys = cases[0]["inputs"] + job["programs"]["baseline"]["fixed"]
        job["integer_arguments"] = {k: [str(data[k].dtype), list(data[k].shape)]
                                    for k in keys if data[k].dtype.kind in "iu"}
    if args.backend == "rk3588_gpu":
        volumes = [report.get(k, {}).get("requested_storage_bytes")
                   for k in ("memory", "baseline_memory")]
        job["rk_storage_bytes"] = None if None in volumes else sum(volumes)
        for role, size in zip(("candidate", "baseline"), volumes):
            if role in job["programs"]:
                job["programs"][role]["storage_bytes"] = size or 0
    if export and args.ir_only:
        report.update(status="exported", stage="scheduled_ir", score_scope="diagnostic")
        return
    if not export:
        np.savez(root / "data.npz", **data)
    report["stage"] = "worker"
    if args.backend == "vivo_cpu" and not export:
        if not os.getenv("VIVO_SERIAL") or not os.getenv("TVM_NDK_CC"):
            raise ValueError("Set VIVO_SERIAL and TVM_NDK_CC, then start tools/vivo_rpc.sh")
        identity = "adb:" + os.environ["VIVO_SERIAL"]
        port = job["rpc_port"]
        forwards = subprocess.check_output(["adb", "forward", "--list"], text=True, timeout=15)
        if not any(line.split() == [os.environ["VIVO_SERIAL"], f"tcp:{port}", f"tcp:{port}"]
                   for line in forwards.splitlines()):
            raise ValueError("Missing ADB forward for VIVO_SERIAL. Start tools/vivo_rpc.sh")
    elif args.backend in ("rk3588_gpu", "jetson_gpu") and not args.offline:
        identity = "ssh:" + ssh_alias(args.backend, args.ssh)
    else:
        identity = "local"
    with device_lease(identity).hold(timeout_s=args.timeout):
        report.update(run_worker(root, job, args))
    if tuning:
        if report["status"] != "tuned":
            return
        search = report["search"]
        if search["records"]:
            search["database_sha256"] = baselines.database_hashes(args.out)
        memory_target = tvm.target.Target(target, host=job["host_target"])
        try:
            selected = baselines.selected(mod, memory_target, args.out, search)
            report["baseline_memory"] = analyze_memory(selected, memory_target, backend=args.backend,
                                                        entry=result.entry_name)
        except Exception as error:
            report["baseline_memory"] = {"status": "unavailable", "reason": str(error)[-600:]}
    for prefix in ("", "baseline_"):
        memory = report.get(prefix + "memory", {})
        observed = report.get(prefix + "observed_storage", {}).get("intermediate_peak_bytes")
        if observed is not None and memory.get("status") == "estimated":
            matched = memory["intermediate_peak_bytes"] == observed
            memory["vm_intermediates_match"] = matched
            if not matched:
                memory.update(status="trace_mismatch", within_budget=None)
    if tuning:
        return
    if not export:
        budgets.check(report)
    if args.require_clock and report.get("timing") and not report.get("paper_clock_verified"):
        # Keep the diagnostic samples, without a score under the requested policy.
        report.update(status="clock_unverified", stage="clock", timing_valid=False, speedup=None)
        report.pop("latency_ms", None)
        report.pop("baseline_ms", None)
    if (args.native or args.backend == "local" or candidate is None or export or args.check_only
            or report["baseline"] == "tvm_default"):
        report["score_scope"] = "diagnostic"
    else:
        report["score_scope"] = "edge"
    if report.get("self_check") and report.get("timing"):
        report["timing"].pop("median_speedup", None)


def single(args):
    if args.command == "tune":
        from .baselines import case_path
        get_task(args.scenario, args.task)
        args.out = case_path(args.out, args.backend, args.scenario, args.task)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(task_id=args.task, scenario=args.scenario, backend=args.backend, status="failed",
                  speedup=None, timing_valid=False, parameter_seed=0)
    try:
        with tempfile.TemporaryDirectory(prefix="ekb-") as temp:
            evaluate(args, report, Path(temp))
    except Exception as error:
        report.update(status="failed", speedup=None, timing_valid=False)
        report["error"] = f"{type(error).__name__}: {error}"[-2000:]
        (args.out / "failure.log").write_text(traceback.format_exc())
    write(args.out / "result.json", report)
    if args.command in ("eval", "export"):
        write(args.out / "feedback.json", feedback(report))
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("task_spec", "correctness_contract", "sessions")}, indent=2))
    return int(report["status"] not in {"passed", "exported", "reference", "checked", "tuned"})


def main():
    parser = argparse.ArgumentParser(prog="ekb", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("summarize").add_argument("root", type=Path)
    commands.add_parser("feedback", help="Read a compact agent report").add_argument("run", type=Path)
    for name in ("list", "show", "reference", "eval", "export", "suite", "doctor", "tune", "budgets"):
        p = commands.add_parser(name)
        p.set_defaults(native=None, ncu=False)
        p.add_argument("--backend", default="local", choices=TARGETS)
        p.add_argument("--scenario", choices=catalog.SCENARIO_COUNTS)
        if name == "budgets":
            p.add_argument("--tvm-db", type=Path, required=True)
            continue
        if name == "list":
            p.add_argument("--agent-set", action="store_true")
            continue
        if name not in {"suite", "doctor"}:
            p.add_argument("--task", required=True)
        if name == "show":
            continue
        if name != "doctor":
            p.add_argument("--out", type=Path, required=True)
        if name == "reference":
            continue
        p.add_argument("--ssh")
        p.add_argument("--remote-tmp", default="/tmp")
        if name == "doctor":
            continue
        if name == "tune":
            p.add_argument("--trials", type=int, required=True, help="Global MetaSchedule trial budget")
            p.add_argument("--max-trials-per-task", type=int, help="Optional limit for each TVM workload")
            p.add_argument("--timeout", type=int, default=7200)
            p.set_defaults(tvm_db=None, candidate=None, generator=None, baseline=None, offline=False,
                           link=False, check_only=True, rk_big_cores=False, require_clock=False)
            continue
        source = p.add_mutually_exclusive_group(required=name == "suite")
        source.add_argument("--generator", help="Command reading task JSON and returning Python on stdout")
        p.add_argument("--feedback-from", type=Path, help="Prior eval/export directory, or prior suite for suite")
        p.add_argument("--timeout", type=int, help="Worker timeout in seconds (RK3588 7200, others 600)")
        p.set_defaults(require_clock=False, rk_big_cores=False)
        p.add_argument("--tvm-db", type=Path, help="TVM baseline directory created with ekb tune")
        p.add_argument("--memory-budget", default="tvm", metavar="tvm|paper|FILE",
                       help="Agent budgets in bytes (default: tuned TVM peak)")
        if name in ("eval", "suite"):
            p.add_argument("--rk-big-cores", action="store_true",
                           help="Restrict the RK3588 OpenCL worker to cores 4 through 7 for this job")
            p.add_argument("--require-clock", action="store_true",
                           help="Reject timings without matching GPU frequency readings")
        if name == "suite":
            source.add_argument("--candidates", type=Path)
            source.add_argument("--reference", action="store_true",
                                help="Compare the built-in TVM program against the tuned TVM baseline")
            p.add_argument("--baselines", type=Path)
            subset = p.add_mutually_exclusive_group()
            subset.add_argument("--tasks", nargs="+")
            subset.add_argument("--agent-set", action="store_true")
            continue
        source.add_argument("--candidate", type=Path)
        p.add_argument("--native", type=Path, metavar="DIR", help="Test an edited candidate export")
        p.set_defaults(link=False, offline=False, baseline=None, check_only=False)
        if name == "export":
            p.add_argument("--ir-only", action="store_true",
                           help="Write Relax and scheduled IR on the host without native compilation")
            p.add_argument("--offline", action="store_true")
            p.add_argument("--link", action="store_true")
        else:
            p.add_argument("--baseline", type=Path)
            p.add_argument("--ncu", action="store_true", help="Profile a Jetson candidate during --check-only")
            p.add_argument("--check-only", action="store_true", help="Check outputs and memory without timing")
    args = parser.parse_args()
    try:
        if args.command == "summarize":
            return summarize(args.root)
        if args.command == "feedback":
            print(json.dumps(read_feedback(args.run), allow_nan=False, indent=2))
            return 0
        args.scenario = args.scenario or SCENARIOS[args.backend]
        if args.command == "budgets":
            print(json.dumps(budgets.export(args.tvm_db, args.backend, args.scenario), indent=2))
            return 0
        if args.command == "doctor":
            from .doctor import doctor
            return doctor(args)
        if args.command == "tune":
            limits = (args.trials, args.timeout, args.max_trials_per_task)
            if any(x is not None and x < 1 for x in limits):
                parser.error("Trial counts and timeout must be positive")
        if args.command in ("suite", "eval", "export"):
            args.memory_budget = budgets.read(args.memory_budget, args.backend, args.scenario)
            if args.feedback_from and not args.generator:
                parser.error("--feedback-from requires --generator")
            if args.timeout is None:
                args.timeout = 7200 if args.backend == "rk3588_gpu" else 600
            if args.timeout < 1:
                parser.error("--timeout must be positive")
            if args.tvm_db:
                if not args.tvm_db.is_dir():
                    parser.error("Missing TVM database. First run ekb tune --out DIR")
            if args.rk_big_cores and args.backend != "rk3588_gpu":
                parser.error("--rk-big-cores applies to the RK3588 GPU backend only")
            if args.require_clock and (args.backend not in ("jetson_gpu", "rk3588_gpu")
                                       or getattr(args, "check_only", False)):
                parser.error("--require-clock needs a timed GPU evaluation")
            if args.tvm_db and (getattr(args, "baseline", None) or getattr(args, "baselines", None)):
                parser.error("Choose a TVM database or a custom baseline")
        if args.ncu and (args.backend != "jetson_gpu" or not args.check_only or not args.candidate):
            parser.error("--ncu requires --backend jetson_gpu --candidate FILE --check-only")
        if args.native:
            if args.backend == "local" or not args.candidate:
                parser.error("--native requires an edge backend and --candidate FILE")
            if args.command == "export" and not args.link:
                parser.error("Use eval for source edits or export --link for Android")
        if args.command == "suite":
            if args.reference and not args.tvm_db:
                parser.error("--reference requires --tvm-db")
            return run_suite(args)
        if args.command == "eval" and args.check_only and args.baseline:
            parser.error("--check-only does not evaluate a baseline")
        if args.command == "eval" and args.baseline and not (args.candidate or args.generator):
            parser.error("--baseline requires a candidate or generator")
        if args.command == "export" and args.link and args.ir_only:
            parser.error("--ir-only skips native compilation and linking")
        if args.command == "export" and args.link and args.backend != "vivo_cpu":
            parser.error("--link requires --backend vivo_cpu")
        if args.command == "list":
            tasks = profiles(args.scenario)
            if args.agent_set:
                tasks = budgets.agent_tasks(args.backend, args.scenario)
            print("\n".join(sorted(tasks)))
            return 0
        if args.command == "show":
            source, _, _ = get_task(args.scenario, args.task)
            sys.stdout.write(source)
            return 0
        return single(args)
    except (OSError, ValueError, ImportError, subprocess.TimeoutExpired, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
