"""Resolve per-task temporary memory budgets for the agent subset."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import baselines
from .catalog import get_task, load, profiles, sha
from .compiler import import_reference
from pipeline.memory import analyze_memory, budget_for, verdict


def agent_tasks(backend, scenario):
    names = {name for name, profile in profiles(scenario).items()
             if budget_for(backend, name, scenario=scenario, profile=profile)}
    if len(names) != 23:
        raise ValueError("Choose an edge backend and its matching scenario for the agent subset")
    return names


def validate(policy, backend, scenario):
    if policy in ("paper", "tvm"):
        return
    if (not isinstance(policy, dict) or set(policy) != {"backend", "budget_bytes"}
            or policy["backend"] != backend or not isinstance(policy["budget_bytes"], dict)):
        raise ValueError("Expected a budget file with a matching backend and a budget_bytes object")
    allowed = agent_tasks(backend, scenario)
    for name, size in policy["budget_bytes"].items():
        if name not in allowed or type(size) is not int or size < 0:
            raise ValueError(f"Expected an agent task and a nonnegative byte count for {name}")


def read(value, backend, scenario):
    policy = value if value in ("paper", "tvm") else json.loads(Path(value).read_text())
    validate(policy, backend, scenario)
    return policy


def resolve(policy, workload, baseline=None):
    name = workload["task_id"]
    paper = budget_for(workload["backend"], name, scenario=workload["scenario"],
                       profile=profiles(workload["scenario"])[name])
    if not paper:
        return None
    if policy == "paper":
        return dict(paper, budget_source="paper")
    if isinstance(policy, dict) and name in policy["budget_bytes"]:
        return dict(paper, budget_source="custom", budget_bytes=policy["budget_bytes"][name])
    plan = baseline or {}
    peak = plan.get("peak_bytes")
    if plan.get("status") == "estimated" and type(peak) is int and peak >= 0:
        return dict(paper, budget_source="tvm", budget_bytes=peak)
    return None


def check(report):
    """Compare the checked candidate with its memory limit."""
    memory = report.get("memory", {})
    if memory.get("budget_bytes") is None or memory.get("status") != "estimated":
        return
    roles = ("candidate", "baseline") if memory["budget_source"] == "tvm" else ("candidate",)
    for prefix in roles:
        plan = memory if prefix == "candidate" else report.get("baseline_memory", {})
        if (not report.get(prefix + "_correct") or plan.get("status") != "estimated"
                or (report["backend"] != "vivo_cpu" and not plan.get("vm_intermediates_match"))
                or (prefix == "baseline" and plan.get("peak_bytes") != memory["budget_bytes"])):
            memory.update(within_budget=None, budget_verification="incomplete")
            return
    memory["within_budget"] = verdict(memory, memory["budget_bytes"])


def load_baseline(root, identity):
    """Read the selected graph's peak or reconstruct it from the tuning records."""
    _, tuned, receipt = baselines.load_search(root, identity)
    if "baseline_memory" in tuned or not resolve("paper", identity):
        return tuned.get("baseline_memory"), receipt

    import tvm
    name = identity["task_id"]
    source, _, _ = get_task(identity["scenario"], name)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "task.py"
        path.write_text(source)
        program = import_reference(path, load(path, name))
        mod, _ = baselines.schedule(program, identity, root, receipt)
        target = tvm.target.Target(identity["target"], host=identity["host_target"])
        return analyze_memory(mod, target, backend=identity["backend"], entry=program.entry_name), receipt


def from_database(root, workload):
    import tvm

    backend = workload["backend"]
    identity = dict(workload, target=baselines.target_for(backend), host_target=baselines.HOSTS[backend],
                    host_tvm=tvm.__version__)
    plan, _ = load_baseline(root, identity)
    return plan


def export(root, backend, scenario):
    sizes = {}
    for name in sorted(agent_tasks(backend, scenario)):
        path = baselines.case_path(root, backend, scenario, name)
        if not (path / "result.json").is_file():
            continue
        source, _, digest = get_task(scenario, name)
        workload = dict(task_id=name, backend=backend, scenario=scenario, parameter_seed=0,
                        source_sha256=sha(source), profile_sha256=digest)
        limit = resolve("tvm", workload, from_database(root, workload))
        if limit:
            sizes[name] = limit["budget_bytes"]
    if not sizes:
        raise ValueError("No agent tasks with an exact TVM peak in this database")
    return dict(backend=backend, budget_bytes=sizes)
