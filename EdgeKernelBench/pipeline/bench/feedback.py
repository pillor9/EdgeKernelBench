"""Small, task-bound reports for a subsequent generator call."""

import json
from pathlib import Path
from statistics import median

from ..workflow.measurement import recompute
from ..workflow.stability import ROBUST_CV_LIMIT, robust_coefficient_of_variation


_ID = ("backend", "scenario", "task_id", "profile_sha256", "source_sha256", "parameter_seed")
_STORAGE = ("status", "peak_bytes", "peak_lower_bytes", "peak_upper_bytes",
            "intermediate_peak_bytes", "workspace_peak_bytes", "workspace_lower_bytes",
            "workspace_upper_bytes", "budget_bytes", "budget_source", "paper_id", "vm_intermediates_match")


def _storage(report, role):
    prefix = "" if role == "candidate" else "baseline_"
    plan = report.get(prefix + "memory") or {}
    observed = report.get(prefix + "observed_storage") or {}
    info = {key: plan[key] for key in _STORAGE if key in plan}
    info.update(metric="peak temporary memory usage", unit="bytes")
    info.setdefault("status", "unavailable")
    event = plan.get("peak_event") or {}
    info["peak_event"] = {key: event[key] for key in
                          ("operator", "intermediate_bytes", "workspace_bytes") if key in event}
    actual = observed.get("intermediate_peak_bytes")
    info["vm_intermediate_bytes"] = actual
    known = plan.get("status") == "estimated"
    matched = (actual is not None and actual == plan.get("intermediate_peak_bytes")
               and plan.get("vm_intermediates_match") is True)
    if known:
        info["evidence"] = "vm_checked" if matched else "plan_only"
    else:
        info["evidence"] = "parent_ir" if info["status"] == "ir_estimate" else "unavailable"
    eligible = known and report.get(role + "_correct") and (matched or report["backend"] == "vivo_cpu")
    info["within_budget"] = plan.get("within_budget") if eligible else None
    if info.get("budget_bytes") is not None and known and info.get("peak_bytes") is not None:
        info["estimated_headroom_bytes"] = info["budget_bytes"] - info["peak_bytes"]
    return info


def _timing_diagnostics(sessions):
    """Measure order effects and drift across timing sessions."""
    result = {}
    for leg in ("candidate", "baseline"):
        orders = {"AB": [], "BA": []}
        segments = []
        for session in sessions:
            samples = []
            for sample in session["samples"]:
                if sample["leg"] == leg and not sample["discarded"]:
                    samples.append(sample["latency_ms"])
                    orders[sample["order"]].append(sample["latency_ms"])
            segments.append(samples)
        result[leg] = {
            "ab_over_ba": median(orders["AB"]) / median(orders["BA"]),
            "within_session_rcv": median(map(robust_coefficient_of_variation, segments)),
        }
        if len(segments) > 1:
            result[leg]["between_session_rcv"] = robust_coefficient_of_variation(
                [median(samples) for samples in segments])
    return result


def feedback(report):
    """Summarize correctness, memory and paired timing for the next candidate."""
    result = {key: report.get(key) for key in _ID}
    result["schema"] = "ekb.feedback.v1"
    for key in ("status", "stage", "role", "candidate_sha256", "native_sha256", "profiler", "implementation", "baseline",
                "candidate_compiled", "baseline_compiled", "candidate_correct", "baseline_correct",
                "paper_clock_verified", "score_scope", "rk_allocator"):
        if key in report:
            result[key] = report[key]
    result["checks"] = [{k: item[k] for k in ("role", "seed", "max_abs")} for item in report.get("checks", [])]
    if report.get("status") != "tuned":
        result["memory"] = _storage(report, "candidate")
    if "baseline_memory" in report:
        result["baseline_memory"] = _storage(report, "baseline")
    if report.get("tvm_search"):
        search = report["tvm_search"]
        result["tvm_search"] = {key: search[key] for key in
                                ("mode", "reason", "receipt_sha256", "budget", "records") if key in search}
    timing = report.get("timing") or {}
    valid = report["status"] == "passed" and report.get("timing_valid") is True
    result["timing"] = {"valid": valid, "pairs": timing.get("pairs", 0), "rcv": timing.get("rcv"),
                        "latency_ms": report.get("latency_ms") if valid else None,
                        "baseline_ms": report.get("baseline_ms") if valid and not report.get("self_check") else None,
                        "speedup": report.get("speedup") if valid else None}
    if timing.get("rcv"):
        result["timing"]["rcv_limit"] = ROBUST_CV_LIMIT
        result["timing"]["unstable_series"] = [
            key for key, value in timing["rcv"].items() if value > ROBUST_CV_LIMIT
        ]
    if report["status"] == "unstable" and timing.get("rcv") and report.get("sessions"):
        try:
            checked = recompute(report["sessions"], report["backend"])
        except (KeyError, TypeError, ValueError, ArithmeticError, IndexError):
            checked = None
        if checked and not checked["stable"] and checked["rcv"] == timing["rcv"]:
            result["timing"]["diagnostics"] = _timing_diagnostics(report["sessions"])
    if report.get("mismatch") and report.get("stage") == "correctness":
        result["mismatch"] = {k: report["mismatch"][k] for k in (
            "reason", "output", "shape", "dtype", "failing_elements", "total", "max_abs"
        ) if k in report["mismatch"]}
        result["mismatch"]["seed"] = report.get("seed")
    if report.get("error"):
        result["failure_stage"] = report.get("stage", "unknown")
    return result


def read_feedback(path, current=None):
    path = Path(path)
    if path.is_dir():
        path = path / "result.json"
    elif path.name == "feedback.json":
        path = path.with_name("result.json")
    if path.name != "result.json":
        raise ValueError("Pass the run directory or its result.json file")
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not all(data.get(k) is not None for k in _ID):
        raise ValueError("Expected a complete task identity in result.json")
    allowed = {"passed", "checked", "unstable", "failed", "clock_unverified", "exported"}
    if current is None and "baseline_memory" in data:
        allowed.add("tuned")
    if (data.get("schema") == "ekb.feedback.v1"
            or data.get("status") not in allowed
            or not data.get("stage")):
        raise ValueError("Expected a tuning, evaluation or export result")
    if current is not None and any(current.get(k) != data[k] for k in _ID):
        raise ValueError("Feedback must match the current task, target backend, profile and fixed state")
    try:
        return feedback(data)
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise ValueError("Incomplete feedback record") from error
