"""Agent workloads and peak temporary memory usage."""

import hashlib
import json
from pathlib import Path

_SCENARIOS = {"vivo_cpu": "mobile_personal", "rk3588_gpu": "smart_aiot",
              "jetson_gpu": "embodied_robotics"}
_TABLE = {row["task_id"]: row for row in json.loads(Path(__file__).with_name("table6.json").read_text())}


def budget_for(backend, task_id, *, scenario=None, profile=None):
    """Return the paper budget for a matching agent workload."""
    if backend not in _SCENARIOS or scenario != _SCENARIOS[backend] or profile is None:
        return None
    row = _TABLE.get(task_id, {})
    if backend not in row:
        return None
    key = json.dumps(profile, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(key.encode()).hexdigest() != row[backend]["profile_sha256"]:
        return None
    return dict(paper_id=row["paper_id"], budget_bytes=row[backend]["kib"] * 1024)


def verdict(estimate, budget):
    """Only report a budget outcome shared by all admissible worker counts."""
    if budget is None:
        return None
    peak = estimate.get("peak_bytes")
    if peak is not None:
        if type(peak) is not int or peak < 0:
            raise ValueError("Invalid temporary storage estimate")
        return peak <= budget
    low, high = estimate["peak_lower_bytes"], estimate["peak_upper_bytes"]
    if type(low) is not int or type(high) is not int or not 0 <= low <= high:
        raise ValueError("Invalid temporary storage bounds")
    if high <= budget:
        return True
    if low > budget:
        return False
    return None


def analyze_memory(mod, target, *, backend=None, entry="main"):
    """Estimate global temporary bytes for the lowered program, independent of timing."""
    from .plan import estimate
    result = dict(metric="peak temporary memory usage", unit="bytes",
                  method="tvm_0.23_lowered_storage_plan", status="unavailable",
                  budget_bytes=None, paper_id=None, within_budget=None, peak_bytes=None)
    try:
        workers = 8 if backend == "vivo_cpu" else None
        result.update(estimate(mod, target, entry, workers=workers), status="estimated")
    except Exception as error:
        result.update(status="unavailable", within_budget=None, reason=f"{type(error).__name__}: {error}"[-700:])
    return result
