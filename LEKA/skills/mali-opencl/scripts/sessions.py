"""Show RK3588 session drift and launch-order effects from a completed evaluation."""

import argparse
import json
from pathlib import Path
from statistics import median

from pipeline.workflow.measurement import recompute
from pipeline.workflow.stability import robust_coefficient_of_variation as rcv


def analyze(report):
    if report["backend"] != "rk3588_gpu":
        raise ValueError("Expected an RK3588 GPU evaluation")
    sessions = report.get("sessions")
    if not sessions:
        raise ValueError("A timed result.json with raw sessions is required")
    timing = recompute(sessions, report["backend"])
    if any(timing[k] != report["timing"][k] for k in ("pairs", "rcv", "stable")):
        raise ValueError("Stored timing summary does not match the paired samples")
    clocks = report.get("segment_clocks")
    if clocks is not None and len(clocks) != len(sessions):
        raise ValueError("Clock readings and sessions differ in length")

    rows = []
    legs = ("candidate", "baseline")
    for i, session in enumerate(sessions):
        row = {"session": i + 1}
        for leg in legs:
            samples = [s for s in session["samples"] if s["leg"] == leg and not s["discarded"]]
            times = [s["latency_ms"] for s in samples]
            ab = median(s["latency_ms"] for s in samples if s["order"] == "AB")
            ba = median(s["latency_ms"] for s in samples if s["order"] == "BA")
            row[leg] = dict(median_ms=median(times), rcv=rcv(times), ab_over_ba=ab / ba)
        if clocks:
            row["dmc_hz"] = [(clocks[i].get(f"system_{when}") or {}).get("/sys/class/devfreq/dmc/cur_freq")
                             for when in ("before", "after")]
        rows.append(row)

    drift = {leg: dict(within_session_rcv=median(r[leg]["rcv"] for r in rows),
                       between_session_rcv=rcv([r[leg]["median_ms"] for r in rows]))
             for leg in legs}
    return dict(task=report["task_id"], status=report["status"], pairs=timing["pairs"],
                paired_rcv=timing["rcv"], paper_clock_verified=report.get("paper_clock_verified"),
                allocator=report.get("rk_allocator"), drift=drift, sessions=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing result.json")
    path = parser.parse_args().run / "result.json"
    try:
        print(json.dumps(analyze(json.loads(path.read_text())), indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, IndexError, ArithmeticError) as error:
        parser.error(str(error))
