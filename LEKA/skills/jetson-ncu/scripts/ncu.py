"""Summarize the raw NCU CSV from an EdgeKernelBench Jetson profile."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


DURATION = "gpu__time_duration.sum"
COUNTERS = {
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_pct": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "active_warps_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
}
TO_US = {"ns": 0.001, "nsecond": 0.001, "us": 1, "µs": 1, "usecond": 1,
         "ms": 1000, "msecond": 1000, "s": 1e6, "second": 1e6}


def number(text):
    try:
        value = float(text)
        return value if math.isfinite(value) and value >= 0 else None
    except (TypeError, ValueError):
        return None


def summarize(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if any(line.lstrip().startswith("==ERROR==") for line in lines):
        raise ValueError("Profiler error. Inspect the capture and worker.log.")
    rows = csv.DictReader(line for line in lines if not line.lstrip().startswith("=="))
    units = next(rows, {})
    scale = TO_US.get(units.get(DURATION))
    if scale is None:
        raise ValueError("Expected NCU raw CSV with a duration unit row")
    groups = defaultdict(list)
    for row in rows:
        if not row.get("Kernel Name"):
            continue
        key = (row["Kernel Name"], row["Grid Size"], row["Block Size"])
        duration = number(row.get(DURATION))
        if not duration:
            raise ValueError(f"Missing or invalid duration for {key[0]}")
        metrics = {name: number(row.get(field)) if units.get(field) == "%" else None
                   for name, field in COUNTERS.items()}
        groups[key].append(dict(duration_us=duration * scale, **metrics))
    if not groups:
        raise ValueError("No kernel launches in this capture")

    result = []
    for (kernel, grid, block), samples in groups.items():
        values = {k: [s[k] for s in samples if s[k] is not None] for k in samples[0]}
        result.append(dict(kernel=kernel, grid=grid, block=block, launches=len(samples),
                           median={k: median(v) if v else None for k, v in values.items()},
                           available={k: len(v) for k, v in values.items()}))
    return sorted(result, key=lambda group: -group["median"]["duration_us"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    try:
        print(json.dumps(summarize(parser.parse_args().csv), indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error, KeyError) as error:
        parser.error(str(error))
